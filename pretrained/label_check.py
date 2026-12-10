"""Round 2: contact sheets of the most common confusions, for a by-eye label check.

For each confused pair (true label -> predicted label) it samples test
triggers the pipeline got wrong and shows one frame per trigger (the frame
with the strongest detection), with the detector box drawn if there is one.
Looking at them tells you whether the errors are the model's or the labels'.

Writes figures/pretrained/label_check_{true}_vs_{pred}.png.

Usage: python pretrained/label_check.py [--pred NAME] [--n 24]
"""

import argparse

import matplotlib
import pandas as pd
from PIL import Image, ImageDraw

from common import BOXES, DEFAULT_SOURCE, RESULTS_DIR, ROOT, load_index

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAIRS = [("SNOWSHOEHARE", "COTTONTAIL"), ("COTTONTAIL", "SNOWSHOEHARE"),
         ("FOXGRAY", "COYOTE"), ("FOXGRAY", "FOXRED"),
         ("blank", "SQUIRRELSANDCHIPMUNKS"), ("SQUIRRELSANDCHIPMUNKS", "blank")]
OUT = ROOT / "figures" / "pretrained"


def sheet(rows: pd.DataFrame, title: str, path, source: str, cols: int = 6) -> None:
    n = len(rows)
    r = max(1, -(-n // cols))
    fig, axes = plt.subplots(r, cols, figsize=(cols * 2.4, r * 2.6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, row) in zip(axes.flat, rows.iterrows()):
        with Image.open(f"{source}/{row.file}") as im:
            im = im.convert("RGB")
            if row.md_conf > 0:
                W, H = im.size
                x, y, w, h = row.x * W, row.y * H, row.w * W, row.h * H
                ImageDraw.Draw(im).rectangle([x, y, x + w, y + h], outline=(255, 40, 40), width=2)
            ax.imshow(im)
        ax.set_title(f"{row.capture_id}  md {row.md_conf:.2f}", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", default="round1_all", help="predictions_test_{name}.csv to read")
    p.add_argument("--n", type=int, default=24, help="triggers per pair")
    p.add_argument("--source", default=str(DEFAULT_SOURCE))
    args = p.parse_args()

    pred = pd.read_csv(RESULTS_DIR / f"predictions_test_{args.pred}.csv", dtype={"image_id": str})
    df = (pred[["image_id", "pred_label"]]
          .merge(load_index()[["image_id", "label", "capture_id", "file"]], on="image_id")
          .merge(pd.read_csv(BOXES, dtype={"image_id": str}), on="image_id"))
    # Predictions are per trigger, so one frame per trigger: the best-detected one.
    trig = df.sort_values("md_conf", ascending=False).drop_duplicates("capture_id")
    OUT.mkdir(parents=True, exist_ok=True)
    for true, wrong in PAIRS:
        rows = trig[(trig.label == true) & (trig.pred_label == wrong)]
        pick = rows.sample(min(args.n, len(rows)), random_state=0).sort_values("capture_id")
        path = OUT / f"label_check_{true}_vs_{wrong}.png"
        sheet(pick, f"Labelled {true}, predicted {wrong} ({len(pick)} of {len(rows)} triggers)",
              path, args.source)
        print(f"{true:>22s} -> {wrong:<22s} {len(rows):3d} triggers  {path.name}")


if __name__ == "__main__":
    main()
