"""Stage 2: turn MegaDetector output into one animal box per image.

Crops are not written to disk; the classifier cuts them from the source JPEGs
on the fly (so training can jitter the box). This writes
pretrained/outputs/boxes.csv with, per image:
  md_conf       highest "animal" confidence (0 if none)
  x, y, w, h    that box, normalised to [0, 1] (NaN if none)
  n_animals     animal boxes with confidence >= 0.2

and prints how often the detector fires per class, plus a sample grid of crops.

Usage: python pretrained/make_crops.py [--source DIR]
"""

import argparse
import json
import ntpath

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

from common import BOXES, DEFAULT_SOURCE, DETECTIONS, MD_ANIMAL, ROOT, load_index

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GRID = ROOT / "figures" / "pretrained" / "crop_samples.png"


def parse_detections(path) -> pd.DataFrame:
    rows = []
    for im in json.loads(path.read_text())["images"]:
        image_id = ntpath.basename(im["file"]).rsplit(".", 1)[0]
        if im.get("failure"):
            raise SystemExit(f"MegaDetector failed on {im['file']}: {im['failure']}")
        animals = [d for d in im.get("detections") or [] if d["category"] == MD_ANIMAL]
        top = max(animals, key=lambda d: d["conf"], default=None)
        x, y, w, h = top["bbox"] if top else (np.nan,) * 4
        rows.append({"image_id": image_id, "md_conf": top["conf"] if top else 0.0,
                     "x": x, "y": y, "w": w, "h": h,
                     "n_animals": sum(d["conf"] >= 0.2 for d in animals)})
    return pd.DataFrame(rows)


def crop_box(img: Image.Image, box, pad: float = 0.15, min_px: int = 32) -> Image.Image:
    """Square crop around a normalised (x, y, w, h) box, padded, clamped to the image."""
    W, H = img.size
    x, y, w, h = box
    cx, cy = (x + w / 2) * W, (y + h / 2) * H
    side = max(w * W, h * H, min_px) * (1 + 2 * pad)
    side = min(side, max(W, H))
    left = int(round(min(max(cx - side / 2, 0), W - side)))
    top = int(round(min(max(cy - side / 2, 0), H - side)))
    return img.crop((left, top, left + int(side), top + int(side)))


def sample_grid(df: pd.DataFrame, source: str, n_per_class: int = 6) -> None:
    det = df[(df.md_conf >= 0.2) & (df.label != "blank")]
    classes = sorted(det.label.unique())
    fig, axes = plt.subplots(len(classes), n_per_class, figsize=(n_per_class * 1.6, len(classes) * 1.7))
    for r, c in enumerate(classes):
        picks = det[det.label == c].sample(min(n_per_class, (det.label == c).sum()), random_state=0)
        for k in range(n_per_class):
            ax = axes[r, k]
            ax.axis("off")
            if k < len(picks):
                row = picks.iloc[k]
                with Image.open(f"{source}/{row.file}") as im:
                    ax.imshow(crop_box(im.convert("RGB"), (row.x, row.y, row.w, row.h)))
                ax.set_title(f"{row.md_conf:.2f}", fontsize=7)
        axes[r, 0].text(-0.1, 0.5, c, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=8)
    GRID.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(GRID, dpi=110)
    print(f"Wrote {GRID}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=str(DEFAULT_SOURCE))
    args = p.parse_args()

    boxes = parse_detections(DETECTIONS)
    idx = load_index()
    missing = set(idx.image_id) - set(boxes.image_id)
    if missing:
        raise SystemExit(f"{len(missing)} images have no detection result (e.g. {next(iter(missing))})")
    boxes.to_csv(BOXES, index=False)
    print(f"Wrote {BOXES} ({len(boxes):,} images)")

    df = idx.merge(boxes, on="image_id")
    rate = pd.DataFrame({f"conf>={t}": df.groupby("label").md_conf.apply(lambda s: (s >= t).mean())
                         for t in (0.1, 0.2, 0.5)})
    print("\nShare of frames with an animal detection, by true label")
    print(rate.round(3).sort_values("conf>=0.2").to_string())
    cap = df.assign(hit=df.md_conf >= 0.2).groupby(["label", "capture_id"]).hit.any()
    print("\nShare of triggers with a detection in at least one frame (conf >= 0.2)")
    print(cap.groupby("label").mean().round(3).sort_values().to_string())
    sample_grid(df, args.source)


if __name__ == "__main__":
    main()
