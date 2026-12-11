"""Error gallery: misclassified B0 test images, 7 for each student.

Usage (from the repository root):
    python scripts/make_error_gallery.py                          # images from data/processed
    python scripts/make_error_gallery.py --images-root <folder>   # or the 329 px JPEGs

Selection (fixed, no judgement): the 7 most frequent confusions of B0 (grouped split,
seed 42). For each confusion, the 3 most confident mistakes from 3 different capture
events. Image 1 of each confusion goes to the first student, image 2 to the second and
image 3 to the third, so each student gets one image of each confusion.

One file holds the gallery: results/error_gallery.csv (the misclassified images with true
label, prediction and the one-line reason). The figure is
figures/error_gallery/gallery.png.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import _path  # noqa: F401,E402
from src.config import DATA_DIR, FIGURES_DIR, RESULTS_DIR  # noqa: E402
from src.data import ANIMAL_NAMES  # noqa: E402

STUDENTS = ("alan", "dean", "jordan")
N_CONFUSIONS = 7
PREDICTIONS = RESULTS_DIR / "predictions" / "B0_baseline_grouped_s42.csv"
SELECTION = RESULTS_DIR / "error_gallery.csv"
OUT_DIR = FIGURES_DIR / "error_gallery"
DISPLAY_PX = 128  # what B0 saw


def select(predictions: pd.DataFrame) -> pd.DataFrame:
    """The misclassified images, with the student that each image belongs to."""
    wrong = predictions[~predictions["correct"]]
    counts = (wrong.groupby(["label", "pred_label"]).size().rename("confusion_count")
              .reset_index().sort_values(["confusion_count", "label", "pred_label"],
                                         ascending=[False, True, True]).head(N_CONFUSIONS))
    parts = []
    for rank, pair in enumerate(counts.itertuples(), start=1):
        sel = wrong[(wrong["label"] == pair.label) & (wrong["pred_label"] == pair.pred_label)]
        sel = (sel.sort_values(["top1_prob", "image_id"], ascending=[False, True])
               .drop_duplicates("capture_id").head(len(STUDENTS)))
        parts.append(sel.assign(confusion_rank=rank, confusion_count=pair.confusion_count,
                                student=list(STUDENTS[:len(sel)])))
    columns = ["student", "confusion_rank", "confusion_count", "image_id", "capture_id", "row",
               "label", "pred_label", "top1_prob", "top2_label", "top2_prob", "is_night"]
    return pd.concat(parts)[columns].sort_values(["student", "confusion_rank"]).reset_index(drop=True)


def add_reasons(selection: pd.DataFrame, saved_path: Path = SELECTION) -> pd.DataFrame:
    """The reasons that the students wrote in the saved gallery file, matched by image_id."""
    if not saved_path.is_file():
        return selection.assign(reason="")
    reasons = pd.read_csv(saved_path, dtype={"image_id": str})[["image_id", "reason"]]
    return selection.merge(reasons, on="image_id", how="left").fillna({"reason": ""})


class ImageSource:
    """B0's 128 px images (data/processed), or the original JPEGs resized to 128 px."""

    def __init__(self, images_root: Path | None):
        npy = DATA_DIR / "processed" / "images_128.npy"
        self._array = np.load(npy, mmap_mode="r") if images_root is None and npy.is_file() else None
        self._root = images_root
        if self._array is None and self._root is None:
            raise SystemExit(f"{npy} is missing: run scripts/prepare_data.py or give --images-root")

    def get(self, row: pd.Series) -> np.ndarray:
        if self._array is not None:
            return np.asarray(self._array[int(row["row"])])
        path = self._root / row["label"] / f"{row['image_id']}.jpeg"
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB").resize((DISPLAY_PX, DISPLAY_PX), Image.BILINEAR))


def render(gallery: pd.DataFrame, source: ImageSource, path: Path) -> None:
    fig, axes = plt.subplots(len(STUDENTS), N_CONFUSIONS, figsize=(2.3 * N_CONFUSIONS, 3.6 * len(STUDENTS)))
    for ax in axes.ravel():
        ax.axis("off")
    for i, student in enumerate(STUDENTS):
        rows = gallery[gallery["student"] == student].reset_index(drop=True)
        axes[i, 0].text(-0.08, 0.5, student.capitalize(), transform=axes[i, 0].transAxes,
                        rotation=90, ha="right", va="center", fontsize=11, fontweight="bold")
        for j, r in rows.iterrows():
            ax = axes[i, j]
            ax.imshow(source.get(r))
            night = "night" if r["is_night"] else "day"
            ax.set_title(f"{r['image_id']} ({night})\nTrue: {ANIMAL_NAMES[r['label']]}\n"
                         f"Pred: {ANIMAL_NAMES[r['pred_label']]} {r['top1_prob']:.0%}",
                         fontsize=7, pad=3)
            ax.text(0.5, -0.04, textwrap.fill(r["reason"], 34), transform=ax.transAxes,
                    ha="center", va="top", fontsize=6.5)
    fig.suptitle("Error gallery: B0, grouped test split, seed 42 (7 most frequent confusions, "
                 "most confident mistakes)", fontsize=11, fontweight="bold")
    fig.tight_layout(h_pad=4.5)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images-root", type=Path, default=None,
                        help="folder with <LABEL>/<image_id>.jpeg (the 329 px originals)")
    parser.add_argument("--table-only", action="store_true", help="do not draw the figure")
    args = parser.parse_args()

    predictions = pd.read_csv(PREDICTIONS, dtype={"image_id": str, "capture_id": str})
    gallery = add_reasons(select(predictions))
    gallery.to_csv(SELECTION, index=False, float_format="%.4f")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    missing = int((gallery["reason"] == "").sum())
    print(f"Wrote {SELECTION.relative_to(RESULTS_DIR.parent)} "
          f"({len(gallery)} images, {missing} without a reason)")
    if not args.table_only:
        render(gallery, ImageSource(args.images_root), OUT_DIR / "gallery.png")
        print(f"Wrote {(OUT_DIR / 'gallery.png').relative_to(RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()
