"""Shared paths and helpers for the pretrained pipeline.

This pipeline is NOT part of the course project: it uses pretrained weights
(MegaDetector, ImageNet), which the project rules forbid. It reuses the
project's image index, grouped split and metrics so the numbers are directly
comparable with B0.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import SPLITS_DIR  # noqa: E402
from src.data import load_class_names, load_index as load_project_index  # noqa: E402

OUT_DIR = ROOT / "pretrained" / "outputs"         # git-ignored: big files
RESULTS_DIR = ROOT / "results" / "pretrained"     # committed: small CSVs
CHECKPOINT_DIR = ROOT / "checkpoints" / "pretrained"
DETECTIONS = OUT_DIR / "detections.json"
BOXES = OUT_DIR / "boxes.csv"
DEFAULT_SOURCE = Path.home() / "Downloads/snapshot_wisconsin_images/snapshot_wisconsin/all"

MD_ANIMAL = "1"  # MegaDetector category id for "animal"
BLANK = "blank"

__all__ = ["ROOT", "OUT_DIR", "RESULTS_DIR", "CHECKPOINT_DIR", "DETECTIONS", "BOXES",
           "DEFAULT_SOURCE", "MD_ANIMAL", "BLANK", "load_class_names", "load_index"]


def load_index(split: str = "grouped") -> pd.DataFrame:
    """Project index joined with the split column, plus the source file path."""
    idx = load_project_index()
    sp = pd.read_csv(SPLITS_DIR / f"{split}.csv", dtype={"image_id": str})
    df = idx.merge(sp, on="image_id", validate="one_to_one")
    df["file"] = df["label"] + "/" + df["image_id"] + ".jpeg"
    return df
