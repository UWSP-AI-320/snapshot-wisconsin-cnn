"""Dataset, transforms and DataLoaders. Owner: Data lead.

Inputs (made by scripts/prepare_data.py, tag_day_night.py and make_splits.py):
  data/processed/images_128.npy  uint8 array, shape (N, 128, 128, 3)
  data/processed/index.csv       one row per image: image_id, row, label,
                                 class_idx, capture_id, group_id, is_common,
                                 is_night, ...
  splits/{grouped,random}.csv    image_id, split ("train" / "val" / "test")
  configs/classes.json           class list in class_idx order

The image array is opened with np.load(mmap_mode="r") lazily inside each
worker. Only the file path is passed to worker processes (important on
Windows, where workers are started fresh and would otherwise copy 2.5 GB),
and after the first epoch the OS keeps the file in memory.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from .config import DATA_DIR, PROJECT_ROOT, SPLITS_DIR, Config

PROCESSED = DATA_DIR / "processed"
IMAGES = PROCESSED / "images_128.npy"
INDEX = PROCESSED / "index.csv"
CLASSES = PROJECT_ROOT / "configs" / "classes.json"


@dataclass
class DataBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    class_names: list[str]
    train_class_counts: torch.Tensor  # used by A5 class weights
    test_index: pd.DataFrame          # metadata for RQ2 and the error gallery
    mean: list[float]
    std: list[float]


def load_class_names() -> list[str]:
    return json.loads(CLASSES.read_text())["classes"]


# Dataset folder label -> animal name, for people-facing files (audit, spreadsheets).
ANIMAL_NAMES = {
    "DEER": "White-tailed deer", "SQUIRRELSANDCHIPMUNKS": "Squirrels and chipmunks",
    "RACCOON": "Raccoon", "TURKEY": "Wild turkey", "COTTONTAIL": "Eastern cottontail",
    "COYOTE": "Coyote", "ELK": "Elk", "blank": "No animal (blank)",
    "BEAR": "American black bear", "SNOWSHOEHARE": "Snowshoe hare", "FOXRED": "Red fox",
    "OPOSSUM": "Virginia opossum", "PORCUPINE": "North American porcupine",
    "FOXGRAY": "Gray fox", "BOBCAT": "Bobcat",
}


def parse_animal_label(text) -> str | None:
    """Map a hand-typed label to a class code: accepts the code, the animal name
    (any case), 'blank', or 'unknown'. Returns None for an empty cell and raises
    ValueError for anything else."""
    t = str(text).strip().lower() if text is not None and str(text) != "nan" else ""
    if not t:
        return None
    if t in ("unknown", "unsure", "?"):
        return "unknown"
    for code, name in ANIMAL_NAMES.items():
        if t in (code.lower(), name.lower()):
            return code
    if t in ("blank", "empty", "no animal", "none"):
        return "blank"
    raise ValueError(f"unrecognised label {text!r}")


def load_index() -> pd.DataFrame:
    """Read data/processed/index.csv."""
    return pd.read_csv(INDEX, dtype={"image_id": str, "capture_id": str, "group_id": str})


def load_split(split: str) -> pd.DataFrame:
    """Read splits/{split}.csv: image_id -> train/val/test."""
    if split not in ("grouped", "random"):
        raise ValueError(f"unknown split {split!r}")
    return pd.read_csv(SPLITS_DIR / f"{split}.csv", dtype={"image_id": str})


def compute_norm_stats(images: np.ndarray, train_rows: np.ndarray,
                       batch: int = 2048) -> tuple[list[float], list[float]]:
    """Per-channel mean and std on the TRAINING rows only, on the 0-1 scale."""
    rows = np.sort(train_rows)
    total = np.zeros(3)
    total_sq = np.zeros(3)
    n = 0
    for i in range(0, len(rows), batch):
        x = images[rows[i:i + batch]].astype(np.float64) / 255.0
        total += x.sum(axis=(0, 1, 2))
        total_sq += (x ** 2).sum(axis=(0, 1, 2))
        n += x.shape[0] * x.shape[1] * x.shape[2]
    mean = total / n
    std = np.sqrt(total_sq / n - mean ** 2)
    return mean.round(5).tolist(), std.round(5).tolist()


def norm_stats(split: str, images: np.ndarray, train_rows: np.ndarray):
    """Cached per split, so every run on that split uses identical numbers."""
    cache = PROCESSED / f"norm_{split}.json"
    if cache.exists():
        stats = json.loads(cache.read_text())
        if stats.get("n_train") == len(train_rows):
            return stats["mean"], stats["std"]
    mean, std = compute_norm_stats(images, train_rows)
    cache.write_text(json.dumps({"mean": mean, "std": std, "n_train": len(train_rows)}))
    return mean, std


def build_transforms(cfg: Config, mean, std, train: bool) -> v2.Compose:
    """Transform for one split. Input: uint8 tensor (3, 128, 128).

    train=True, by cfg.augmentation:
      "none":      resize + normalise
      "standard":  random resized crop, horizontal flip, mild colour jitter
      "grayscale": standard + RandomGrayscale(p=0.2)
    train=False:   resize to cfg.resolution + normalise. Never augment val/test.
    """
    size = cfg.resolution
    to_float = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]

    if not train or cfg.augmentation == "none":
        resize = [v2.Resize(size, antialias=True)] if size != 128 else []
        return v2.Compose(resize + to_float)

    if cfg.augmentation not in ("standard", "grayscale"):
        raise ValueError(f"unknown augmentation {cfg.augmentation!r}")
    aug = [
        v2.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.9, 1.1), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    ]
    if cfg.augmentation == "grayscale":
        aug.append(v2.RandomGrayscale(p=0.2))
    return v2.Compose(aug + to_float)


class WildlifeDataset(Dataset):
    """Images from the shared .npy file, selected by row index."""

    def __init__(self, images_path: Path, rows, labels, transform):
        self.images_path = Path(images_path)
        self.rows = np.asarray(rows, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform
        self._images = None  # opened lazily, once per worker process

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_images"] = None  # never pickle the array into a worker
        return state

    def __getitem__(self, i):
        """Return (image_tensor, class_idx, row) so predictions can be traced back."""
        if self._images is None:
            self._images = np.load(self.images_path, mmap_mode="r")
        row = int(self.rows[i])
        img = torch.from_numpy(np.array(self._images[row])).permute(2, 0, 1)  # HWC -> CHW
        return self.transform(img), int(self.labels[i]), row


def _loader(ds: Dataset, cfg: Config, shuffle: bool) -> DataLoader:
    # The generator fixes the shuffle order and the worker seeds. With
    # num_workers=0, augmentation uses the global torch RNG instead, so call
    # utils.set_seed(cfg.seed) before building loaders (run_experiment does).
    generator = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.num_workers > 0,
        generator=generator,
        drop_last=False,
    )


def build_dataloaders(cfg: Config) -> DataBundle:
    """Build train/val/test loaders for cfg.split at cfg.resolution."""
    index = load_index()
    split = load_split(cfg.split)
    df = index.merge(split, on="image_id", how="inner", validate="one_to_one")
    if len(df) != len(index):
        raise RuntimeError(f"{cfg.split}.csv does not cover every image in index.csv")

    class_names = load_class_names()
    images = np.load(IMAGES, mmap_mode="r")
    parts = {name: df[df["split"] == name] for name in ("train", "val", "test")}
    mean, std = norm_stats(cfg.split, images, parts["train"]["row"].to_numpy())

    datasets = {
        name: WildlifeDataset(
            IMAGES, part["row"], part["class_idx"],
            build_transforms(cfg, mean, std, train=(name == "train")),
        )
        for name, part in parts.items()
    }
    counts = torch.bincount(
        torch.tensor(parts["train"]["class_idx"].to_numpy(dtype=np.int64)),
        minlength=len(class_names))

    return DataBundle(
        train=_loader(datasets["train"], cfg, shuffle=True),
        val=_loader(datasets["val"], cfg, shuffle=False),
        test=_loader(datasets["test"], cfg, shuffle=False),
        class_names=class_names,
        train_class_counts=counts,
        test_index=parts["test"].reset_index(drop=True),
        mean=mean,
        std=std,
    )
