"""Build the working subset. Owner: Data lead.

Input: the extracted image folder, one sub-folder per class:
    <source>/DEER/2007873_0.jpeg   (file name = <capture_id>_<frame>.jpeg)

Steps:
  1. Scan every class folder and count images (labels = folder names).
  2. Keep the chosen classes (COMMON + EMPTY + UNCOMMON below) and save them to
     configs/classes.json so every script uses the same class list.
  3. Cap each common class at CAP images, sampling whole capture events (all
     frames of one trigger stay together). Keep every uncommon-species image.
  4. Resize each kept image once to SIZE x SIZE and write them all into one
     uint8 array: <out>/images_128.npy, shape (N, SIZE, SIZE, 3).
  5. Write <out>/index.csv, one row per image:
       image_id, row, label, class_idx, capture_id, frame, group_id, is_common
     group_id = capture_id for now. If the metadata (meta_data.tar.gz) gives a
     camera site ID, make_splits.py should group by site instead.

Usage:
  python scripts/prepare_data.py --source "C:/.../snapshot_wisconsin/all" --dry-run
  python scripts/prepare_data.py --source "C:/.../snapshot_wisconsin/all"
  python scripts/prepare_data.py --source ... --out tmp/ --limit-per-class 20   # quick test
"""

import argparse
import json
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import _path  # noqa: F401
from src.config import DATA_DIR, PROJECT_ROOT

SUBSET_SEED = 0  # fixed; independent of the training seeds
CAP = 5000
SIZE = 128

# Class choice: the team should confirm these lists and record the reasons
# in the paper's Data section. Counts are from the full 497,160-image folder.
COMMON = [
    "DEER",                   # 222,502
    "SQUIRRELSANDCHIPMUNKS",  # 36,891
    "RACCOON",                # 24,275
    "TURKEY",                 # 11,517
    "COTTONTAIL",             # 7,620
    "COYOTE",                 # 6,504
    "ELK",                    # 5,859
]
EMPTY = ["blank"]             # 156,561 -> capped like a common class
UNCOMMON = [                  # kept in full for RQ2
    "BEAR",                   # 2,310
    "SNOWSHOEHARE",           # 2,028
    "FOXRED",                 # 1,653
    "OPOSSUM",                # 1,551
    "PORCUPINE",              # 1,458
    "FOXGRAY",                # 1,371
    "BOBCAT",                 # 1,017
]


def scan(source: Path) -> dict[str, list[str]]:
    """Return {class folder: sorted file names} for every class folder."""
    out = {}
    for entry in sorted(os.scandir(source), key=lambda e: e.name):
        if entry.is_dir():
            out[entry.name] = sorted(
                f.name for f in os.scandir(entry.path)
                if f.is_file() and f.name.lower().endswith((".jpg", ".jpeg"))
            )
    return out


def parse_name(name: str) -> tuple[str, int]:
    """'2007873_1.jpeg' -> ('2007873', 1)"""
    stem = name.rsplit(".", 1)[0]
    capture, frame = stem.rsplit("_", 1)
    return capture, int(frame)


def cap_by_capture(files: list[str], cap: int, rng: random.Random) -> list[str]:
    """Pick whole capture events at random until adding another would pass `cap`."""
    by_capture = defaultdict(list)
    for f in files:
        by_capture[parse_name(f)[0]].append(f)
    captures = sorted(by_capture)
    rng.shuffle(captures)
    kept = []
    for c in captures:
        if len(kept) + len(by_capture[c]) > cap:
            continue
        kept.extend(by_capture[c])
        if len(kept) == cap:
            break
    return sorted(kept)


def select(files_by_class, limit_per_class=None) -> pd.DataFrame:
    rng = random.Random(SUBSET_SEED)
    classes = COMMON + EMPTY + UNCOMMON
    missing = [c for c in classes if c not in files_by_class]
    if missing:
        raise SystemExit(f"Class folders not found: {missing}")

    rows = []
    for class_idx, label in enumerate(classes):
        files = files_by_class[label]
        is_common = label not in UNCOMMON
        cap = CAP if is_common else None
        if limit_per_class is not None:
            cap = min(cap or limit_per_class, limit_per_class)
        if cap is not None and len(files) > cap:
            files = cap_by_capture(files, cap, rng)
        for f in files:
            capture, frame = parse_name(f)
            rows.append({
                "image_id": f.rsplit(".", 1)[0],
                "label": label,
                "class_idx": class_idx,
                "capture_id": capture,
                "frame": frame,
                "group_id": capture,
                "is_common": is_common,
                "file": f"{label}/{f}",
            })
    df = pd.DataFrame(rows)
    df.insert(1, "row", range(len(df)))
    return df


def load_resized(path: str) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def write_images(df: pd.DataFrame, source: Path, out: Path, workers: int) -> None:
    arr = np.lib.format.open_memmap(
        out / f"images_{SIZE}.npy", mode="w+", dtype=np.uint8,
        shape=(len(df), SIZE, SIZE, 3),
    )
    paths = [str(source / f) for f in df["file"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, img in enumerate(pool.map(load_resized, paths, chunksize=64)):
            arr[i] = img
            if (i + 1) % 2000 == 0 or i + 1 == len(paths):
                print(f"  resized {i + 1:,}/{len(paths):,}", flush=True)
    arr.flush()
    del arr


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", type=Path, required=True,
                   help="folder that contains the class folders (…/snapshot_wisconsin/all)")
    p.add_argument("--out", type=Path, default=DATA_DIR / "processed")
    p.add_argument("--dry-run", action="store_true", help="print counts, write nothing")
    p.add_argument("--limit-per-class", type=int, default=None, help="small test runs only")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()

    print(f"Scanning {args.source} ...")
    files_by_class = scan(args.source)
    total = sum(len(v) for v in files_by_class.values())
    print(f"{len(files_by_class)} class folders, {total:,} images")

    df = select(files_by_class, args.limit_per_class)
    counts = df.groupby("label", sort=False).agg(
        images=("image_id", "size"), captures=("capture_id", "nunique"),
        available=("label", lambda s: len(files_by_class[s.iloc[0]])),
        common=("is_common", "first"))
    print(counts.to_string())
    print(f"Working subset: {len(df):,} images, {df['capture_id'].nunique():,} captures")
    if args.dry_run:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    classes_json = PROJECT_ROOT / "configs" / "classes.json"
    if args.limit_per_class is None:
        classes_json.parent.mkdir(exist_ok=True)
        classes_json.write_text(json.dumps(
            {"classes": COMMON + EMPTY + UNCOMMON, "common": COMMON + EMPTY,
             "uncommon": UNCOMMON, "cap": CAP, "size": SIZE, "seed": SUBSET_SEED},
            indent=2))
        print(f"Wrote {classes_json}")

    print(f"Resizing to {SIZE}x{SIZE} with {args.workers} workers ...")
    write_images(df, args.source, args.out, args.workers)
    df.drop(columns="file").to_csv(args.out / "index.csv", index=False)
    print(f"Wrote {args.out / f'images_{SIZE}.npy'} and {args.out / 'index.csv'}")


if __name__ == "__main__":
    main()
