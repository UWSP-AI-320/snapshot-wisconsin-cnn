"""Create splits/grouped.csv and splits/random.csv (70/15/15). Owner: Data lead.

Grouped (main result): every image with the same group_id goes to the same
split. group_id is the capture event (all frames of one trigger) unless
--sites is given, in which case it becomes the camera site ID from the
metadata. Groups are assigned with StratifiedGroupKFold (20 folds:
14 train, 3 val, 3 test) so every class, including the uncommon ones, is
represented in all three splits in roughly 70/15/15 proportions.

Random (RQ1 only): individual images shuffled 70/15/15, ignoring groups.
Frames of one capture can land in different splits; that leakage is what
RQ1 measures.

Both splits use the same images and a fixed SPLIT_SEED, chosen before any
model was trained.

Usage:
  python scripts/make_splits.py
  python scripts/make_splits.py --sites data/metadata/capture_sites.csv   # capture_id,site_id
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import _path  # noqa: F401
from src.config import DATA_DIR, SPLITS_DIR

SPLIT_SEED = 0  # fixed; independent of the training seeds
N_FOLDS = 20
FOLDS = {"train": range(0, 14), "val": range(14, 17), "test": range(17, 20)}
INDEX = DATA_DIR / "processed" / "index.csv"


def make_grouped_split(df: pd.DataFrame) -> pd.Series:
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df["class_idx"], df["group_id"])):
        fold[idx] = k
    split = np.empty(len(df), dtype=object)
    for name, ks in FOLDS.items():
        split[np.isin(fold, list(ks))] = name
    return pd.Series(split, index=df.index)


def make_random_split(df: pd.DataFrame) -> pd.Series:
    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(len(df))
    n_train, n_val = round(0.70 * len(df)), round(0.15 * len(df))
    split = np.empty(len(df), dtype=object)
    split[order[:n_train]] = "train"
    split[order[n_train:n_train + n_val]] = "val"
    split[order[n_train + n_val:]] = "test"
    return pd.Series(split, index=df.index)


def summarise(df: pd.DataFrame, col: str) -> None:
    table = pd.crosstab(df["label"], df[col])[["train", "val", "test"]]
    table = table.loc[df["label"].unique()]
    share = table.div(table.sum(axis=1), axis=0)
    out = table.astype(str) + share.map(lambda x: f" ({x:.0%})")
    print(f"\n{col} split (images per class):")
    print(out.to_string())
    totals = table.sum()
    print("total: " + ", ".join(f"{k} {v:,} ({v / totals.sum():.1%})" for k, v in totals.items()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sites", type=Path, default=None,
                   help="optional CSV with capture_id,site_id to group by camera site")
    args = p.parse_args()

    df = pd.read_csv(INDEX, dtype={"image_id": str, "capture_id": str, "group_id": str})
    if args.sites:
        sites = pd.read_csv(args.sites, dtype=str)[["capture_id", "site_id"]]
        df = df.drop(columns="group_id").merge(sites, on="capture_id", how="left")
        if df["site_id"].isna().any():
            raise SystemExit(f"{df.site_id.isna().sum()} images have no site_id in {args.sites}")
        df = df.rename(columns={"site_id": "group_id"})
        df.to_csv(INDEX, index=False)  # keep index.csv in sync with the grouping used
        print(f"Grouping by camera site ({df.group_id.nunique():,} sites)")
    else:
        print(f"Grouping by capture event ({df.group_id.nunique():,} captures). "
              "Pass --sites to group by camera site.")

    df["grouped"] = make_grouped_split(df)
    df["random"] = make_random_split(df)

    SPLITS_DIR.mkdir(exist_ok=True)
    for col in ("grouped", "random"):
        df[["image_id", col]].rename(columns={col: "split"}).to_csv(
            SPLITS_DIR / f"{col}.csv", index=False)
        summarise(df, col)
    print(f"\nWrote {SPLITS_DIR / 'grouped.csv'} and {SPLITS_DIR / 'random.csv'}. "
          "Run scripts/check_leakage.py next.")


if __name__ == "__main__":
    main()
