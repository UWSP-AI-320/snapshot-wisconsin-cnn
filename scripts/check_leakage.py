"""Prove that no group appears in more than one grouped split. Owner: Data lead.

Checks on splits/grouped.csv (any failure -> exit code 1):
  1. every image in index.csv has exactly one split, and vice versa
  2. no group_id appears in two of train/val/test
  3. no capture_id appears in two splits (frames of one trigger stay together)
  4. every class has at least one image in train, val and test

For contrast, also reports how many captures the random split breaks
across splits: that is the leakage RQ1 measures.

Usage: python scripts/check_leakage.py
"""

import sys

import pandas as pd

import _path  # noqa: F401
from src.config import DATA_DIR, SPLITS_DIR

INDEX = DATA_DIR / "processed" / "index.csv"


def spread(df: pd.DataFrame, key: str) -> pd.Series:
    """Number of distinct splits each value of `key` appears in."""
    return df.groupby(key)["split"].nunique()


def main() -> int:
    index = pd.read_csv(INDEX, dtype={"image_id": str, "capture_id": str, "group_id": str})
    failures = []

    for name in ("grouped", "random"):
        split = pd.read_csv(SPLITS_DIR / f"{name}.csv", dtype={"image_id": str})
        df = index.merge(split, on="image_id", how="outer", indicator=True)
        print(f"\n== {name} split")

        unmatched = (df["_merge"] != "both").sum()
        dupes = split["image_id"].duplicated().sum()
        ok = unmatched == 0 and dupes == 0
        print(f"[{'PASS' if ok else 'FAIL'}] every image has exactly one split "
              f"({unmatched} unmatched, {dupes} duplicated)")
        if not ok:
            failures.append(f"{name}: image/split mismatch")
            continue

        groups = spread(df, "group_id")
        captures = spread(df, "capture_id")
        if name == "grouped":
            for key, s in (("group_id", groups), ("capture_id", captures)):
                bad = s[s > 1]
                print(f"[{'PASS' if bad.empty else 'FAIL'}] no {key} in more than one split "
                      f"({len(bad)} of {len(s):,} leak)")
                if not bad.empty:
                    failures.append(f"grouped: {len(bad)} {key}s leak")
                    print("   e.g.", list(bad.index[:5]))

            present = pd.crosstab(df["label"], df["split"])
            missing = [(lab, sp) for lab in present.index for sp in ("train", "val", "test")
                       if present.get(sp, pd.Series(dtype=int)).get(lab, 0) == 0]
            print(f"[{'PASS' if not missing else 'FAIL'}] every class in train, val and test"
                  + (f" (missing: {missing})" if missing else ""))
            if missing:
                failures.append("grouped: classes missing from a split")
        else:
            broken = (captures > 1).sum()
            print(f"[INFO] {broken:,} of {len(captures):,} captures "
                  f"({broken / len(captures):.0%}) have frames in more than one split")

    print()
    if failures:
        print("LEAKAGE CHECK FAILED: " + "; ".join(failures))
        return 1
    print("LEAKAGE CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
