"""Tag each image as day or night. Owner: Data lead.

Night infrared frames are grayscale, so their three colour channels are
nearly identical. For each image:
    gray_score = mean over pixels of (|R-G| + |G-B| + |R-B|) / 3
An image is tagged night when gray_score < --threshold. On this dataset the
scores are bimodal (IR frames score exactly 0), so the threshold is not
sensitive. Note: the cameras also use IR mode at dawn/dusk and in low light,
so "night" here really means "IR-mode frame"; say so in the paper.

Adds gray_score, brightness and is_night to data/processed/index.csv.

For the required eye check, writes 100 tagged frames (50 tagged night,
50 tagged day, fixed seed) to:
    results/daynight_check.csv   id, image_id, tag, human_tag (blank), note
    figures/daynight_check.png   numbered contact sheet to look at
Fill in human_tag (day/night) and run with --score-check to get the error rate.

Usage:
  python scripts/tag_day_night.py
  python scripts/tag_day_night.py --score-check
"""

import argparse

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import _path  # noqa: F401
from src.config import DATA_DIR, FIGURES_DIR, RESULTS_DIR

CHECK_SEED = 0
CHECK_PER_TAG = 50
INDEX = DATA_DIR / "processed" / "index.csv"
IMAGES = DATA_DIR / "processed" / "images_128.npy"
CHECK_CSV = RESULTS_DIR / "daynight_check.csv"
CHECK_PNG = FIGURES_DIR / "daynight_check.png"


def gray_scores(images: np.ndarray, batch: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Return (gray_score, brightness) per image, processed in batches to save RAM."""
    scores, bright = [], []
    for i in range(0, len(images), batch):
        x = images[i:i + batch].astype(np.int16)
        r, g, b = x[..., 0], x[..., 1], x[..., 2]
        diff = (np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3
        scores.append(diff.mean(axis=(1, 2)))
        bright.append(x.mean(axis=(1, 2, 3)))
    return np.concatenate(scores), np.concatenate(bright)


def write_check_sample(df: pd.DataFrame, images: np.ndarray) -> None:
    parts = [
        df[df.is_night == tag].sample(CHECK_PER_TAG, random_state=CHECK_SEED)
        for tag in (True, False)
    ]
    sample = pd.concat(parts).sample(frac=1, random_state=CHECK_SEED).reset_index(drop=True)
    sample.insert(0, "id", range(1, len(sample) + 1))
    out = sample[["id", "image_id", "row", "is_night", "gray_score", "brightness"]].copy()
    out["tag"] = np.where(out.is_night, "night", "day")
    out["human_tag"] = ""
    out["note"] = ""
    RESULTS_DIR.mkdir(exist_ok=True)
    out.drop(columns="is_night").to_csv(CHECK_CSV, index=False)

    # Contact sheet: number only, not the tag, so the eye check is blind.
    cols, tile = 10, 128
    sheet = Image.new("RGB", (cols * tile, ((len(sample) + cols - 1) // cols) * tile))
    for k, row in enumerate(sample.itertuples()):
        im = Image.fromarray(np.asarray(images[row.row]))
        ImageDraw.Draw(im).rectangle((0, 0, 22, 12), fill=(0, 0, 0))
        ImageDraw.Draw(im).text((2, 1), str(row.id), fill=(255, 255, 0))
        sheet.paste(im, ((k % cols) * tile, (k // cols) * tile))
    FIGURES_DIR.mkdir(exist_ok=True)
    sheet.save(CHECK_PNG)


def score_check() -> None:
    chk = pd.read_csv(CHECK_CSV, keep_default_na=False)
    done = chk[chk.human_tag.str.strip() != ""]
    if done.empty:
        raise SystemExit(f"Fill in human_tag in {CHECK_CSV} first.")
    wrong = done[done.tag != done.human_tag.str.strip().str.lower()]
    print(f"Checked {len(done)} frames, {len(wrong)} disagree "
          f"-> error rate {len(wrong) / len(done):.1%}")
    for tag in ("night", "day"):
        sub = done[done.tag == tag]
        if len(sub):
            print(f"  tagged {tag}: {(sub.tag != sub.human_tag.str.strip().str.lower()).sum()}"
                  f"/{len(sub)} wrong")
    if len(wrong):
        print(wrong[["id", "image_id", "tag", "human_tag", "note"]].to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--threshold", type=float, default=2.0)
    p.add_argument("--score-check", action="store_true",
                   help="report the error rate from the filled-in check CSV")
    args = p.parse_args()

    if args.score_check:
        score_check()
        return

    images = np.load(IMAGES, mmap_mode="r")
    df = pd.read_csv(INDEX, dtype={"image_id": str, "capture_id": str, "group_id": str})
    assert len(df) == len(images), "index.csv and images file do not match"

    score, bright = gray_scores(images)
    df["gray_score"] = score.round(3)
    df["brightness"] = bright.round(1)
    df["is_night"] = score < args.threshold
    df.to_csv(INDEX, index=False)

    print(f"Threshold {args.threshold}: {df.is_night.mean():.1%} tagged night "
          f"({df.is_night.sum():,} of {len(df):,})")
    print("gray_score histogram:")
    edges = [0, 0.5, 1, 2, 3, 5, 10, 20, 50, 1000]
    counts, _ = np.histogram(score, bins=edges)
    for lo, hi, c in zip(edges[:-1], edges[1:], counts):
        print(f"  {lo:>5}-{hi:<5} {c:7,d}")
    print("Night share by class:")
    print(df.groupby("label", sort=False).is_night.mean().map("{:.0%}".format).to_string())

    write_check_sample(df, images)
    print(f"Wrote {CHECK_CSV} and {CHECK_PNG} for the 100-frame eye check.")


if __name__ == "__main__":
    main()
