"""Sample images for the label audit. Shared by all three students.

Randomly samples 300 grouped-TEST images (100 per student) plus 30 extra
images that all three label, at most one image per capture event so no two
sampled photos show the same moment. Volunteer labels are NOT included in any
file the students see, so the check is blind.

Writes, under results/audit/:
  audit_template.csv          the full assignment: item, image_id, assigned_to,
                              sheet, and blank columns your_label, confidence
                              (high/low), note
  audit_<student>.csv         that student's 130 rows (100 own + 30 shared) to
                              fill in; one file each so edits never conflict
  sheet_<student>.jpg         contact sheet of the student's 100 images, numbered
  sheet_shared.jpg            contact sheet of the 30 shared images, numbered S1..S30
  HOW_TO_LABEL.md             instructions and the allowed labels

Fill in your_label with an animal name from HOW_TO_LABEL.md (or its dataset
code), "blank" for no animal, or "unknown". scripts/evaluate.py then scores
the audit (disagreement per class, Fleiss' kappa on the shared 30, and B0
macro-F1 under volunteer vs. team labels).

Usage:
  python scripts/make_audit_sample.py --source "C:/.../snapshot_wisconsin/all"
  python scripts/make_audit_sample.py --students alan jordan sam --source ...
Without --source the sheets use the 128 x 128 training images (harder to read).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import _path  # noqa: F401
from src.config import RESULTS_DIR
from src.data import ANIMAL_NAMES, IMAGES, load_index, load_split

AUDIT_SEED = 0
PER_STUDENT = 100
SHARED = 30
AUDIT_DIR = RESULTS_DIR / "audit"
TILE = 329          # the published images are 329 x 329
COLS = 10


def sample(students: list[str]) -> pd.DataFrame:
    idx = load_index().merge(load_split("grouped"), on="image_id")
    test = idx[idx.split == "test"]
    rng = np.random.default_rng(AUDIT_SEED)
    # one random frame per capture, then a random set of captures
    per_capture = test.groupby("capture_id", sort=True).sample(n=1, random_state=AUDIT_SEED)
    need = SHARED + PER_STUDENT * len(students)
    if len(per_capture) < need:
        raise SystemExit(f"only {len(per_capture)} test captures, need {need}")
    pick = per_capture.iloc[rng.permutation(len(per_capture))[:need]].reset_index(drop=True)

    rows = []
    shared = pick.iloc[:SHARED]
    for s in students:
        for k, r in enumerate(shared.itertuples(), 1):
            rows.append({"item": f"S{k}", "image_id": r.image_id, "assigned_to": s,
                         "sheet": "sheet_shared.jpg", "shared": True, "row": r.row, "label": r.label})
    for j, s in enumerate(students):
        own = pick.iloc[SHARED + j * PER_STUDENT: SHARED + (j + 1) * PER_STUDENT]
        for k, r in enumerate(own.itertuples(), 1):
            rows.append({"item": str(k), "image_id": r.image_id, "assigned_to": s,
                         "sheet": f"sheet_{s}.jpg", "shared": False, "row": r.row, "label": r.label})
    out = pd.DataFrame(rows)
    for c in ("your_label", "confidence", "note"):
        out[c] = ""
    return out


def contact_sheet(items: pd.DataFrame, path: Path, source: str | None) -> None:
    images = None if source else np.load(IMAGES, mmap_mode="r")
    n = len(items)
    rows = (n + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * TILE, rows * TILE), (255, 255, 255))
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for k, r in enumerate(items.itertuples()):
        if source:  # original file: <source>/<label>/<image_id>.jpeg; the label is not drawn
            im = Image.open(Path(source) / r.label / f"{r.image_id}.jpeg").convert("RGB")
        else:
            im = Image.fromarray(np.asarray(images[r.row]))
        im = im.resize((TILE, TILE))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 58, 28), fill=(0, 0, 0))
        d.text((4, 2), r.item, fill=(255, 255, 0), font=font)
        sheet.paste(im, ((k % COLS) * TILE, (k // COLS) * TILE))
    sheet.save(path, quality=88)


def instructions(students: list[str]) -> str:
    names = "\n".join(f"| {n} | `{c}` |" for c, n in ANIMAL_NAMES.items())
    files = "\n".join(f"- **{s}**: fill in `audit_{s}.csv`, using `sheet_{s}.jpg` (items 1-100) "
                      f"and `sheet_shared.jpg` (items S1-S30)." for s in students)
    return f"""# Label audit: how to label

Each of you checks {PER_STUDENT} test photos on your own plus the same {SHARED} shared photos.
The photos were picked at random from the grouped test split, one per capture event
(`scripts/make_audit_sample.py`, seed {AUDIT_SEED}). The dataset's labels are hidden;
label what you see, without looking them up.

{files}

For each row of your CSV, find the photo with the same number (the `item` column) on the
sheet named in the `sheet` column, then fill in:

- `your_label`: one animal name or code from the table below, `blank` if there is no
  animal, or `unknown` if you can't tell. Label the main animal if there is more than one.
- `confidence`: `high` or `low`.
- `note`: optional (e.g. "only a tail visible", "two species", "very dark").

Do not change `item`, `image_id`, `assigned_to` or `sheet`. Labels are per photo: if the
animal has left this frame, the answer is `blank` even if it was in another frame.

| Animal | Code |
| --- | --- |
{names}

When all three files are filled in, run `python scripts/evaluate.py`; it writes
`results/audit_results.csv` and `results/audit_summary.csv`.
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--students", nargs=3, default=["student1", "student2", "student3"],
                   help="three short names, used in the file names")
    p.add_argument("--source", default=None, help="folder with the original images (<label>/<id>.jpeg)")
    p.add_argument("--force", action="store_true", help="overwrite even if labels were filled in")
    args = p.parse_args()

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    for f in AUDIT_DIR.glob("audit_*.csv"):
        old = pd.read_csv(f, keep_default_na=False)
        if "your_label" in old and (old.your_label.str.strip() != "").any() and not args.force:
            raise SystemExit(f"{f.name} already has labels; pass --force to overwrite")
    for f in [*AUDIT_DIR.glob("audit_*.csv"), *AUDIT_DIR.glob("sheet_*.jpg")]:
        f.unlink()  # e.g. files for other student names from an earlier run

    a = sample(args.students)
    cols = ["item", "image_id", "assigned_to", "sheet", "your_label", "confidence", "note"]
    a[cols].to_csv(AUDIT_DIR / "audit_template.csv", index=False)
    for s in args.students:
        a.loc[a.assigned_to == s, cols].to_csv(AUDIT_DIR / f"audit_{s}.csv", index=False)
        contact_sheet(a[(a.assigned_to == s) & ~a.shared], AUDIT_DIR / f"sheet_{s}.jpg", args.source)
    contact_sheet(a[(a.assigned_to == args.students[0]) & a.shared], AUDIT_DIR / "sheet_shared.jpg",
                  args.source)
    (AUDIT_DIR / "HOW_TO_LABEL.md").write_text(instructions(args.students), encoding="utf-8")

    uniq = a.drop_duplicates("image_id")
    print(f"Sampled {len(uniq)} test images ({SHARED} shared + {PER_STUDENT} x {len(args.students)}), "
          f"one per capture, seed {AUDIT_SEED}")
    print("Volunteer labels in the sample (not written to the files):")
    print(uniq.label.map(ANIMAL_NAMES).value_counts().to_string())
    print(f"Wrote {AUDIT_DIR}: audit_template.csv, audit_<student>.csv, sheet_*.jpg, HOW_TO_LABEL.md")


if __name__ == "__main__":
    main()
