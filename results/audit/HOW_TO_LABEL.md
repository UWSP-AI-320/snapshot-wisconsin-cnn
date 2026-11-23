# Label audit: how to label

Each of you checks 100 test photos on your own plus the same 30 shared photos.
The photos were picked at random from the grouped test split, one per capture event
(`scripts/make_audit_sample.py`, seed 0). The dataset's labels are hidden;
label what you see, without looking them up.

- **alan**: fill in `audit_alan.csv`, using `sheet_alan.jpg` (items 1-100) and `sheet_shared.jpg` (items S1-S30).
- **jordan**: fill in `audit_jordan.csv`, using `sheet_jordan.jpg` (items 1-100) and `sheet_shared.jpg` (items S1-S30).
- **dean**: fill in `audit_dean.csv`, using `sheet_dean.jpg` (items 1-100) and `sheet_shared.jpg` (items S1-S30).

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
| White-tailed deer | `DEER` |
| Squirrels and chipmunks | `SQUIRRELSANDCHIPMUNKS` |
| Raccoon | `RACCOON` |
| Wild turkey | `TURKEY` |
| Eastern cottontail | `COTTONTAIL` |
| Coyote | `COYOTE` |
| Elk | `ELK` |
| No animal (blank) | `blank` |
| American black bear | `BEAR` |
| Snowshoe hare | `SNOWSHOEHARE` |
| Red fox | `FOXRED` |
| Virginia opossum | `OPOSSUM` |
| North American porcupine | `PORCUPINE` |
| Gray fox | `FOXGRAY` |
| Bobcat | `BOBCAT` |

When all three files are filled in, run `python scripts/evaluate.py`; it writes
`results/audit_results.csv` and `results/audit_summary.csv`.
