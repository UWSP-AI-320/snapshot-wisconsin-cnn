# Pipeline design

How the code in `src/` and `scripts/` fits together, and why it is built this
way. The README has the commands; this file has the reasoning.

## Status

- Working and tested: `prepare_data.py`, `tag_day_night.py`, `make_splits.py`,
  `check_leakage.py`, `src/data.py`, `src/models.py`, `src/metrics.py`,
  `src/train.py`, `smoke_test.py`, and the experiment scripts
  (`run_b0.py`, `run_a1.py` … `run_a5.py`), `rescore_test.py`, `evaluate.py`.
- Working: `generate_figures.py` (all paper figures and tables from the
  `evaluate.py` outputs).
- Working: `make_audit_sample.py` (label-audit sample, sheets and per-student
  files). `evaluate.py` scores the audit once labels are filled in.
- Waiting on people: the label audit itself (`results/audit/HOW_TO_LABEL.md`).

## Data flow

```text
prepare_data   -> data/processed/images_128.npy + index.csv, configs/classes.json
tag_day_night  -> adds is_night to index.csv; results/daynight_check.csv for the eye check
make_splits    -> splits/grouped.csv, splits/random.csv
check_leakage  -> must pass before any training
run_b0 / run_a1..a5 -> results/runs.csv, results/predictions/, results/history/
make_audit_sample -> results/audit/ (blind sample: 300 + 30 shared test photos)
evaluate       -> results/summary.csv, rq2*.csv, per_class.csv, eval_runs.csv, confusion/; audit_results.csv, audit_summary.csv once the audit is filled in
generate_figures -> figures/fig1-5, loss_curves, val_curves_all, table3/4 (.csv/.tex), error_gallery/
```

## Design decisions

1. **One config, one change per ablation.** `src/config.py` holds a frozen
   `Config` dataclass whose defaults are B0. Ablations call
   `ablation(field=value)`, so it is visible that exactly one thing changed.
2. **One training engine.** `src/train.run_experiment(cfg)` is the only place
   that trains. It early-stops on validation macro-F1 (patience 10), evaluates
   the test set once with the best checkpoint, and writes a row to
   `results/runs.csv`. It checkpoints every epoch and resumes after a crash.
3. **Save predictions, analyse later.** Each run writes per-image test
   predictions to `results/predictions/`, joined with `is_night` and
   `is_common`, with the top-3 classes and their softmax probabilities
   (`top1_label`/`top1_prob` … `top3_label`/`top3_prob`; `confidence` =
   `top1_prob`). RQ2, the confusion matrix and the error gallery need no
   retraining. `scripts/rescore_test.py` rewrites these files from the saved
   `best.pt` checkpoints without retraining and checks them against `runs.csv`.
4. **One metrics module.** `src/metrics.py` is the only place metrics are
   computed. Subset macro-F1 (e.g. night only) averages over the classes
   present in that subset.
5. **In-memory data.** Images are stored once as a uint8 `.npy` array, opened
   with memory mapping inside each DataLoader worker.
6. **Fixed seeds, separate roles.** `SUBSET_SEED`, `SPLIT_SEED` and
   `AUDIT_SEED` are 0. Training seeds are 42/43/44 (B0) and 42/43
   (ablations). Changing a training seed never changes the data split.
   `num_workers` (default 4) changes the augmentation stream, so keep it the
   same for every reported run.
7. **Smoke runs are separate.** Runs with `max_batches` set write to
   `results/smoke/` and never touch the test set.

## Choices to state in the paper

- Classes: 7 common species + `blank` + 7 uncommon species (see
  `configs/classes.json` and the lists in `scripts/prepare_data.py`).
- Common classes capped at 5,000 images by sampling whole capture events.
- Grouped split groups by **capture event**: the published image folder has no
  site IDs. With the metadata, run `make_splits.py --sites <capture_id,site_id csv>`.
- Day/night: a frame is "night" when its colour channels are identical
  (IR mode). IR mode is also used at dawn/dusk, so "night" means "IR frame".
  Checked by eye on 100 frames (50 tagged each way, `results/daynight_check.csv`):
  97 agree, error rate 3%. All 50 "day" tags are right; the 3 errors are
  bright grayscale frames tagged "night" that look like daytime (3 of 50
  night tags, about 6%). Errors only go that way, so the night group contains
  a few daytime IR frames and the day group is clean.
- 6-block models cap channels at 256: 32, 64, 128, 256, 256, 256.
- A2 residual blocks use a 1x1 conv + BN shortcut where channels change.
- Early-stopping patience is 10 epochs. It was 5 at first, but val macro-F1
  moves by up to ±0.05 between epochs, so 5 stopped four ablation runs while
  they were still improving (A1 blocks=3 s42/s43, A1 blocks=6 s43, A2 s42).
  Those four were re-run with 10. No other run stopped early, so their results
  are the same under either value even though `runs.csv` records 5.

## Local GPU

The project `requirements.txt` installs CPU PyTorch. To train on an NVIDIA
GPU, create a separate environment and install the CUDA build of the same
versions first:

```bash
python -m venv .venv-gpu
.venv-gpu/Scripts/python -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
.venv-gpu/Scripts/python -m pip install -r requirements.txt
```

Measured on an RTX 4050 Laptop GPU: a B0 run (30 epochs) takes ~18 minutes.
CPU-side augmentation, not the GPU, is the bottleneck.

## Open questions

- Grouping by camera site needs `meta_data.tar.gz` from the UMN repository.
