# Identifying Wisconsin Wildlife in Trail-Camera Images

AI 320 final project. We train convolutional neural networks (CNNs) to identify
15 classes in Snapshot Wisconsin trail-camera photos: 14 species plus `blank`.

The project has two parts:

1. **The graded project.** Small CNNs are trained from scratch to answer three
   research questions (RQ1 to RQ3).
2. **A pretrained comparison, outside the course rules.** A MegaDetector,
   ConvNeXt and SpeciesNet ensemble shows how far the same data can go with
   current practice. It is then tested, locked, on an outside dataset (ENA24).

Macro-F1 (the unweighted mean of the per-class F1 scores) is the main metric
throughout, because it gives rare species the same weight as deer.

## Headline results

| Model | Evaluated on | Macro-F1 |
| --- | --- | --- |
| B0, from scratch (3 seeds) | Snapshot Wisconsin, grouped test split (7,704 images) | 0.585 ± 0.010 |
| B0, from scratch (3 seeds) | Snapshot Wisconsin, random split | 0.639 ± 0.010 |
| Best ablation (6 blocks + residual) | Snapshot Wisconsin, grouped test split | 0.651 |
| Pretrained ensemble `sn_all` | Snapshot Wisconsin, grouped test split | 0.834 |
| `sn_all`, locked, no retraining | ENA24, 11 shared classes, resized to 329 px | 0.849 |
| `sn_all`, locked, no retraining | ENA24, 11 shared classes, full resolution | 0.879 |
| `sn_all`, locked, no retraining | New unpublished dataset | *pending, see [external validation](docs/external_validation.md#3-unpublished-dataset-pending)* |

- **RQ1.** A random image-level split overstates macro-F1 by 0.054, which is
  more than five times the seed-to-seed spread.
- **RQ2.** B0 recalls common species much better than uncommon ones (0.696
  against 0.422). Night frames are about 8 points less accurate than day frames.
- **RQ3.** Depth matters most: 3 blocks score 0.403 and 6 blocks score 0.645.
- **Transfer.** The locked pretrained ensemble lost nothing on a dataset from
  another region. At full resolution it went up, which points to the 329 px
  source images as the ceiling at home.
- **Deer against other.** The locked deer pipeline is the deer-only setup
  (MegaDetector plus two binary ConvNeXt deer models, isotonic calibration,
  0.95 cutoff). It made no false deer calls on the test split and auto-labelled
  50% of deer photos. Details in
  [docs/results.md](docs/results.md#4-deer-against-other-dnr-requirement).

The full numbers are in [docs/results.md](docs/results.md).

## Documentation

| Document | What it covers |
| --- | --- |
| [docs/results.md](docs/results.md) | Every reported F1 score: RQ1 to RQ3, the pretrained pipeline, ENA24, deer against other, and noise-aware retraining |
| [docs/pipeline.md](docs/pipeline.md) | Design of the from-scratch data and training pipeline, and why it is built that way |
| [pretrained/README.md](pretrained/README.md) | The pretrained pipeline round by round (on the `pretrained-pipeline` branch) |
| [docs/external_validation.md](docs/external_validation.md) | Cross-dataset testing: the ENA24 protocol and results, and the protocol for the upcoming unpublished dataset |
| [docs/reproduce.md](docs/reproduce.md) | Commands to reproduce every result, from data download to figures |
| [datasets/ena24/README.md](datasets/ena24/README.md) | How ENA24 was downloaded and mapped onto the project classes |

## Classes

| Group | Classes |
| --- | --- |
| Common (capped at 5,000 images each) | deer, squirrels and chipmunks, raccoon, turkey, cottontail, coyote, elk, blank |
| Uncommon | bear, snowshoe hare, red fox, opossum, porcupine, gray fox, bobcat |

The list and order are fixed in `configs/classes.json`, which every script reads.

## Quick start

```powershell
git clone https://github.com/alanhaddon/snapshot-wisconsin-cnn
cd snapshot-wisconsin-cnn
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import torch, torchvision, pandas, sklearn, matplotlib, PIL; print('Environment ready')"
```

The dataset is not in the repository. To download it and run every step, see
[docs/reproduce.md](docs/reproduce.md).

## Repository layout

```text
configs/     classes.json, the class list every script uses
src/         shared code: config, data loading, models, training, metrics
scripts/     data preparation, splits, experiments (run_b0, run_a1..a5), evaluation, figures
splits/      grouped.csv and random.csv, committed
results/     runs.csv, summary and RQ2 tables, per-image predictions, confusion matrices, audit sheets
figures/     paper figures, tables and the error gallery
docs/        design notes, results, external validation, reproduction guide
pretrained/  pretrained pipeline (pretrained-pipeline and deer-vs-other branches only)
datasets/    external test-set indexes such as ENA24
logs/        weekly team logs (week<n>_<name>.md)
```

## Branches

| Branch | Contents |
| --- | --- |
| `main`, `pipeline-setup` | From-scratch code, splits, all 22 runs, summary and RQ2 tables, paper figures, label-audit sample |
| `pretrained-pipeline` | MegaDetector, ConvNeXt and SpeciesNet code (`pretrained/`), round 0 to 3 results (`results/pretrained/`) |
| `deer-vs-other` | Deer-against-other classifier for the DNR's 95% confidence rule (`results/deer/`) |
| `claude/project-thread-icf8x7` | ENA24 label map, index of 5,222 images and build script (`datasets/ena24/`) |

**Not in GitHub.** Trained weights (`*.pt`), MegaDetector outputs, cached
probabilities, the 329 px images and the ENA24 run outputs are git-ignored.
They live on the training laptop under `checkpoints/` and `pretrained/outputs/`.

## Rules the project follows

1. The graded models are trained from scratch. Pretrained results are only
   ever shown as a clearly labelled comparison.
2. Every model choice, threshold and ensemble is picked on validation. The test
   set is scored once per run.
3. Frames from the same capture event stay in the same split, and
   `scripts/check_leakage.py` must pass before any training.
4. External datasets are test sets only. They are never used for training or tuning.

## Team

AI 320, Fall 2026. Weekly logs are in `logs/`.
