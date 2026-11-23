# AI 320 Final Project
## Identifying Wisconsin Wildlife in Trail-Camera Images

This repository contains the code, experiment configurations, data split definitions, results, and documentation for the AI 320 final project.

The project trains convolutional neural networks (CNNs) from scratch to classify Wisconsin wildlife in Snapshot Wisconsin trail-camera images.

The project evaluates:

1. The difference between random image-level and grouped train/validation/test splits.
2. Model performance on day versus night images and common versus uncommon species.
3. The effect of CNN depth, residual connections, input resolution, data augmentation, and class-weighted loss.

---

## Research Questions

### RQ1

How accurate is a CNN trained from scratch at identifying common Wisconsin wildlife species, and how much does a random image-level split overstate performance compared with a grouped split?

### RQ2

Where does the model fail?

Specifically, how does performance differ between:

- Day and night images
- Common and uncommon species

### RQ3

With a fixed compute budget, which design choices matter most?

The project evaluates:

- CNN depth
- Residual connections
- Input resolution
- Data augmentation
- Class-weighted loss

---

# Development Setup

## Prerequisites

Before cloning the repository, install:

- Python 3.11 or later
- Git

---

## Clone the Repository

Clone the repository:

```powershell
git clone <repository-url>
```

Move into the project directory:

```powershell
cd snapshot-wisconsin-cnn
```

---

## Create a Virtual Environment

Create a project-specific Python virtual environment:

```powershell
python -m venv .venv
```

The virtual environment keeps this project's Python packages isolated from other Python projects on the computer.

---

## Activate the Virtual Environment

### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

A successfully activated environment will display `(.venv)` at the beginning of the PowerShell prompt.

Example:

```text
(.venv) PS C:\path\to\snapshot-wisconsin-cnn>
```

### PowerShell Execution Policy

If PowerShell prevents the activation script from running, allow scripts for the current PowerShell session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again:

```powershell
.\.venv\Scripts\Activate.ps1
```

This execution-policy change applies only to the current PowerShell session.

---

## Install Dependencies

With the virtual environment activated, install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

The main project libraries include:

- PyTorch
- torchvision
- pandas
- scikit-learn
- matplotlib
- Pillow

---

## Verify the Environment

Verify that the main dependencies import correctly:

```powershell
python -c "import torch, torchvision, pandas, sklearn, matplotlib, PIL; print('Environment ready')"
```

Expected output:

```text
Environment ready
```

You can also verify the installed PyTorch version with:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

---

## Deactivate the Environment

When finished working on the project:

```powershell
deactivate
```

The `.venv` directory is local to each developer and is not committed to GitHub.

The project's dependency versions are recorded in:

```text
requirements.txt
```

---

# Project Structure

```text
snapshot-wisconsin-cnn/
│
├── configs/
│   └── Experiment configuration files
│
├── figures/
│   └── Generated plots, confusion matrices, and paper figures
│
├── logs/
│   └── Weekly individual project logs
│
├── results/
│   └── Experiment metrics and result CSV files
│
├── scripts/
│   └── Data preparation and experiment scripts
│
├── splits/
│   └── Grouped and random train/validation/test split files
│
├── src/
│   └── Core reusable project code
│
├── .gitignore
│   └── Files and directories excluded from Git
│
├── README.md
│   └── Project setup and reproduction instructions
│
└── requirements.txt
    └── Python project dependencies
```

---

## Directory Responsibilities

### `src/`

Contains reusable Python code shared across the experiments.

This will include:

- Dataset and DataLoader
- CNN model definitions
- Training loop
- Evaluation code
- Shared metrics
- Project utilities

Experiment scripts should use the shared code in `src/` rather than duplicating model training or metric calculations.

### `scripts/`

Contains executable scripts for:

- Data preparation
- Split generation
- Baseline B0
- A1 depth experiments
- A2 residual connection experiment
- A3 input-resolution experiments
- A4 augmentation experiments
- A5 class-weighted-loss experiment

### `configs/`

Contains experiment configuration settings.

The goal is to change experiment parameters without duplicating the entire training pipeline.

### `splits/`

Contains reproducible definitions of the project's train, validation, and test sets.

Two splitting strategies are used:

- Grouped split
- Random image-level split

The actual image dataset is not stored in this directory.

### `results/`

Contains experiment outputs and metrics.

The final version will contain a CSV recording the results of each experiment and seed.

### `figures/`

Contains generated visualizations used for analysis and the final paper, including:

- Training/loss curves
- Baseline comparison figure
- Confusion matrix
- Ablation results
- Other required figures

### `logs/`

Contains each team member's weekly project log.

Weekly logs should follow the naming convention:

```text
week<number>_<name>.md
```

For example:

```text
week2_alan.md
```

Each weekly log contains:

```markdown
# Done

# Broke or blocked

# Next
```

---

# Data

## Snapshot Wisconsin Dataset

The project uses the Snapshot Wisconsin trail-camera dataset.

The original dataset contains the trail-camera images and associated metadata used to determine wildlife labels and image grouping information.

The dataset is **not committed to this Git repository**.

---

## Local Data Directory

Local project data should be placed under:

```text
data/
```

For example:

```text
snapshot-wisconsin-cnn/
│
├── data/
│   ├── raw/
│   ├── metadata/
│   └── processed/
│
├── src/
├── scripts/
└── ...
```

The complete `data/` directory is ignored by Git.

Raw archives are also excluded from version control.

---

## Data Download and Preparation

1. Download `snapshot_wisconsin_images.tar` (14.31 GB) from the University of Minnesota repository linked in the project brief. `meta_data.tar.gz` is optional: it is only needed to group by camera site.
2. Extract the tar. The images are in one folder per class, for example:

```text
snapshot_wisconsin/all/DEER/2007873_0.jpeg
```

The folder name is the label. The file name is `<capture_id>_<frame>`; almost every capture has 3 frames. The published folder holds 497,160 images in 42 class folders.

3. Run the data-preparation commands under [Data Preparation](#data-preparation). They select the classes, resize to 128 × 128, tag day/night, build both splits, and check for leakage.

See [docs/pipeline.md](docs/pipeline.md) for the design choices behind each step.

---

# Data Splits

Two train/validation/test strategies are used.

## Grouped Split

The grouped split is the project's primary evaluation split.

Images belonging to the same relevant group are kept together so that related images cannot appear in both training and evaluation data.

The target proportions are:

```text
Training:      70%
Validation:    15%
Test:          15%
```

A leakage check will verify that a group does not appear in more than one split.

---

## Random Split

A second image-level random split is created using:

```text
Training:      70%
Validation:    15%
Test:          15%
```

The random split is used for RQ1 to determine how much image-level random splitting changes the measured performance relative to the grouped split.

The grouped split remains the primary evaluation.

---

# Baseline Model

The baseline CNN is identified as:

```text
B0
```

B0 uses:

- 128 × 128 RGB input
- Four convolutional blocks
- Channels of 32, 64, 128, and 256
- 3 × 3 convolutions
- Batch normalization
- ReLU activations
- 2 × 2 max pooling
- Global average pooling
- Dropout of 0.3
- Final linear classification layer

Training uses:

- Cross-entropy loss
- AdamW optimizer
- Learning rate: `1e-3`
- Weight decay: `1e-4`
- Cosine learning-rate schedule
- Batch size: `128`
- Maximum of 30 epochs
- Early stopping based on validation macro-F1

---

# Experiments

## B0 - Baseline

The baseline model is used as the reference for all comparisons.

B0 will be evaluated using both the grouped and random splits.

---

## A1 - Depth

Compare CNN depth using:

```text
3 blocks
4 blocks (B0)
6 blocks
```

---

## A2 - Residual Connections

Evaluate a six-block network using residual/skip connections.

The result is compared with the plain six-block model from A1.

---

## A3 - Input Resolution

Compare:

```text
64 × 64
96 × 96
128 × 128 (B0)
```

---

## A4 - Data Augmentation

Compare:

- No augmentation
- Standard B0 augmentation
- Standard augmentation plus random grayscale

---

## A5 - Loss Function

Compare the B0 cross-entropy loss with:

```text
Class-weighted cross-entropy
```

---

# Evaluation

The project's primary performance metric is:

```text
Macro-F1
```

Additional evaluation includes:

- Accuracy
- Per-class precision
- Per-class recall
- Confusion matrix

RQ1 compares random and grouped split performance.

RQ2 evaluates:

- Day versus night performance
- Common versus uncommon species performance

RQ3 compares the B0 baseline against the required ablation experiments.

---

# Running the Project

All commands below are intended to be run from the repository root:

```text
snapshot-wisconsin-cnn/
```

Activate the virtual environment before running project commands.

### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

---

## Install Dependencies

For a new clone of the repository:

```powershell
python -m pip install -r requirements.txt
```

---

# Data Preparation

## Prepare the Dataset

Check the class counts first (writes nothing):

```powershell
python scripts/prepare_data.py --source "C:/path/to/snapshot_wisconsin/all" --dry-run
```

Build the working subset:

```powershell
python scripts/prepare_data.py --source "C:/path/to/snapshot_wisconsin/all"
```

This keeps 7 common species, `blank` and 7 uncommon species (lists at the top of the script), caps each common class at 5,000 images by sampling whole capture events, and resizes everything once to 128 × 128. It writes:

```text
data/processed/images_128.npy    51,377 images, uint8, about 2.5 GB
data/processed/index.csv         one row per image
configs/classes.json             the class list every script uses
```

The sampling seed is fixed, so the output is identical on every machine.

---

## Tag Day and Night

```powershell
python scripts/tag_day_night.py
```

Adds `is_night` to `index.csv` and writes 100 frames for the by-eye check to `results/daynight_check.csv` and `figures/daynight_check.png`. Fill in the `human_tag` column, then report the error rate:

```powershell
python scripts/tag_day_night.py --score-check
```

---

## Generate Data Splits

Create the grouped and random train/validation/test splits:

```powershell
python scripts/make_splits.py
```

Generated split definitions are stored under `splits/` and committed to the repository. The grouped split groups by capture event. To group by camera site instead, pass a CSV with `capture_id,site_id` columns:

```powershell
python scripts/make_splits.py --sites data/metadata/capture_sites.csv
```

---

## Verify Group Leakage

Verify that no group occurs in more than one grouped split:

```powershell
python scripts/check_leakage.py
```

The grouped split must pass this check before model results are considered valid. The script exits with an error code if any group or capture appears in two splits.

---

## Smoke Test

Train B0 for one epoch and plot the loss curve (`figures/b0_smoke_loss.png`). Smoke runs write to `results/smoke/` and never use the test set:

```powershell
python scripts/smoke_test.py
```

For a quick check on a CPU, limit the number of batches:

```powershell
python scripts/smoke_test.py --max-batches 40
```

---

## Training on a GPU

`requirements.txt` installs CPU PyTorch. See [docs/pipeline.md](docs/pipeline.md#local-gpu) for setting up a separate environment with CUDA PyTorch. Runs resume automatically from `checkpoints/` if they are interrupted.

---

# Baseline Experiment

## B0 - Grouped Split

Run the baseline CNN using the grouped split:

```powershell
python scripts/run_b0.py --split grouped
```

The grouped split is the primary evaluation split.

---

## B0 - Random Split

Run the same baseline CNN using the random image-level split:

```powershell
python scripts/run_b0.py --split random
```

The random split is used only for the RQ1 comparison.

---

## Run B0 with a Specific Seed

```powershell
python scripts/run_b0.py --split grouped --seed 42
```

The final B0 evaluation will use three fixed seeds for each split.

---

# Ablation Experiments

The A1-A5 experiments use the grouped split.

## A1 - Network Depth

### Three-block CNN

```powershell
python scripts/run_a1.py --blocks 3 --seed 42
```

### Six-block CNN

```powershell
python scripts/run_a1.py --blocks 6 --seed 42
```

B0 provides the four-block reference model.

---

## A2 - Residual Connections

Run the six-block residual CNN:

```powershell
python scripts/run_a2.py --seed 42
```

The result is compared with the plain six-block CNN from A1.

---

## A3 - Input Resolution

### 64 x 64

```powershell
python scripts/run_a3.py --resolution 64 --seed 42
```

### 96 x 96

```powershell
python scripts/run_a3.py --resolution 96 --seed 42
```

B0 provides the 128 x 128 reference result.

---

## A4 - Data Augmentation

### No Augmentation

```powershell
python scripts/run_a4.py --augmentation none --seed 42
```

Standard augmentation is the B0 setting, so B0 provides that reference result.

### Standard Augmentation with Random Grayscale

```powershell
python scripts/run_a4.py --augmentation grayscale --seed 42
```

---

## A5 - Class-Weighted Loss

Run B0 using class-weighted cross-entropy:

```powershell
python scripts/run_a5.py --seed 42
```

---

# Evaluation

## Evaluate All Runs

Evaluate every finished run from its saved test predictions (no retraining):

```powershell
python scripts/evaluate.py
```

It writes, under `results/`:

- `eval_runs.csv`: every metric for every run and seed
- `summary.csv`: mean and standard deviation over seeds (RQ1, RQ3)
- `rq2.csv`: common vs. uncommon recall, day vs. night macro-F1 and accuracy
- `rq2_daynight_by_class.csv`: day vs. night recall per class, including recall at each class's usual vs. unusual time of day
- `per_class.csv`: precision, recall and F1 per class
- `confusion/<experiment>_<setting>_<split>.csv`: confusion matrices (counts averaged over seeds)

Metrics include macro-F1, accuracy, top-3 accuracy and the mean top-1 probability on correct and wrong predictions.

## Label Audit

Draw the blind audit sample (300 random grouped-test photos, 100 per student, plus 30 that all three label; one photo per capture event):

```powershell
python scripts/make_audit_sample.py --students <name1> <name2> <name3> --source "C:/path/to/snapshot_wisconsin/all"
```

It writes `results/audit/`: a CSV to fill in per student, numbered contact sheets, and `HOW_TO_LABEL.md`. The dataset labels are not shown. After all three CSVs are filled in, `python scripts/evaluate.py` adds `results/audit_results.csv` (disagreement per class) and `results/audit_summary.csv` (Fleiss' kappa on the shared photos, B0 macro-F1 under volunteer vs. team labels).

---

# Generate Figures

Generate every paper figure and table from saved results (run `scripts/evaluate.py` first):

```powershell
python scripts/generate_figures.py
```

It writes to `figures/`:

| File | Shows |
| --- | --- |
| `fig1_random_vs_grouped.png` | RQ1: B0 macro-F1, accuracy and top-3 accuracy, grouped vs. random split |
| `fig2_confusion_b0.png` | B0 grouped confusion matrix (row %, mean of 3 seeds) |
| `fig3_ablations.png` | RQ3: test macro-F1 per setting with seeds and change vs. B0 |
| `fig4_rq2_classes.png` | RQ2: B0 recall per animal, common vs. uncommon |
| `fig5_rq2_daynight.png` | RQ2: B0 day vs. night recall per animal |
| `loss_curves.png` | B0 training/validation loss and validation macro-F1 per epoch |
| `val_curves_all.png` | Validation macro-F1 per epoch for each ablation vs. B0 |
| `table3_rq2.csv` / `.tex` | RQ2 numbers per setting |
| `table4_ablations.csv` / `.tex` | All settings, mean ± std, change vs. B0 |
| `error_gallery/` | Most confident B0 mistakes for the six most common confusions |

The `.tex` tables need `\usepackage{booktabs}`.

---

# Experiment Results

Individual experiment results will be written under:

```text
results/
```

The project will maintain a combined run-level metrics file:

```text
results/runs.csv
```

Each experiment entry will identify information such as:

```text
experiment
split
seed
macro_f1
accuracy
runtime
```

This allows the final tables and figures to be generated from recorded experiment results rather than manually entered values.

---

# Typical Workflow

After cloning the project for the first time:

```powershell
git clone <repository-url>
cd snapshot-wisconsin-cnn

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

After obtaining the dataset:

```powershell
python scripts/prepare_data.py --source "C:/path/to/snapshot_wisconsin/all"
python scripts/tag_day_night.py
python scripts/make_splits.py
python scripts/check_leakage.py
python scripts/smoke_test.py
```

Run the baseline:

```powershell
python scripts/run_b0.py --split grouped --seed 42
```

Run evaluation:

```powershell
python scripts/evaluate.py
```

Generate figures:

```powershell
python scripts/generate_figures.py
```

---

# Reproducing Final Results

The final repository will provide commands for reproducing every reported B0 and A1-A5 experiment.

B0 will be run using three fixed seeds on both the grouped and random splits.

Each A1-A5 ablation setting will be run using two fixed seeds on the grouped split.

The final results, tables, and figures should be generated from saved experiment outputs rather than manually calculated values.

> Important: Do not use the test set to select model architecture, training settings, or hyperparameters. Model-development decisions must be based on validation results.

# Results

Experiment metrics will be recorded under:

```text
results/
```

The final project results will include:

- B0 random versus grouped comparison
- Grouped-split confusion matrix
- Day versus night comparison
- Common versus uncommon comparison
- Ablation results
- Error analysis
- Label audit results

Generated paper figures will be stored under:

```text
figures/
```

---

# Reproducibility Rules

The project follows three important rules:

1. Reported primary models are trained from scratch.
2. Model decisions are made using validation data rather than the test set.
3. Related images are kept together in the grouped split.

Random seeds will be fixed and recorded for experiment reproduction.

---

# Version Control

## Files Committed to GitHub

The repository contains:

- Source code
- Experiment scripts
- Configuration files
- Split definitions
- Metrics/results
- Figures needed for the project
- Weekly logs
- Documentation
- Dependency definitions

## Files Not Committed

The following are excluded from Git:

```text
.venv/
data/
*.tar
*.tar.gz
*.pt
*.pth
```

This prevents virtual environments, raw datasets, archives, and model-weight files from being accidentally committed.

---

# Team Workflow

Before starting work:

```powershell
git pull
```

Create or switch to the appropriate working branch as agreed upon by the team.

After completing and testing work:

```powershell
git status
git add .
git commit -m "Describe the change"
git push
```

Team members should review changes before shared code is merged.

---

# Current Project Status

Initial repository setup is complete.

Current work includes:

- [x] Git repository created
- [x] Python virtual environment configured
- [x] Core Python dependencies installed
- [x] Project directory structure created
- [x] Dataset and model-weight exclusions configured
- [x] Snapshot Wisconsin images downloaded
- [ ] Metadata (`meta_data.tar.gz`) downloaded and inspected for site IDs
- [x] Working classes selected
- [x] Images resized
- [x] Grouped split created (by capture event)
- [x] Random split created
- [x] Leakage check implemented
- [x] Day/night tagging implemented
- [x] Day/night tags checked by eye on 100 frames (3% error; see docs/pipeline.md)
- [x] Dataset/DataLoader implemented
- [x] B0 implemented
- [x] Shared metrics module implemented
- [x] B0 smoke test completed
- [x] B0 runs recorded from a committed version of the code
- [x] Test predictions include top-3 classes and softmax probabilities
- [x] Evaluation script implemented (`scripts/evaluate.py`)
- [x] Figure script implemented (`scripts/generate_figures.py`)
- [x] Label-audit sample script implemented (`scripts/make_audit_sample.py`)
- [ ] Label audit completed by the team (`results/audit/HOW_TO_LABEL.md`)
- [x] Ablation experiments completed (A1-A5, 2 seeds each)
- [ ] Final evaluation completed

---

# Notes

The README will be updated as the project develops so that a team member or reviewer can reproduce the project from a clean checkout without relying on machine-specific files or undocumented setup steps.