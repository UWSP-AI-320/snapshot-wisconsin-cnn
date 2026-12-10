# Pretrained pipeline (outside the course rules)

**This is not part of the AI 320 project.** The project requires CNNs trained
from scratch; this folder uses pretrained weights (MegaDetector and an
ImageNet ConvNeXt) to show how far the same data can go with current
practice. Keep its numbers out of the project's results and figures except
as a clearly labelled comparison.

It reuses the project's image index, the grouped split (`splits/grouped.csv`)
and `src/metrics.py`, so every number is on the same 7,704 test images as B0.

## Results

Grouped-split test set (7,704 images, the same images as B0). Threshold,
tau and blend weight were chosen on validation.

### Round 0: one seed per classifier (224 px, 10 epochs)

| Method | Macro-F1 | Accuracy | Common recall | Uncommon recall |
| --- | --- | --- | --- | --- |
| B0, from scratch (3 seeds) | 0.585 | 0.642 | 0.696 | 0.422 |
| Whole frame, per frame | 0.777 | 0.813 | 0.846 | 0.698 |
| Whole frame, per trigger | 0.800 | 0.834 | 0.868 | 0.722 |
| Detector + crop, per frame | 0.695 | 0.685 | 0.695 | 0.580 |
| Detector + crop, per trigger | 0.776 | 0.775 | 0.786 | 0.710 |
| Hybrid, per trigger (thr 0.5, tau 0.75) | 0.818 | 0.849 | 0.875 | 0.789 |
| **Blend, per trigger** (thr 0.15, tau 0, w 0.5) | **0.832** | **0.862** | **0.901** | **0.759** |

### Round 1: longer training, 288 px whole frame, flips, seeds

Crop models at 224 px and whole-frame models at 288 px, 15 epochs each,
seeds 42 and 43. The whole-frame model at 288 px needs batch size 32; at 64
it overflows the 6 GB GPU, which on Windows spills into system RAM and
crawls instead of failing.

| Blend, per trigger | Val macro-F1 | Test macro-F1 | Accuracy | Common recall | Uncommon recall |
| --- | --- | --- | --- | --- | --- |
| Round 0 (1 seed each) | 0.846 | 0.832 | 0.862 | 0.901 | 0.759 |
| Round 1, 1 seed each | 0.849 | 0.824 | 0.855 | 0.891 | 0.767 |
| Round 1, 1 seed each + flip TTA | 0.845 | 0.831 | 0.861 | 0.901 | 0.765 |
| Round 1, 2 seeds each + flip TTA | 0.857 | 0.830 | 0.859 | 0.898 | 0.764 |
| Round 0 + round 1, 3 runs each (no TTA) | 0.854 | 0.832 | 0.864 | 0.900 | 0.768 |

**Round 1 did not raise test macro-F1.** Validation went up by about 0.01,
but test stayed at 0.83, within seed-to-seed noise (two crop seeds differ by
0.009 on val).

- 288 px does not help the whole-frame model (val 0.785 against 0.792 at
  224 px). The source images are 329 px, so upscaling adds no detail.
- Five more epochs barely move the crop model (val 0.884 / 0.875 against
  0.879).
- Flip TTA and seed averaging each add about 0.01 to a single method, but
  the blend already averages two models and gains little more.
- The remaining errors are confusions the data can't easily resolve at this
  resolution (cottontail vs snowshoe hare, gray fox vs coyote, blank vs
  small squirrel). Gray fox is still the weakest class (F1 0.49).

Files: `results/pretrained/summary_{round0,round1_single,round1_single_tta,round1,round1_all}.csv`,
with matching `per_class_*.csv` and `predictions_test_*.csv` for the
best-on-validation method of each.

### Round 2: where the remaining errors come from

Before changing the model again, the round 1 errors (six-model ensemble)
were broken down, and `label_check.py` drew contact sheets of the most
common confusions (`figures/pretrained/label_check_*.png`, not committed
because they are 6.7 MB; regenerate them with the script).

- **Blank predicted as an animal (159 frames) is not a detector problem.**
  Only 15 of them come from triggers where the detector fired at >= 0.15.
  The rest are triggers with no detection, where the whole-frame model
  guesses an animal, usually squirrel (66). The sheets show these frames are
  really empty, often washed-out white. The whole-frame model has learned
  "empty-looking frame -> squirrel" because many squirrel triggers have no
  visible squirrel in their frames. A blank class for the crop model
  would fix at most about 15 errors, so it was not built.
- **Snowshoe hare vs cottontail** errors are almost all night infrared
  frames with an animal 10 to 30 px wide. At 329 px there is little left to
  separate them.
- **Gray fox vs coyote** errors are also mostly night infrared. A few could be
  mislabels, but that needs a human to check against the original images.
- **Dates are not available.** The images have no EXIF and the dataset
  folder has no metadata file, so the planned date input (hares are white in
  winter) can't be built without downloading the full Snapshot Wisconsin
  metadata.

So the label check found no large block of wrong labels to fix. The errors
are mostly hard cases at this resolution. The levers left are more
information (date metadata, original-resolution images) or a backbone
pretrained on camera-trap images, not more tuning of this one.

### Round 3: a camera-trap backbone (SpeciesNet)

Google's SpeciesNet crop classifier (v4.0.3a, EfficientNetV2-M trained on
millions of camera-trap images, 2,498 labels) replaces or joins the
ConvNeXt crop model. Each of our species is mapped to SpeciesNet's labels
for its genus (squirrel and porcupine: the family), and its probabilities
are summed. `speciesnet_zeroshot.py` scores it untrained.
`finetune_speciesnet.py` fine-tunes all of it through that mapping, with
no new head: 320 px, batch 16, 8 epochs, about 22 min per epoch.

Test crop accuracy on detected animals (flip TTA):

| Crop model | All | Snowshoe hare | Gray fox | Porcupine | Bobcat |
| --- | --- | --- | --- | --- | --- |
| SpeciesNet, zero-shot | 0.795 | 0.29 | 0.25 | 0.10 | 0.61 |
| SpeciesNet, fine-tuned | 0.910 | 0.69 | 0.41 | 0.92 | 0.84 |
| ConvNeXt-Tiny (ImageNet), fine-tuned | 0.911 | 0.72 | 0.41 | 0.88 | 0.79 |

Blend, per trigger, with both 288 px whole-frame models and flip TTA:

| Crop runs | Val macro-F1 | Test macro-F1 |
| --- | --- | --- |
| ConvNeXt x2 (round 1) | 0.857 | 0.830 |
| SpeciesNet fine-tuned | 0.858 | 0.834 |
| SpeciesNet zero-shot + ConvNeXt x2 | 0.859 | 0.840 |
| SpeciesNet fine-tuned + ConvNeXt x2 | 0.862 | 0.836 |
| SpeciesNet fine-tuned + zero-shot + ConvNeXt x2 | 0.863 | 0.834 |

**Camera-trap pretraining doesn't break the 0.83 to 0.84 ceiling.**
Fine-tuned, SpeciesNet ends up where ImageNet ConvNeXt does, and gray fox
is stuck at 0.41 for both. Its zero-shot errors differ from ConvNeXt's,
so adding it to the ensemble helps a little (about +0.005 to 0.01, within
noise). Every route tried in rounds 1 to 3 now lands at the same place,
which points at the data (329 px images, per-trigger labels, empty frames in
animal triggers) rather than the model. Beyond this, the gains would have to
come from the original full-resolution images or from metadata such as
dates and locations.

### Notes on round 0

- Pretraining is the big step: the whole-frame ConvNeXt alone takes
  macro-F1 from 0.585 to 0.777.
- Averaging over the 3 frames of a trigger adds about 0.02 to 0.08.
- The detector on its own hurts: at 329 px it misses many small animals
  (it finds something in only 53% of squirrel triggers), and those
  triggers become "blank". It helps only in the hybrid, where confident
  detections use the crop classifier and everything else falls back to the
  whole-frame model.
- Rare species gain the most: uncommon recall goes from 0.42 to 0.79, and
  bobcat F1 from 0.19 to 0.73. Gray fox is still the hardest class (F1 0.51).
- Blending crop and whole-frame probabilities on detected triggers beats
  using the crop model alone (0.832 against 0.818).

## Deer vs. other (DNR requirement)

The DNR will only use classifications made with at least 95% confidence, and
false positives (something called a deer that isn't) are the costly error. So
this branch turns the pipeline into a deer / other classifier with three
outcomes per photo:

- **deer**: calibrated P(deer) at or above a cutoff that keeps deer precision
  >= 99% on validation (never below the DNR's 95%), **and** MegaDetector found
  an animal in the trigger;
- **other**: calibrated P(deer) <= 5% (95% confident it is not a deer);
- **review**: everything else, for a person to decide.

Probabilities are averaged over the trigger and calibrated on validation, so
"95% confident" means right about 95% of the time; uncalibrated, no photo ever
reaches 0.95 P(deer). The calibration method, detector threshold, blend weight
and cutoff are all chosen on validation, scored on out-of-fold calibrated values
(5 folds of validation captures) so the calibrator is never scored on the photos
it was fitted on.

Grouped test split (7,704 photos, 753 deer), isotonic calibration:

| Models | Val deer auto-labelled (out-of-fold) | Test deer calls (triggers) | Test false positives (triggers) | Test precision | 95% lower bound, per trigger | Test deer auto-labelled | Deer called "other" | Photos to review |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Species models (rounds 1 and 3)** | **76.8%** | **531 (177)** | **0** | **100%** | **97.9%** | **70.5%** | **51** | **459** |
| Deer-only models (`--task deer`) | 63.2% | 378 (126) | 0 | 100% | 97.0% | 50.2% | 66 | 1,236 |
| Deer-only + species models | 75.2% | 522 (174) | 3 (1) | 99.4% | 96.8% | 68.9% | 39 | 954 |

**The recommended setup is the species models with isotonic calibration**: best
on validation, and on test it auto-labels 70.5% of deer photos with no false
positives and sends 459 photos (6%) to review. It was picked on validation
before looking at test. (The first attempt, logistic calibration with the 95%
rule only and no detection rule, made 9 false positives in 3 triggers.)

**Calibration method** (deer-only + species models; `--calibration`):

| Calibration | Val deer auto-labelled (out-of-fold) | Test deer calls (triggers) | Test false positives (triggers) | Test precision | 95% lower bound, per trigger | Test deer auto-labelled | Photos to review |
| --- | --- | --- | --- | --- | --- | --- | --- |
| logistic (`platt`) | 68.4% | 447 (149) | 0 | 100% | 97.5% | 59.4% | 771 |
| logistic + night/detector (`context`) | 68.0% | 450 (150) | 0 | 100% | 97.5% | 59.8% | 705 |
| beta | 72.0% | 492 (164) | 3 (1) | 99.4% | 96.6% | 64.9% | 672 |
| isotonic | 75.2% | 522 (174) | 3 (1) | 99.4% | 96.8% | 68.9% | 954 |

With logistic calibration, the species models auto-labelled 58.6% of test deer
and the deer-only + species models 59.4%.

- **The detection rule removes the false positives.** Without it, all 9 false
  positives were 3 empty night triggers (2 blank, 1 labelled raccoon) where the
  detector found nothing and the whole-frame model alone guessed deer.
- **Logistic calibration is too cautious at the top.** On test, photos it put
  at 0.80-0.95 were 95% deer, yet they went to review. Isotonic calibration
  (any increasing step function) fixes the top of the scale; it adds 10-12
  points of deer recall.
- **The deer-only models stop helping once calibration is fixed.** With
  isotonic calibration they do worse than the species models on validation
  and test, and combining them adds one false positive on test: an elk at the
  far left edge of a daytime frame, only its head visible.
- **Where deer are lost** (recommended setup): of the 51 deer confidently called
  "other", 82% are night photos and 82% have no detection; the detector misses
  the deer, and the photo looks empty. 37% of the photos sent to review are deer.
- **Precision is counted per trigger for the bound.** The photos of a trigger
  share one decision, so errors come in groups of about 3 and the photos are
  not independent. 149 correct deer triggers and none wrong bound the true
  precision at 97.5% with 95% confidence (a photo-level count would claim
  99.1%, which overstates it); for the recommended setup, 177 and none wrong
  bound it at 97.9%. Showing >= 99% with 95% confidence needs about
  300 correct deer triggers with none wrong.
- The deer-only whole-frame model trained unstably (validation recall at 99%
  precision peaked at epoch 5, then fell); its checkpoint is the epoch-5 one.
  The crop model trained smoothly. One seed each.

```bash
# recommended: species models, isotonic calibration
.venv-pre/Scripts/python pretrained/deer_vs_other.py --name species_models --calibration isotonic     --full full_s42_288_e15 full_s43_288_e15     --crop crop_s42_224_e15 crop_s43_224_e15 sn_s42_320_e8 speciesnet_zs
# deer-only models, for comparison
.venv-pre/Scripts/python pretrained/train_classifier.py --task deer --mode crop --epochs 10
.venv-pre/Scripts/python pretrained/train_classifier.py --task deer --mode full --epochs 10
.venv-pre/Scripts/python pretrained/deer_vs_other.py --name deer_plus_species --calibration isotonic     --full deer_full_s42_224_e10 full_s42_288_e15 full_s43_288_e15     --crop deer_crop_s42_224_e10 crop_s42_224_e15 crop_s43_224_e15 sn_s42_320_e8 speciesnet_zs
# other calibrations: --calibration platt | beta | context, --name deer_plus_species_<method>
```

Outputs in `results/deer/`: `summary_*.csv` (val, test, test by day/night),
`reliability_*.csv` (calibration check) and `predictions_test_*.csv` (one row
per photo: P(deer), decision, correct).

## Pipeline

```text
detect.py           MegaDetector v5a on every image  -> outputs/detections.json
make_crops.py       top animal box per image         -> outputs/boxes.csv, figures/pretrained/crop_samples.png
train_classifier.py ConvNeXt-Tiny, --mode crop|full  -> outputs/probs_{tag}.npz, results/pretrained/history_{tag}.csv
evaluate.py         detector + classifiers, per frame and per trigger
                                                     -> results/pretrained/summary_{name}.csv, per_class_{name}.csv,
                                                        predictions_test_{name}.csv
label_check.py      contact sheets of the top confusions -> figures/pretrained/label_check_*.png
speciesnet_zeroshot.py  SpeciesNet, untrained, as a crop run  -> outputs/probs_speciesnet_zs.npz
finetune_speciesnet.py  SpeciesNet fine-tuned on our crops    -> outputs/probs_sn_s{seed}_{size}_e{epochs}.npz
```

A run's tag is `{mode}_s{seed}_{size}_e{epochs}`, e.g. `full_s42_288_e15`.

- **Crop mode** trains a species classifier on detector crops. Frames whose
  trigger is labelled with an animal but where the detector finds nothing
  (the animal has left the frame) are left out of training, because their
  trigger-level label is wrong for that frame.
- **Full mode** trains a 15-class classifier on whole frames, as a
  no-detector baseline.
- **Trigger level**: probabilities are averaged over the frames of a trigger
  and the trigger's prediction is given to each of its frames, so scores are
  still per image and comparable with B0.
- **Blend**: like the hybrid, but detected triggers use
  w × crop + (1 − w) × whole-frame probabilities.
- The detector threshold, the logit-adjustment strength and the blend weight
  are chosen on the validation split; the test split is scored once per
  method. Several runs passed to `evaluate.py` are averaged; `--tta` also
  averages each run with its prediction on the flipped image.

## Setup

Use a separate environment so the project's `.venv-gpu` is untouched:

```bash
python -m venv .venv-pre
.venv-pre/Scripts/python -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
.venv-pre/Scripts/python -m pip install megadetector timm pandas scikit-learn matplotlib
```

`requirements.lock.txt` lists the exact versions used. The first run
downloads the MegaDetector v5a weights (~280 MB, GitHub) and ConvNeXt-Tiny
(~110 MB, Hugging Face). `data/processed/index.csv` must exist (run the
project's `prepare_data.py` and `tag_day_night.py` first).

```bash
.venv-pre/Scripts/python pretrained/detect.py
.venv-pre/Scripts/python pretrained/make_crops.py
.venv-pre/Scripts/python pretrained/train_classifier.py --mode crop --epochs 15 --seed 42
.venv-pre/Scripts/python pretrained/train_classifier.py --mode full --size 288 --batch-size 32 --epochs 15 --seed 42
.venv-pre/Scripts/python pretrained/evaluate.py --name round1 --tta --full full_s42_288_e15 --crop crop_s42_224_e15
```

SpeciesNet (round 3) also needs `kagglehub` and `onnx2torch`; the model file
is a pickled PyTorch graph converted from ONNX, so loading it runs code from
the file (Google's official Kaggle release, ~224 MB). If Kaggle's HTTPS
certificate fails, `pip install truststore` and call
`truststore.inject_into_ssl()` before `kagglehub.model_download`. Installing
`onnx2torch` upgrades protobuf past what MegaDetector's YOLOv5 dependency
declares. MegaDetector still imports, but run detection before installing it
if in doubt.

```bash
.venv-pre/Scripts/python -c "import kagglehub; kagglehub.model_download('google/speciesnet/pyTorch/v4.0.3a')"
.venv-pre/Scripts/python pretrained/speciesnet_zeroshot.py
.venv-pre/Scripts/python pretrained/finetune_speciesnet.py --epochs 8 --batch-size 16
.venv-pre/Scripts/python pretrained/evaluate.py --name sn_ft_plus --tta --full full_s42_288_e15 full_s43_288_e15 --crop sn_s42_320_e8 crop_s42_224_e15 crop_s43_224_e15
```

The round 0 runs (`*_s42_224_e10`) were trained before flipped predictions
were saved, so they can't be used with `--tta`.

Measured on an RTX 4050 Laptop GPU: detection ~2.5 h (5.7 images/s at
MegaDetector's default 1280 px). Per epoch: crop classifier ~110 s;
whole frame ~180 s at 224 px and ~295 s at 288 px (batch 32).

## Caveats

- The published images are 329 x 329 px, so small or distant animals are only
  a few dozen pixels wide even before cropping.
- At most 2 to 3 runs per classifier; differences under about 0.01 macro-F1
  are within seed noise.
- Several evaluation variants were scored on test. Compare them by their
  validation scores; picking the best one by test score would overstate it.
- Labels are per trigger, so some frames are labelled with an animal that is
  not visible in them. Trigger-level prediction handles this; frame-level
  scores are penalised by it (for B0 too).
