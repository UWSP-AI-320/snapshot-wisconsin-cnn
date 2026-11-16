# Pretrained pipeline (outside the course rules)

**This is not part of the AI 320 project.** The project requires CNNs trained
from scratch; this folder uses pretrained weights (MegaDetector and an
ImageNet ConvNeXt) to show how far the same data can go with current
practice. Keep its numbers out of the project's results and figures except
as a clearly labelled comparison.

It reuses the project's image index, the grouped split (`splits/grouped.csv`)
and `src/metrics.py`, so every number is on the same 7,704 test images as B0.

## Results

Grouped-split test set (7,704 images, the same images as B0), one seed per
classifier. Threshold and tau were chosen on validation.

| Method | Macro-F1 | Accuracy | Common recall | Uncommon recall |
| --- | --- | --- | --- | --- |
| B0, from scratch (3 seeds) | 0.585 | 0.642 | 0.696 | 0.422 |
| Whole frame, per frame | 0.777 | 0.813 | 0.846 | 0.698 |
| Whole frame, per trigger | 0.800 | 0.834 | 0.868 | 0.722 |
| Detector + crop, per frame | 0.695 | 0.685 | 0.695 | 0.580 |
| Detector + crop, per trigger | 0.776 | 0.775 | 0.786 | 0.710 |
| **Hybrid, per trigger** (thr 0.5, tau 0.75) | **0.818** | **0.849** | **0.875** | **0.789** |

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

See `results/pretrained/summary.csv` and `per_class.csv`.

## Pipeline

```text
detect.py           MegaDetector v5a on every image  -> outputs/detections.json
make_crops.py       top animal box per image         -> outputs/boxes.csv, figures/pretrained/crop_samples.png
train_classifier.py ConvNeXt-Tiny, --mode crop|full  -> outputs/probs_{mode}.npz, results/pretrained/history_{mode}.csv
evaluate.py         detector + classifiers, per frame and per trigger
                                                     -> results/pretrained/summary.csv, per_class.csv, predictions_test.csv
```

- **Crop mode** trains a species classifier on detector crops. Frames whose
  trigger is labelled with an animal but where the detector finds nothing
  (the animal has left the frame) are left out of training, because their
  trigger-level label is wrong for that frame.
- **Full mode** trains a 15-class classifier on whole frames, as a
  no-detector baseline.
- **Trigger level**: probabilities are averaged over the frames of a trigger
  and the trigger's prediction is given to each of its frames, so scores are
  still per image and comparable with B0.
- The detector threshold and the logit-adjustment strength are chosen on the
  validation split; the test split is scored once.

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
.venv-pre/Scripts/python pretrained/train_classifier.py --mode crop
.venv-pre/Scripts/python pretrained/train_classifier.py --mode full
.venv-pre/Scripts/python pretrained/evaluate.py
```

Measured on an RTX 4050 Laptop GPU: detection ~2.5 h (5.7 images/s at
MegaDetector's default 1280 px); crop classifier ~20 min; whole-frame
classifier ~30 min (10 epochs each).

## Caveats

- The published images are 329 x 329 px, so small or distant animals are only
  a few dozen pixels wide even before cropping.
- One training seed per classifier.
- Labels are per trigger, so some frames are labelled with an animal that is
  not visible in them. Trigger-level prediction handles this; frame-level
  scores are penalised by it (for B0 too).
