# Results

Every number the project reports, with the file it comes from. Unless a table
says otherwise, scores are on the grouped test split: 7,704 images, with each
capture event kept inside one split. Macro-F1 is the main metric.

Seed-to-seed spread is about ±0.01 macro-F1. Differences smaller than that are
not meaningful.

## 1. From scratch (graded project)

### Set-up

| Item     | Value                                                                                                                                   |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Images   | 51,377 at 128 × 128 px. Common classes are capped at 5,000 images each by sampling whole capture events                                 |
| Splits   | 70 / 15 / 15. Grouped by capture event (primary) and random image-level (RQ1 only)                                                      |
| B0       | 4 × [conv-BN-ReLU × 2 + max-pool], channels 32/64/128/256, global average pooling, dropout 0.3, 1.18 M parameters                       |
| Training | AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, batch 128, up to 30 epochs, early stopping on validation macro-F1 with patience 10 |
| Seeds    | B0: 42, 43, 44 on each split. Ablations: 42, 43 on the grouped split. 22 runs in total                                                  |
| Hardware | RTX 4050 laptop GPU (6 GB). One B0 run takes about 17 to 18 minutes                                                                     |

### RQ1: how much does a random split overstate accuracy?

Source: `results/summary.csv`, `results/rq2.csv`, `figures/fig1_random_vs_grouped.png`.

| B0 (3 seeds)  | Val macro-F1 | Test macro-F1 | Test accuracy | Common recall | Uncommon recall |
| ------------- | ------------ | ------------- | ------------- | ------------- | --------------- |
| Grouped split | 0.582        | 0.585 ± 0.010 | 0.642 ± 0.010 | 0.696         | 0.422           |
| Random split  | 0.652        | 0.639 ± 0.010 | 0.702 ± 0.006 | 0.766         | 0.464           |
| Overstatement | +0.070       | **+0.054**    | +0.060        | +0.070        | +0.042          |

A random split puts frames of the same trigger in both training and test. 14 of
the 15 classes score higher under it. There are no camera-site IDs in the
published data, so this is a lower bound on leakage.

### RQ2: where does the model fail?

Source: `results/rq2.csv`, `results/rq2_daynight_by_class.csv`, `figures/fig4_rq2_classes.png`, `figures/fig5_rq2_daynight.png`, `figures/fig2_confusion_b0.png`.

- **Common against uncommon.** Recall is 0.696 against 0.422. The weakest
  classes are all uncommon: bobcat (F1 0.19), gray fox (0.28) and porcupine (0.52).
- **Day against night.** Accuracy is 0.694 by day and 0.612 at night. Macro-F1
  points the other way, but only because nocturnal species have very few day
  frames. Per species, squirrels, turkey and blank all get worse at night.
- **Main confusions.** Snowshoe hare is called cottontail, coyote and deer are
  confused with each other, and small night animals are absorbed by cottontail.
- The day/night tag (infrared frames have identical colour channels) agreed
  with a by-eye check on 97 of 100 frames.

### RQ3: which design choices matter?

Source: `results/summary.csv`, `figures/fig3_ablations.png`, `figures/table4_ablations.csv`.

| Experiment             | Params | Test F1 (± sd) | Δ vs B0 | Common recall | Uncommon recall |
| ---------------------- | ------ | -------------- | ------- | ------------- | --------------- |
| B0 baseline (3 seeds)  | 1.18 M | 0.585 ± 0.010  | n/a     | 0.696         | 0.422           |
| A1 depth: 3 blocks     | 0.29 M | 0.403 ± 0.007  | −0.182  | 0.593         | 0.184           |
| A1 depth: 6 blocks     | 3.54 M | 0.645 ± 0.018  | +0.060  | 0.718         | 0.538           |
| A2 6 blocks + residual | 3.58 M | 0.651 ± 0.000  | +0.066  | 0.715         | 0.549           |
| A3 resolution 64 px    | 1.18 M | 0.632 ± 0.008  | +0.047  | 0.701         | 0.538           |
| A3 resolution 96 px    | 1.18 M | 0.645 ± 0.010  | +0.060  | 0.709         | 0.556           |
| A4 no augmentation     | 1.18 M | 0.647 ± 0.009  | +0.062  | 0.709         | 0.555           |
| A4 + random grayscale  | 1.18 M | 0.589 ± 0.002  | +0.004  | 0.698         | 0.431           |
| A5 class-weighted loss | 1.18 M | 0.585 ± 0.013  | 0.000   | 0.616         | 0.591           |

Under the 30-epoch budget, capacity and receptive field matter most. Residual
connections add only 0.006 over the plain 6-block network, which is within
noise. Lower resolution and no augmentation both help because B0 is still
under-fitting; the best epoch is 24 to 30 in almost every run. Class weighting
moves recall from common to uncommon species without changing macro-F1.

### Error gallery

Source: `scripts/make_error_gallery.py`, `results/error_gallery.csv`, `figures/error_gallery/gallery.png`.
The script selects the 7 most frequent B0 confusions (grouped split, seed 42) and the 3 most
confident mistakes of each, from 3 different capture events.
confusion. The one-line reasons are in the `reason` column of `results/error_gallery.csv`.

What the gallery shows: 6 of the 18 animal mistakes have no visible animal. The label comes from
another frame of the same capture event (capture-level labels). The 3 blank mistakes are empty
forest photos that B0 calls squirrels (background bias). The other mistakes come from animals at
the edge of the frame, far away, overexposed by the infrared flash, or blurred by motion.

## 2. Pretrained pipeline (outside the course rules)

Branch `pretrained-pipeline`. Same image index, grouped split, test images and
metrics code as B0, so the numbers compare directly. Full detail is in
`pretrained/README.md`.

### How the pipeline was built up

Source: `results/pretrained/summary_round0.csv`, `summary_sn_all.csv`.

| Step                                       | Val F1    | Test F1   | Accuracy | Common recall | Uncommon recall |
| ------------------------------------------ | --------- | --------- | -------- | ------------- | --------------- |
| B0 from scratch (reference)                | 0.582     | 0.585     | 0.642    | 0.696         | 0.422           |
| Whole-frame ConvNeXt, per frame            | 0.792     | 0.777     | 0.813    | 0.846         | 0.698           |
| ... averaged over the trigger              | 0.808     | 0.800     | 0.834    | 0.868         | 0.722           |
| Detector + crop model only                 | 0.775     | 0.776     | 0.775    | 0.786         | 0.710           |
| Hybrid: crop if detected, else whole frame | 0.828     | 0.818     | 0.849    | 0.875         | 0.789           |
| Blend crop and whole frame (round 0)       | 0.846     | 0.832     | 0.862    | 0.901         | 0.759           |
| **Final ensemble `sn_all` (round 3)**      | **0.863** | **0.834** | 0.865    | 0.903         | 0.773           |

`sn_all` averages two whole-frame ConvNeXt models (seeds 42 and 43, 288 px),
two ConvNeXt crop models (224 px), fine-tuned SpeciesNet (320 px) and
zero-shot SpeciesNet, all with flip test-time augmentation. Validation chose
detector threshold 0.05, logit adjustment τ 0.5 and blend weight 0.5.

**Why 0.834 and not 0.840.** One variant (`sn_zs_plus`) scored 0.840 on test,
but lower on validation (0.859). Reporting it would mean picking by test score.

**Rounds 1 to 3 hit a ceiling.** Higher input resolution, longer training,
more seeds, test-time augmentation and a camera-trap backbone (SpeciesNet) all
landed at 0.83 to 0.84. Error analysis showed hard cases rather than wrong
labels: night infrared frames with animals 10 to 30 px wide.

### Per class: from scratch against pretrained

Source: `results/per_class.csv` (B0, mean of 3 seeds), `results/pretrained/per_class_sn_all.csv`.

| Class                 | B0 F1     | `sn_all` F1 | Gain      |
| --------------------- | --------- | ----------- | --------- |
| Deer                  | 0.516     | 0.869       | +0.35     |
| Squirrels & chipmunks | 0.630     | 0.857       | +0.23     |
| Raccoon               | 0.706     | 0.912       | +0.21     |
| Turkey                | 0.781     | 0.956       | +0.18     |
| Cottontail            | 0.629     | 0.834       | +0.21     |
| Coyote                | 0.525     | 0.867       | +0.34     |
| Elk                   | 0.862     | 0.976       | +0.11     |
| Blank                 | 0.717     | 0.825       | +0.11     |
| Bear                  | 0.722     | 0.928       | +0.21     |
| Snowshoe hare         | 0.600     | 0.733       | +0.13     |
| Red fox               | 0.547     | 0.766       | +0.22     |
| Opossum               | 0.548     | 0.915       | +0.37     |
| Porcupine             | 0.524     | 0.810       | +0.29     |
| Gray fox              | 0.278     | 0.469       | +0.19     |
| Bobcat                | 0.187     | 0.788       | +0.60     |
| **Macro-F1**          | **0.585** | **0.834**   | **+0.25** |

Pretraining alone is worth about +0.19 (0.585 to 0.777 for one whole-frame
model). The fairest like-for-like comparison is B0 against that single model
per frame, because the trigger-level methods also use the other frames of a
trigger and a higher input resolution.

## 3. External test: ENA24

Full method and caveats are in [external_validation.md](external_validation.md).
Macro-F1 is over the 11 classes ENA24 shares with Snapshot Wisconsin. The model
was not retrained or retuned.

| Method                         | Snapshot Wisconsin test | ENA24 at 329 px | ENA24 full resolution |
| ------------------------------ | ----------------------- | --------------- | --------------------- |
| Blend (final model): macro-F1  | 0.833                   | **0.849**       | **0.879**             |
| Blend (final model): accuracy  | 0.871                   | 0.863           | 0.890                 |
| Whole frame only: macro-F1     | 0.769                   | 0.604           | 0.604                 |
| Detector + crop only: macro-F1 | 0.809                   | 0.912           | 0.959                 |
| MegaDetector hit rate          | n/a                     | 95.2%           | 99.96%                |

On Snapshot Wisconsin test images of the 11 shared classes only, the blend
scores 0.851.

## 4. Deer against other (DNR requirement)

Branch `deer-vs-other`. Source: `results/deer/summary_*.csv`. The Wisconsin DNR
only uses classifications made with at least 95% confidence, and a false
"deer" is the costly error. Each photo gets one of three outcomes: deer,
other, or send to a person. Probabilities are calibrated on validation with
isotonic regression, scored out-of-fold.

Grouped test split, 7,704 photos, 753 deer:

| Models                           | Deer calls (triggers) | False positives | Precision (95% lower bound, per trigger) | Deer auto-labelled | Photos to review |
| -------------------------------- | --------------------- | --------------- | ---------------------------------------- | ------------------ | ---------------- |
| Species models                   | 531 (177)             | 0               | 100% (97.9%)                             | 70.5%              | 459              |
| **Deer-only models (locked)**    | 378 (126)             | 0               | 100% (97.0%)                             | 50.2%              | 1,236            |
| Deer-only + species models       | 522 (174)             | 3 (1 trigger)   | 99.4% (96.8%)                            | 68.9%              | 954              |

**Locked deer pipeline.** The deer-only setup is the official, locked deer
pipeline: MegaDetector v5a, two binary ConvNeXt-Tiny models
(`deer_full_s42_224_e10` on the whole frame, `deer_crop_s42_224_e10` on the
detector's box, blended 50/50 when the detector finds an animal at 0.5 or above),
isotonic calibration from `pretrained/outputs/ena24/deer/locked/deer_models.pkl`,
and the decision rule: deer if calibrated P(deer) >= 0.9524 and an animal was
detected, other if <= 0.05, otherwise review. It made no false deer calls on
the test split, and none on the 368-photo verified subset of the new dataset
(65 of 100 deer auto-labelled, 33 more sent to review). The species-model
setups catch more deer but need four more models, including SpeciesNet. The
Deer Finder desktop app runs this locked setup, and its calls match the stored
pipeline on all 368 subset photos.

On ENA24, with the locked calibrators and the 3,468 photos of species the
model never saw (dogs, cats, crows and others) added, deer precision was 97.5%
at 329 px and 96.9% at full resolution. Most false positives were dogs. A
"not one of our species" veto using SpeciesNet's zero-shot labels, tuned on
Snapshot Wisconsin validation only, raised it to 98.9% and 99.6% with no false
positives on Snapshot Wisconsin. That veto is not yet committed.

## 5. Noise-aware label retraining (in progress)

> **Status: results not yet recorded.** Update this section when the run is finished.

**Why.** The Snapshot Wisconsin team's Zooniverse per-class precision
estimates say how often volunteer labels are right. Among our 15 classes, only
gray fox is clearly noisy (precision 0.82, so about 18% of gray fox labels may
be wrong). Every other measured class is at 0.98 or above. Rows showing
exactly 0.99505 look like a placeholder and were treated as unknown.

**What was tried.** A pilot on the ConvNeXt crop model (seed 42, same recipe
and splits) with four variants: per-class loss weighting by precision, and
extra per-class label smoothing, each at strength 1× and 2×. If a variant beats
the baseline on validation, the other ensemble members are retrained the same
way and scored against 0.834 on Snapshot Wisconsin test and on ENA24.

| Variant                | Val macro-F1 (crop model) | SW test macro-F1 (ensemble) | ENA24 macro-F1 | Gray fox F1 |
| ---------------------- | ------------------------- | --------------------------- | -------------- | ----------- |
| Baseline `sn_all`      | 0.863 (ensemble)          | 0.834                       | 0.849          | 0.469       |
| Precision weighting 1× | TBD                       | TBD                         | TBD            | TBD         |
| Precision weighting 2× | TBD                       | TBD                         | TBD            | TBD         |
| Label smoothing 1×     | TBD                       | TBD                         | TBD            | TBD         |
| Label smoothing 2×     | TBD                       | TBD                         | TBD            | TBD         |

**Caveats.** Seed-to-seed spread is about 0.009 on validation, so a small gain
may not be real. The test labels carry the same gray fox noise, which caps how
far gray fox test F1 can rise. Outputs are in `pretrained/outputs/noise/`
(git-ignored).

## 6. Label audit (not yet filled in)

A blind sample of 300 test photos plus 30 shared photos is ready in
`results/audit/` with sheets and `HOW_TO_LABEL.md`. No labels have been
entered yet, so how much of the remaining error is label noise is still unknown.
