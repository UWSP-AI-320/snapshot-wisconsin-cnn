# External validation

A test on Snapshot Wisconsin's own test split can still flatter a model. The
cameras, backgrounds and labelling habits are the same as in training. So the
locked pretrained ensemble (`sn_all`) is also scored on datasets it has never
seen. That tells us whether its F1 scores hold up somewhere else.

## 1. Protocol (applies to every external dataset)

1. **Lock the model first.** Use `sn_all` exactly as chosen on Snapshot
   Wisconsin validation: detector threshold 0.05, logit adjustment τ 0.5,
   blend weight 0.5, and the Snapshot Wisconsin training prior. No retraining,
   no retuning, no threshold picked on the new data.
2. **Map labels onto the 15 project classes.** Write a `label_map.json` that
   maps each source label to a project class. Drop anything that does not map
   and record why in a `*_dropped.csv`.
3. **Score in the full 15-class space.** Predicting a class the dataset does
   not contain counts as an error.
4. **Average macro-F1 over the shared classes only**, and report the
   Snapshot Wisconsin score on the same classes next to it.
5. **Match resolution.** Snapshot Wisconsin images are 329 px. Score once with
   the new images resized to 329 px on the long side (Lanczos, aspect kept,
   JPEG quality 95). If the originals are larger, score again at full
   resolution.
6. **Report all three methods**: the blend (the final model), whole frame
   only, and detector + crop only. Also report the MegaDetector hit rate.
7. **Test only.** The dataset is never used for training or tuning.

## 2. ENA24-detection

### Data

ENA24-detection is a public camera-trap dataset from eastern North America
(CDLA-Permissive 1.0, COCO Camera Traps labels with a box on every image,
photos 1920 to 2592 px wide). See `datasets/ena24/README.md` for the download
hashes and the build script.

| Class | Images | Class | Images |
| --- | --- | --- | --- |
| Squirrels & chipmunks | 949 | Coyote | 332 |
| Bear | 893 | Bobcat | 325 |
| Opossum | 720 | Raccoon | 291 |
| Gray fox | 422 | Turkey | 289 |
| Red fox | 413 | Cottontail | 255 |
| Deer | 333 | **Total** | **5,222** |

Not covered: elk, snowshoe hare, porcupine, blank. Dropped: 3,468 images of
other species (crow, dog, chicken, cat, horse, skunk, vehicle, woodchuck,
bird), 887 human images missing from the public zip, and 99 with mixed labels.
ENA24 has no triggers, so each image is scored on its own.

### Results (11 shared classes)

| Method | Snapshot Wisconsin test | ENA24 at 329 px | ENA24 full resolution |
| --- | --- | --- | --- |
| Blend (final model): macro-F1 | 0.833 | **0.849** | **0.879** |
| Blend (final model): accuracy | 0.871 | 0.863 | 0.890 |
| Whole frame only: macro-F1 | 0.769 | 0.604 | 0.604 |
| Detector + crop only: macro-F1 | 0.809 | 0.912 | 0.959 |
| MegaDetector hit rate | n/a | 95.2% | 99.96% |

Each run took about 29 minutes on the RTX 4050.

### What it shows

- **The model generalised.** 0.849 on ENA24 against 0.833 at home (0.851 on
  the shared-class test images only).
- **The two halves move in opposite directions.** Detector + crop rises to
  0.912 because MegaDetector finds 95% of ENA24 animals, against about 56% of
  small animals at home. Whole frame falls to 0.604 because it learned
  Wisconsin camera backgrounds.
- **Resolution looks like the ceiling.** With the original photos, the blend
  reaches 0.879 and detector + crop 0.959. Bobcat rises from 0.71 to 0.85 and
  cottontail from 0.73 to 0.85.
- **Weak spots.** Cottontail is often called squirrel or snowshoe hare. Coyote
  is over-predicted and absorbs foxes and bobcats. Gray fox, the worst class at
  home (0.47), scores 0.87 on ENA24, which suggests its problem at home is
  small night images rather than the species.

### Caveats

- Only the 11 shared classes are tested.
- ENA24's animals are larger and sharper in frame, which helps. It has no
  triggers to average over, which hurts. It is not a strict head-to-head.
- There are no full-size Snapshot Wisconsin images, so the full-resolution
  result can't be repeated at home.

### Where the files are

- Committed: `datasets/ena24/` (label map, index, dropped list, build script).
- Laptop only (git-ignored): run scripts and results in `pretrained/outputs/ena24/`,
  with `results/` for 329 px and `results_fullres/` for full resolution.

## 3. Unpublished dataset (pending)

> **Status: waiting for the data.** This dataset has never been posted online,
> so the model cannot have seen it in any form, including through SpeciesNet's
> or MegaDetector's training data. That makes it the cleanest test the project
> has. Fill in this section when the data arrives.

### Question

Are the F1 scores consistent with the new dataset? Concretely: does the locked
`sn_all` ensemble score within the expected range of its Snapshot Wisconsin
and ENA24 results on the classes the new dataset shares?

### What "consistent" means (fix before looking at results)

Decide these before scoring, so the bar isn't moved after the fact:

- **Main check.** The blend's macro-F1 on the shared classes is within
  **TBD** (suggested: 0.05) of its Snapshot Wisconsin score on the same classes.
- **Per-class check.** List any class whose F1 drops by more than **TBD**
  (suggested: 0.10) against Snapshot Wisconsin.
- **Uncertainty.** Report a 95% bootstrap interval for macro-F1, resampling
  images (or triggers, if the data has them). With few images per class, the
  interval will be wide, and that should be stated.

### Dataset details

| Item | Value |
| --- | --- |
| Source / owner | TBD |
| Region and camera model | TBD |
| Number of images | TBD |
| Image resolution | TBD |
| Labels per image or per trigger | TBD |
| Trigger / sequence IDs available | TBD |
| Dates or site IDs available | TBD |
| Licence and sharing limits | TBD (unpublished: keep the images out of GitHub) |

### Label mapping

| Source label | Project class | Images |
| --- | --- | --- |
| TBD | TBD | TBD |

Shared classes: TBD of 15. Dropped: TBD images (reasons in `*_dropped.csv`).

### Results

| Method | Snapshot Wisconsin test (same classes) | ENA24 (same classes) | New dataset at 329 px | New dataset full resolution |
| --- | --- | --- | --- | --- |
| Blend (final model): macro-F1 | TBD | TBD | TBD | TBD |
| Blend: 95% bootstrap interval | TBD | TBD | TBD | TBD |
| Blend: accuracy | TBD | TBD | TBD | TBD |
| Whole frame only: macro-F1 | TBD | TBD | TBD | TBD |
| Detector + crop only: macro-F1 | TBD | TBD | TBD | TBD |
| MegaDetector hit rate | n/a | TBD | TBD | TBD |

Per-class F1 (blend):

| Class | Snapshot Wisconsin | ENA24 | New dataset | Δ vs SW |
| --- | --- | --- | --- | --- |
| TBD | TBD | TBD | TBD | TBD |

If the data includes deer and other species, also report deer precision and
deer auto-labelled rate with the locked deer-against-other calibrators.

### Verdict

TBD: consistent / not consistent, against the bar set above, and why.

### Steps to run it

1. Put the images somewhere git-ignored, for example `data/external/<name>/`.
2. Write `datasets/<name>/label_map.json` and build an index in the same
   format as `ena24_index.csv` (copy `build_ena24_index.py` as a starting point).
3. Resize a copy to 329 px on the long side.
4. Run MegaDetector and every `sn_all` classifier on both copies with the
   locked settings, as for ENA24.
5. Score the shared classes and fill in the tables above.
