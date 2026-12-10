# ENA24-detection, mapped to the project's 15 classes

Downloaded 2026-11-29 from LILA's GCS bucket. CDLA-Permissive 1.0.

- Images: https://storage.googleapis.com/public-datasets-lila/ena24/ena24.zip
  3,886,355,029 bytes, sha256 3859ec9d31aaf13e344f192b48cb220357decad6f81ef5ddbe8aa67515297df2.
  The zip passed `unzip -t` and holds 8,789 JPEGs in one flat folder. All 5,222 kept images open in Pillow.
- Metadata: https://storage.googleapis.com/public-datasets-lila/ena24/ena24.json
  (COCO Camera Traps, 9,676 images, 11,596 boxes, 23 categories)
  sha256 8b426c87c948ab91dda10e5b210fc469db8b0c095a15cc7c03bb4ddceffa3160

## Files
- `label_map.json`: maps ENA24 categories to the project classes. The three squirrel/chipmunk species are merged into one class.
- `ena24_index.csv`: one row per kept image (5,222). Columns: image_id (`ena24_<n>`), file, label, class_idx (in configs/classes.json order), source_label, width, height, the largest box normalised to x, y, w, h (MegaDetector format), n_boxes, group_id.
- `ena24_dropped.csv`: 4,454 images that were left out, with the reason. 3,468 contain only non-project categories (crow, dog, chicken, cat, horse, skunk, vehicle, woodchuck, bird). 887 are human images that aren't in the zip. 99 have mixed labels.
- `build_ena24_index.py`: rebuilds the two CSVs.
  `python datasets/ena24/build_ena24_index.py ena24.json configs/classes.json datasets/ena24 --images <unzipped folder>`

## Kept images per class
squirrels/chipmunks 949, bear 893, opossum 720, gray fox 422, red fox 413, deer 333, coyote 332, bobcat 325, raccoon 291, turkey 289, cottontail 255.
Not covered: ELK, SNOWSHOEHARE, PORCUPINE, blank.

## Caveats for a cross-dataset test
- The metadata has no site, sequence or date fields, so group_id is the image itself. Use this set as a test set only, not for training with grouped splits.
- Images are 2048x1536 (3,566), 1920x1080 (1,380) and 2592x1944 (254). Snapshot Wisconsin's are 329 px. To test the model under the same conditions, resize ENA24 to 329 px on the long side first. Then run it again at full resolution.
- Every image has a box, so detection can be skipped. Running MegaDetector anyway tests the whole pipeline.
