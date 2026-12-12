# Dataset cleaning

Files used by `scripts/make_splits.py` to build `data/split7_cleaned.csv`. The cleaning has two steps: removing artefacts that share images, and checking the labels.

| File | Description |
|---|---|
| `excluded_artefacts_md5.txt` | Artefacts excluded by `scripts/md5_duplicates.py` because they share images with other artefacts (one Wikidata ID per line) |
| `qwen_images_to_check_<classes>.csv` | Images where the Qwen prediction differs from the dataset label |
| `qwen_checked_<classes>.csv` | Same images after the manual check. **Used to build the split** |

`<classes>` are the original classes of the images: `Buildings`, `Painting`, and the five smaller classes together.

## 1. Duplicate images

`scripts/md5_duplicates.py` finds identical images (same MD5) that appear in different artefacts:

- same class: only the artefact with the most images is kept
- different classes: all the artefacts are excluded

This excludes 143 artefacts, before the split is made.

## 2. Label check

1. `scripts/qwen_label_check.py` classifies each image with `Qwen3-VL-8B-Instruct` into one of the 7 classes or `Other`. Images where the prediction differs from the label are saved in `qwen_images_to_check_*.csv`.
2. We manually checked all the 4,885 flagged images and corrected the `predicted` column where Qwen was wrong (1,458 images). The result is saved in `qwen_checked_*.csv`.
3. Images whose final class is `Other` (none of the 7 classes) are **removed from the dataset**.

Both groups of files have the same columns:

| Column | Description |
|---|---|
| `image` | Image path, relative to the dataset root |
| `artefact` | Wikidata ID of the artefact |
| `label` | Original label, mapped to the 7 classes |
| `predicted` | Class predicted by Qwen; in `qwen_checked_*.csv`, the final class after the manual check |

## How the corrections are applied

`make_splits.py` uses the `predicted` column of `qwen_checked_*.csv` (the class after the manual check). Labels are assigned to the whole artefact, not to the single image:

1. Images with `predicted` = `Other` are removed. Artefacts left without images are removed too.
2. An artefact is mapped to a new class **only if all its remaining images were mapped to that same class**.
3. If its images have different classes, the **whole artefact is dropped**. Images not flagged by Qwen count with their original label, so an artefact with only some of its images mapped to a new class is also dropped.

The corrections are applied after the split, so no artefact moves between train, val and test.

Result of the label check:

- **2,284 images removed** (2,113 marked as `Other`, 171 from dropped artefacts)
- **1,499 images remapped** to another class

Number of images per class before and after the label check:

| Class | Before | After | Change |
|---|---:|---:|---:|
| Painting | 75,424 | 73,662 | -1,762 |
| Buildings | 70,119 | 68,811 | -1,308 |
| Documents | 42 | 1,013 | +971 |
| Clothing | 832 | 807 | -25 |
| Instruments | 862 | 694 | -168 |
| Medals | 599 | 598 | -1 |
| Mosaics | 182 | 191 | +9 |
| **Total** | **148,060** | **145,776** | **-2,284** |
