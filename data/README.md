# Data

Splits and class taxonomy used to train and evaluate the models. Images are not stored in the repository.

| File | Description |
|---|---|
| `split7_cleaned.csv` | Train/val/test split on 7 classes, after label cleaning. **Used by all the configs.** |
| `class_mapping.csv` | Mapping from the 24 original classes (`old_label`) to the 7 final ones (`new_label`) |
| `cleaning/` | Files used to clean the dataset, see [cleaning/README.md](cleaning/README.md) |

## Split format

`split7_cleaned.csv` has one row per image:

| Column | Description |
|---|---|
| `images_path` | Image path, relative to the dataset root (`images/<uuid>.<ext>`) |
| `label` | One of the 7 classes |
| `split` | `train`, `val` or `test` |
| `artefact` | Wikidata ID of the artefact (e.g. `Q60476913`) |

An artefact can have several images. The split (70/10/20) is done **by artefact**, so all the images of an artefact are in the same split. It is stratified on the 24 original classes, with seed 42.

## Class distribution

Number of images in `split7_cleaned.csv`:

| Class | Train | Val | Test | Total |
|---|---:|---:|---:|---:|
| Painting | 51,583 | 7,384 | 14,695 | 73,662 |
| Buildings | 48,160 | 6,876 | 13,775 | 68,811 |
| Documents | 709 | 104 | 200 | 1,013 |
| Clothing | 564 | 79 | 164 | 807 |
| Instruments | 486 | 75 | 133 | 694 |
| Medals | 418 | 63 | 117 | 598 |
| Mosaics | 136 | 21 | 34 | 191 |
| **Total** | **102,056** | **14,602** | **29,118** | **145,776** |

The 145,776 images belong to 141,951 artefacts. The dataset is strongly imbalanced: Painting and Buildings are about 98% of the images.

## Regenerating the split

Copy `artefacts.csv` from the original dataset into this folder, then run from the root of the repository:

```bash
python scripts/make_splits.py data/artefacts.csv data/class_mapping.csv \
    --version 7_cleaned \
    --exclude-txt data/cleaning/excluded_artefacts_md5.txt \
    --corrections-csv data/cleaning/qwen_checked_Buildings.csv data/cleaning/qwen_checked_Painting.csv data/cleaning/qwen_checked_Clothing_Documents_Instruments_Medals_Mosaics.csv
```

Without `--version`, the script also writes the two splits before label cleaning, which are not used for training: `split_24.csv` (24 original classes) and `split7.csv` (7 classes).
