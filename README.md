# Artwork Type Classification for Metadata Suggestion

*Applied Data Science Project — Politecnico di Torino, in collaboration with Fondazione LINKS*

## Overview

The digitisation of cultural heritage produces large collections of artefacts that curators must annotate manually with metadata, a slow and costly process. Within the **REEVALUATE** project, a metadata suggestion pipeline supports curators by proposing metadata for newly digitised artefacts starting from their images.

This project develops an **efficient image classification model** that predicts the **type of artefact** (e.g. painting, building, clothing, …) from a single image, to be integrated into that pipeline and improve its suggestions.

The model predicts one of 7 classes: Painting, Buildings, Documents, Clothing, Instruments, Medals, Mosaics. We compare five pretrained backbones (ResNet-50, EfficientNet-B4, SwinV2-B, DINOv2-B, SigLIP 2-B), trained only on the head or fully fine-tuned, with data augmentation, oversampling and different losses to deal with the strong class imbalance.

## Repository structure

| Path | Content |
|---|---|
| [`configs/`](configs/README.md) | One YAML file per experiment |
| [`data/`](data/README.md) | Train/val/test split, class mapping and files used to clean the labels |
| [`docs/checkpoints/`](docs/checkpoints) | Presentations of the project checkpoints |
| `scripts/` | Dataset preparation, latency measurement and ONNX export |
| `src/` | Model, data loading, losses, metrics and training |
| [`LINKS_ADSP-Artwork_type_classification.pdf`](LINKS_ADSP-Artwork_type_classification.pdf) | Project pitch |

## Setup

```bash
pip install -r requirements.txt
```

The images are not in the repository. The configs read them from the path of our Kaggle dataset; to run somewhere else, set `--data.data_root` to the folder that contains `images/`.

## Usage

Run all the commands from the root of the repository. `<name>` is the name of a config, see [configs/README.md](configs/README.md).

```bash
# train
python -m src.main fit --config configs/<name>.yaml --data.data_root path/to/dataset

# evaluate the best checkpoint on the test split
python -m src.main test --config configs/<name>.yaml --data.data_root path/to/dataset \
    --ckpt_path runs/<name>/checkpoints/best.ckpt

# measure the latency on a single image (--device cuda or cpu)
python -m scripts.measure_latency --config configs/<name>.yaml --data_root path/to/dataset --device cpu --no_wandb

# export to ONNX (add --quantize to also write the INT8 model, only for siglip2b_7classes_cleaned_256)
python -m scripts.export_onnx --ckpt_path runs/<name>/checkpoints/best.ckpt
```

Training and evaluation log to Weights & Biases: run `wandb login` first, or add `--wandb_project null` to disable it. Checkpoints, metrics and confusion matrices are saved in `runs/<name>/`.

To rebuild the split from the original dataset, see [data/README.md](data/README.md).

## Results

The main metric is the **macro-F1**: Painting and Buildings are about 98% of the images, so the accuracy says little about the rare classes. The test split has 29,118 images.

For each backbone, the run with the best macro-F1 on the test split:

| Backbone | Config | Test macro-F1 | GPU (ms) | CPU (ms) |
|---|---|---:|---:|---:|
| ResNet-50 | `resnet50_head_7classes_cleaned_os` | 0.866 | 11 | 69 |
| EfficientNet-B4 | `efficientnetb4_head_7classes_cleaned_448` | 0.892 | 29 | 231 |
| SwinV2-B | `swinv2b_head_7classes_cleaned_384` | 0.910 | 73 | 1349 |
| DINOv2-B | `dinov2b_7classes_cleaned_252_aug_cbfocal` | 0.921 | 12 | 266 |
| SigLIP 2-B | `siglip2b_7classes_cleaned_256` | 0.939 | 13 | 210 |

Latency is the median time from the encoded image to the predicted label (decoding, preprocessing and inference), one image at a time, over 500 test images. GPU: Tesla T4 with mixed precision. CPU: Intel Core i7-10750H.

The results of all the experiments are in [configs/README.md](configs/README.md#experiments).

### Final model

The final model is `siglip2b_7classes_cleaned_256` (SigLIP 2-B, fully fine-tuned): test macro-F1 **0.939**.

| Class | Test F1 | Test images |
|---|---:|---:|
| Painting | 0.996 | 14,695 |
| Buildings | 0.997 | 13,775 |
| Documents | 0.858 | 200 |
| Clothing | 0.988 | 164 |
| Instruments | 0.966 | 133 |
| Medals | 0.987 | 117 |
| Mosaics | 0.781 | 34 |

#### ONNX export

As an additional step, the final model can be exported to ONNX, to run it without PyTorch. With `--quantize`, the script also writes a version with dynamic INT8 quantization, meant for CPU (one layer is kept in fp32 to limit the error):

| Version | Test macro-F1 | File size | CPU (ms) |
|---|---:|---:|---:|
| ONNX | 0.939 | 372 MB | 162 |
| ONNX INT8 | 0.936 | 102 MB | 125 |

CPU latency is measured with ONNX Runtime, so it is not directly comparable with the backbone table in [Results](#results), measured with PyTorch.

## Team

- Fabio Stradiotti
- Ludovica Ivaldi
- Giulia De Santis
