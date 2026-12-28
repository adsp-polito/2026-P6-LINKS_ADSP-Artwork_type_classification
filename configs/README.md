# Configs

One file per experiment, read by `src/main.py`. All of them use the split `data/split7_cleaned.csv`, seed 42, batch size 64 and 20 epochs. The file name is also the `run_name`, which is the id of the run on Weights & Biases and the name of its folder in `runs/`.

## Names

`<model>[_head]_7classes_cleaned[_<img_size>][_aug][_os][_<loss>].yaml`

| Part | Meaning |
|---|---|
| `head` | Only the classification head is trained, on a frozen backbone. Without it, the whole network is fine-tuned |
| `7classes_cleaned` | Split with 7 classes, after label cleaning |
| `<img_size>` | Input size in pixels. When missing, 224 |
| `aug` | Online data augmentation (`src/augmentation.py`) |
| `os` | Oversampling of the rare classes (`OVERSAMPLING_FACTORS` in `src/data.py`) |
| `wce`, `la`, `cbfocal` | Loss: weighted cross-entropy, logit-adjusted, class-balanced focal (`src/losses.py`). When missing, cross-entropy |

## Usage

Run from the root of the repository:

```bash
# train
python -m src.main fit --config configs/<name>.yaml

# evaluate the best checkpoint on the validation or test split
python -m src.main validate --config configs/<name>.yaml --ckpt_path runs/<name>/checkpoints/best.ckpt
python -m src.main test --config configs/<name>.yaml --ckpt_path runs/<name>/checkpoints/best.ckpt
```

Any value can be overridden from the command line. `data_root` is the path of the dataset on Kaggle, so change it to run somewhere else:

- `--data.data_root path/to/dataset`: folder that contains `images/`
- `--wandb_project null`: do not log to Weights & Biases

## Experiments

`Training`: `head` = frozen backbone, `full` = fine-tuning of the whole network.

### ResNet-50

timm model: `resnet50.tv_in1k`

Median latency across all the runs: 12 ms on GPU and 69 ms on CPU

| Config | Training | Image size | Aug. | Oversampling | Loss | Test macro-F1 |
|---|---|---:|---|---|---|---:|
| `resnet50_head_7classes_cleaned` | head | 224 | - | - | CE | 0.846 |
| `resnet50_head_7classes_cleaned_aug` | head | 224 | yes | - | CE | 0.860 |
| `resnet50_head_7classes_cleaned_aug_os` | head | 224 | yes | yes | CE | 0.856 |
| `resnet50_head_7classes_cleaned_os` | head | 224 | - | yes | CE | 0.866 |
| `resnet50_head_7classes_cleaned_os_cbfocal` | head | 224 | - | yes | CB focal | 0.862 |
| `resnet50_head_7classes_cleaned_os_la` | head | 224 | - | yes | Logit-adjusted | 0.813 |
| `resnet50_head_7classes_cleaned_os_wce` | head | 224 | - | yes | Weighted CE | 0.861 |
| `resnet50_7classes_cleaned_224_os` | full | 224 | - | yes | CE (label smoothing 0.1) | 0.859 |

### EfficientNet-B4

timm model: `efficientnet_b4.ra2_in1k`

Latency: 29 ms on GPU and 231 ms on CPU

| Config | Training | Image size | Aug. | Oversampling | Loss | Test macro-F1 |
|---|---|---:|---|---|---|---:|
| `efficientnetb4_head_7classes_cleaned_448` | head | 448 | - | - | CE | 0.892 |

### SwinV2-B

timm model: `swinv2_base_window12to16_192to256.ms_in22k_ft_in1k` (256 px), `swinv2_base_window12to24_192to384.ms_in22k_ft_in1k` (384 px)

Median latency across all the runs: 34 ms on GPU and 364 ms on CPU (256 px), 73 ms on GPU and 1349 ms on CPU (384 px)

| Config | Training | Image size | Aug. | Oversampling | Loss | Test macro-F1 |
|---|---|---:|---|---|---|---:|
| `swinv2b_head_7classes_cleaned_256` | head | 256 | - | - | CE | 0.891 |
| `swinv2b_head_7classes_cleaned_256_aug` | head | 256 | yes | - | CE | 0.904 |
| `swinv2b_head_7classes_cleaned_256_aug_cbfocal` | head | 256 | yes | - | CB focal | 0.905 |
| `swinv2b_head_7classes_cleaned_256_aug_la` | head | 256 | yes | - | Logit-adjusted | 0.849 |
| `swinv2b_head_7classes_cleaned_256_aug_os` | head | 256 | yes | yes | CE | 0.900 |
| `swinv2b_head_7classes_cleaned_256_aug_wce` | head | 256 | yes | - | Weighted CE | 0.894 |
| `swinv2b_head_7classes_cleaned_256_os` | head | 256 | - | yes | CE | 0.891 |
| `swinv2b_head_7classes_cleaned_384` | head | 384 | - | - | CE | 0.910 |

### DINOv2-B

timm model: `vit_base_patch14_reg4_dinov2.lvd142m`

Median latency across all the runs: 11 ms on GPU and 276 ms on CPU

| Config | Training | Image size | Aug. | Oversampling | Loss | Test macro-F1 |
|---|---|---:|---|---|---|---:|
| `dinov2b_head_7classes_cleaned_252` | head | 252 | - | - | CE | 0.895 |
| `dinov2b_head_7classes_cleaned_252_aug` | head | 252 | yes | - | CE | 0.909 |
| `dinov2b_head_7classes_cleaned_252_aug_cbfocal` | head | 252 | yes | - | CB focal | 0.911 |
| `dinov2b_head_7classes_cleaned_252_aug_la` | head | 252 | yes | - | Logit-adjusted | 0.817 |
| `dinov2b_head_7classes_cleaned_252_aug_os` | head | 252 | yes | yes | CE | 0.907 |
| `dinov2b_head_7classes_cleaned_252_aug_wce` | head | 252 | yes | - | Weighted CE | 0.897 |
| `dinov2b_head_7classes_cleaned_252_os` | head | 252 | - | yes | CE | 0.902 |
| `dinov2b_7classes_cleaned_252_aug_cbfocal` | full | 252 | yes | - | CB focal | 0.921 |

### SigLIP 2-B

timm model: `vit_base_patch16_siglip_256.v2_webli`

Median latency across all the runs: 11 ms on GPU and 210 ms on CPU

| Config | Training | Image size | Aug. | Oversampling | Loss | Test macro-F1 |
|---|---|---:|---|---|---|---:|
| `siglip2b_head_7classes_cleaned_256` | head | 256 | - | - | CE | 0.936 |
| `siglip2b_head_7classes_cleaned_256_aug` | head | 256 | yes | - | CE | 0.933 |
| `siglip2b_head_7classes_cleaned_256_aug_os` | head | 256 | yes | yes | CE | 0.935 |
| `siglip2b_head_7classes_cleaned_256_cbfocal` | head | 256 | - | - | CB focal | 0.929 |
| `siglip2b_head_7classes_cleaned_256_la` | head | 256 | - | - | Logit-adjusted | 0.844 |
| `siglip2b_head_7classes_cleaned_256_os` | head | 256 | - | yes | CE | 0.929 |
| `siglip2b_head_7classes_cleaned_256_wce` | head | 256 | - | - | Weighted CE | 0.924 |
| `siglip2b_7classes_cleaned_256` | full | 256 | - | - | CE (label smoothing 0.1) | 0.939 |
| `siglip2b_7classes_cleaned_256_aug` | full | 256 | yes | - | CE (label smoothing 0.1) | 0.910 |
