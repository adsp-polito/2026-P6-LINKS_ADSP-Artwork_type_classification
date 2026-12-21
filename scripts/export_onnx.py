"""
Export a trained checkpoint to ONNX (fp32, no quantization), with the metadata needed to use it.
Run from the repo root:
    python -m scripts.export_onnx --ckpt_path path/to/best.ckpt [--out_dir path/to/dir]
Writes model.onnx in --out_dir.
The metadata needed to use it (classes, preprocessing, ...) are stored inside the file
"""
import argparse
import json
from pathlib import Path

import onnx
import timm
import torch

from src.training import ArtworkClassifier

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", required=True, help="lightning checkpoint (.ckpt)")
    parser.add_argument("--out_dir", help="output folder (default: onnx/ next to the checkpoint)")
    args = parser.parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.ckpt_path).parent / "onnx"

    model = ArtworkClassifier.load_from_checkpoint(args.ckpt_path, map_location="cpu", pretrained=False).eval()
    hp = model.hparams
    cfg = timm.get_pretrained_cfg(hp.model_name)

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"
    image = torch.randn(1, 3, hp.img_size, hp.img_size)
    torch.onnx.export(
        model.network,
        image,
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={
            "image": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )

    meta = {
        "model_name": hp.model_name,
        "checkpoint": Path(args.ckpt_path).name,
        "classes": list(model.classes),
        "img_size": hp.img_size,
        "preprocessing": "RGB, resize to img_size x img_size (bilinear, no crop), scale to [0, 1], "
                         "normalize with mean and std",
        "mean": list(cfg.mean),
        "std": list(cfg.std),
        "input": "image: float32 [batch, 3, img_size, img_size]",
        "output": "logits: float32 [batch, num_classes], no softmax; the argmax is the index in classes",
        "opset": 17,
    }
    onnx_model = onnx.load(onnx_path)
    onnx.helper.set_model_props(onnx_model, {k: v if isinstance(v, str) else json.dumps(v) for k, v in meta.items()})
    onnx.save(onnx_model, onnx_path)

    print(f"saved {onnx_path} ({onnx_path.stat().st_size / 1e6:.0f} MB) | {hp.model_name} | {meta['classes']}")


if __name__ == "__main__":
    main()
