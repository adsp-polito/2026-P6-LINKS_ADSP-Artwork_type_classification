"""
Export a trained checkpoint to ONNX, with the metadata needed to use it.
Run from the repo root:
    python -m scripts.export_onnx --ckpt_path path/to/best.ckpt [--out_dir path/to/dir] [--quantize]
Writes model.onnx (fp32) in --out_dir and, with --quantize, also model_int8.onnx (dynamic INT8 quantization).
The metadata needed to use it (classes, preprocessing, ...) are stored inside the file
"""
import argparse
import json
from pathlib import Path

import onnx
import timm
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from src.training import ArtworkClassifier

# Layers left in fp32 by --quantize. Chosen for siglip2b_7classes_cleaned_256, where almost all the INT8 error
# comes from this layer alone: other models need their own list.
KEEP_FP32 = ["/blocks/blocks.5/mlp/fc2/MatMul"]


def quantize(onnx_model, int8_path):
    """Dynamic INT8 quantization with per-channel uint8 weights, no calibration images needed."""
    # quantize_dynamic silently ignores unknown layer names
    missing = set(KEEP_FP32) - {node.name for node in onnx_model.graph.node}
    if missing:
        raise ValueError(f"layers not found in the model: {missing}")
    quantize_dynamic(onnx_model, int8_path, weight_type=QuantType.QUInt8, per_channel=True,
                     nodes_to_exclude=KEEP_FP32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", required=True, help="lightning checkpoint (.ckpt)")
    parser.add_argument("--out_dir", help="output folder (default: onnx/ next to the checkpoint)")
    parser.add_argument("--quantize", action="store_true", help="also write the INT8 model (model_int8.onnx)")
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

    if args.quantize:
        int8_path = out_dir / "model_int8.onnx"
        quantize(onnx_model, int8_path)
        print(f"saved {int8_path} ({int8_path.stat().st_size / 1e6:.0f} MB) | INT8, kept in fp32: {KEEP_FP32}")

if __name__ == "__main__":
    main()
