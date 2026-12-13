#!/usr/bin/env python3
"""Export the node's YOLOv8n detector to ONNX for the ONNX Runtime backend.

Uses torch's TorchScript-based exporter (dynamo=False). It needs neither the
`onnx` package nor ultralytics' own exporter, which would try to pip-install
missing packages. Nothing is downloaded.

The exported graph is the fused inference model that the ultralytics PyTorch
path runs (AutoBackend fuses Conv+BN), with the Detect head in export mode:

  input   images   (1, 3, H, W) float32, RGB in [0, 1]; H and W are dynamic
                   (ultralytics' rectangular letterbox: long side 640, short
                   side padded to a multiple of 32)
  output  output0  (1, 84, A): decoded xywh boxes in input pixels and the 80
                   class scores, the tensor the PyTorch path passes to NMS

detector.OnnxYoloDetector adds the same letterbox, NMS and box scaling, and
evaluation/test_onnx_detector.py checks it against the PyTorch path.

Usage:
  python3 edge-node/export_onnx.py [--weights models/yolov8n.pt] [--out models/yolov8n.onnx]
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _no_onnx_package_patch():
    """The TorchScript exporter builds the ModelProto in C++, then calls
    _add_onnxscript_fn, which imports `onnx` only to append custom onnxscript
    functions and returns the bytes unchanged when there are none. YOLOv8n
    registers no custom symbolic functions, so without the `onnx` package that
    step is replaced by the identity."""
    try:
        import onnx  # noqa: F401
        return
    except ImportError:
        pass
    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils, utils
    identity = lambda model_bytes, custom_opsets: model_bytes  # noqa: E731
    onnx_proto_utils._add_onnxscript_fn = identity
    utils.onnx_proto_utils._add_onnxscript_fn = identity


def export(weights, out, opset=17):
    import torch
    from ultralytics import YOLO

    _no_onnx_package_patch()
    model = YOLO(str(weights)).model.float().eval()
    model = model.fuse()
    for p in model.parameters():
        p.requires_grad_(False)
    head = model.model[-1]
    head.export, head.format, head.dynamic = True, "onnx", True
    im = torch.zeros(1, 3, 384, 640)
    with torch.no_grad():
        model(im)                                   # builds the head's anchors once
        torch.onnx.export(model, im, str(out), opset_version=opset, dynamo=False,
                          input_names=["images"], output_names=["output0"],
                          dynamic_axes={"images": {2: "height", 3: "width"},
                                        "output0": {2: "anchors"}},
                          do_constant_folding=True)
    return Path(out)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--weights", default=str(ROOT / "models" / "yolov8n.pt"))
    p.add_argument("--out", default=None, help="default: the weights path with .onnx")
    p.add_argument("--opset", type=int, default=17)
    a = p.parse_args()
    out = Path(a.out) if a.out else Path(a.weights).with_suffix(".onnx")
    print(f"exported {export(a.weights, out, a.opset)} ({out.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
