import cv2
import importlib.util
import os
from pathlib import Path

import numpy as np

# COCO vehicle class IDs
VEHICLE_CLASSES = {2, 3, 5, 6, 7}  # car, motorcycle, bus, train, truck

_UNIT = np.arange(256, dtype=np.float32) / 255      # uint8 -> 0..1, as the networks expect

LOW_LIGHT_MEAN = 80     # mean luma below which a frame is enhanced for the detector


def low_light_enhance(frame, frame_mean):
    """A dark frame as the detector should see it: contrast-limited histogram
    equalisation of the lightness channel, stronger below a mean luma of 40.
    It costs tens of milliseconds at 1080p, so call it only for frames that go
    to the detector (until 2026-12-16 the nodes enhanced every dark frame and
    used one in three)."""
    clip = 4.0 if frame_mean < 40 else 3.0
    l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

# ── Pluggable detector interface (U1: neural-ROI upgrade hook) ─────────────
# All detectors must implement detect(frame, conf) -> [{bbox, priority, class}].
# This keeps YOLOv8n as the thesis baseline while allowing Swin-Transformer,
# neural latent-scaling ROI (Perugachi-Diaz 2022), foveated (Galan 2011),
# or codec-independent pre/post ROI modules to be swapped without touching
# capture_stream.py. Register new models in DETECTOR_REGISTRY.

DETECTOR_REGISTRY = {}


def register_detector(name):
    """Decorator to register a new detector backend."""
    def deco(cls):
        DETECTOR_REGISTRY[name] = cls
        return cls
    return deco


class BaseDetector:
    """Common interface for all ROI detectors."""
    name = "base"

    def detect(self, frame, conf=0.25):
        raise NotImplementedError

    @staticmethod
    def priority_for_class(cls_id):
        if cls_id == 0:
            return "high"
        elif cls_id in VEHICLE_CLASSES:
            return "medium"
        return "low"


def create_detector(model_type='yolo', model_path='yolov8n.pt', **kwargs):
    """Factory: returns a detector instance by registry name."""
    cls = DETECTOR_REGISTRY.get(model_type)
    if cls is None:
        raise ValueError(f"Unknown detector '{model_type}'. Available: {sorted(DETECTOR_REGISTRY)}")
    if model_type == 'yolo':
        return cls(model_type=model_type, model_path=model_path, **kwargs)
    if model_type == 'yolo-onnx':
        return cls(model_path=model_path, **kwargs)
    return cls(**kwargs)


@register_detector('yolo')
class YoloDetector(BaseDetector):
    name = "yolo-yolov8n-baseline"

    def __init__(self, model_type='yolo', model_path='yolov8n.pt'):
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
        except ImportError:
            raise ImportError("Please install ultralytics: pip install ultralytics")
        self.model_path = model_path

    def detect(self, frame, conf=0.25):
        results = self.model(frame, verbose=False, conf=conf)
        rects = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = box.xyxy[0]
                rects.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "priority": self.priority_for_class(cls_id),
                    "class": cls_id
                })
        return rects


@register_detector('yolo-onnx')
class OnnxYoloDetector(BaseDetector):
    """YOLOv8n on ONNX Runtime (CPU), a faster backend for the edge node.

    The pipeline is YoloDetector's (ultralytics predict on one BGR frame):
    rectangular letterbox to 640 (stride 32, pad 114), BGR->RGB, /255, the
    fused network exported by export_onnx.py, ultralytics'
    non_max_suppression (IoU 0.7, class-aware, at most 300 boxes) and
    scale_boxes. Only the network's kernels differ (ONNX Runtime instead of
    PyTorch); evaluation/test_onnx_detector.py measures the agreement. The
    evaluations use YoloDetector; this backend is opt-in (--detector yolo-onnx).
    A .pt model_path selects the .onnx next to it, exported on first use."""
    name = "yolo-yolov8n-onnxruntime"

    def __init__(self, model_path='yolov8n.onnx', threads=None, imgsz=640, iou=0.7, max_det=300):
        import onnxruntime as ort
        import torch
        from ultralytics.data.augment import LetterBox
        from ultralytics.utils import nms, ops
        path = Path(model_path)
        if path.suffix == ".pt":
            path = path.with_suffix(".onnx")
        if not path.exists():
            weights = path.with_suffix(".pt")
            if not weights.exists():
                raise FileNotFoundError(f"{path} (and no {weights.name} to export it from)")
            spec = importlib.util.spec_from_file_location(
                "export_onnx", Path(__file__).with_name("export_onnx.py"))
            exporter = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(exporter)
            print(f"[detector] exporting {weights} -> {path}")
            exporter.export(weights, path)
        so = ort.SessionOptions()
        # the network's threads must not spin while they wait for the next frame:
        # that took a third of the detector's CPU time from the rest of the node
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if threads:
            so.intra_op_num_threads = int(threads)
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.letterbox = LetterBox((imgsz, imgsz), auto=True, stride=32)
        self._torch, self._nms, self._ops = torch, nms, ops
        self.iou, self.max_det = iou, max_det
        self.model_path = str(path)

    def detect(self, frame, conf=0.25):
        im = self.letterbox(image=frame)
        x = np.empty((1, 3, *im.shape[:2]), np.float32)
        for k, plane in enumerate(cv2.split(im)[::-1]):         # BGR -> RGB planes, / 255
            cv2.LUT(plane, _UNIT, dst=x[0, k])
        pred = self.session.run(None, {self.input_name: x})[0]
        det = self._nms.non_max_suppression(self._torch.from_numpy(pred), conf, self.iou, None, False,
                                            max_det=self.max_det, nc=0, end2end=False)[0]
        det[:, :4] = self._ops.scale_boxes(x.shape[2:], det[:, :4], frame.shape)
        rects = []
        for x1, y1, x2, y2, _score, cls in det.tolist():
            cls_id = int(cls)
            rects.append({
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "priority": self.priority_for_class(cls_id),
                "class": cls_id
            })
        return rects


@register_detector('mock')
class MockDetector(BaseDetector):
    """Lightweight stub for unit tests / edge devices without YOLO."""
    name = "mock"

    def detect(self, frame, conf=0.25):
        return []


# ── Backward compatibility: Detector == YoloDetector ────────────────────────
class Detector(YoloDetector):
    def __init__(self, model_type='yolo', model_path='yolov8n.pt'):
        if model_type != 'yolo':
            # delegate to registry for future backends (swin, neural, foveated)
            inst = create_detector(model_type, model_path)
            self.__class__ = inst.__class__
            self.__dict__.update(inst.__dict__)
            return
        super().__init__(model_type=model_type, model_path=model_path)
