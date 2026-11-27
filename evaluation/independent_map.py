#!/usr/bin/env python3
"""
Detection preservation with an INDEPENDENT detector (task 4.1 core, used
for gate G1): torchvision Faster R-CNN R50-FPN v2 (COCO), a different
architecture from the thesis detector (YOLOv8n), so it does not grade its
own ROI selection.

Protocol:
  * N frames evenly spaced over a segment (default 20).
  * Reference = Faster R-CNN on the SOURCE frames, score >= 0.5, classes
    person, bicycle, car, motorcycle, bus, truck (pseudo ground truth;
    the scenes have no box annotations).
  * Test = Faster R-CNN on the DECODED frames (score >= 0.05).
  * AP@0.5 per class (all-point interpolated, VOC style), mAP = mean over
    classes present in the reference; also recall@0.5 score.
Reference detections are cached per segment, and detections on each decoded
file are cached by name + size (an interrupted verdict run resumes).

Environment: FRCNN_THREADS = torch CPU threads for the detector (default 2).
"""

import json
from pathlib import Path

import cv2
import numpy as np

KEEP = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}
_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        import torch
        from torchvision.models.detection import (fasterrcnn_resnet50_fpn_v2,
                                                  FasterRCNN_ResNet50_FPN_V2_Weights)
        import os
        torch.set_num_threads(int(os.environ.get("FRCNN_THREADS", "2")))
        _MODEL = fasterrcnn_resnet50_fpn_v2(
            weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1).eval()
    return _MODEL


def read_frames(path, idx):
    cap = cv2.VideoCapture(str(path))
    want, out, i = set(idx), {}, 0
    while len(out) < len(want):
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = f
        i += 1
    cap.release()
    return [out[i] for i in idx if i in out]


def detect(frames, thr):
    import torch
    m = model()
    res = []
    with torch.no_grad():
        for f in frames:
            x = torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255
            o = m([x])[0]
            dets = []
            for b, l, s in zip(o["boxes"].tolist(), o["labels"].tolist(), o["scores"].tolist()):
                if l in KEEP and s >= thr:
                    dets.append({"bbox": [round(v, 1) for v in b], "label": int(l),
                                 "score": round(float(s), 4)})
            res.append(dets)
    return res


def frame_indices(n, k=20):
    k = min(k, n)
    return sorted({int(round(i * (n - 1) / max(1, k - 1))) for i in range(k)})


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def ap50(ref, test):
    """ref/test: per-frame lists of dets. Returns (mAP, per-class AP, recall@0.5)."""
    classes = sorted({d["label"] for fr in ref for d in fr})
    aps, rec_hits, rec_tot = {}, 0, 0
    for c in classes:
        gts = [[d for d in fr if d["label"] == c] for fr in ref]
        npos = sum(len(g) for g in gts)
        preds = sorted([(d["score"], fi, d["bbox"]) for fi, fr in enumerate(test)
                        for d in fr if d["label"] == c], reverse=True)
        used = [[False] * len(g) for g in gts]
        tp, fp = [], []
        for s, fi, bb in preds:
            best, bj = 0.0, -1
            for j, g in enumerate(gts[fi]):
                v = _iou(bb, g["bbox"])
                if v > best:
                    best, bj = v, j
            if best >= 0.5 and not used[fi][bj]:
                used[fi][bj] = True
                tp.append(1); fp.append(0)
                if s >= 0.5:
                    rec_hits += 1
            else:
                tp.append(0); fp.append(1)
        rec_tot += npos
        if npos == 0:
            continue
        tp, fp = np.cumsum(tp), np.cumsum(fp)
        recall = tp / npos if len(tp) else np.array([0.0])
        prec = tp / np.maximum(tp + fp, 1e-9) if len(tp) else np.array([0.0])
        mrec = np.concatenate([[0.0], recall, [1.0]])
        mpre = np.concatenate([[0.0], prec, [0.0]])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        aps[KEEP[c]] = round(float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])), 4)
    m = round(float(np.mean(list(aps.values()))), 4) if aps else None
    return m, aps, (round(rec_hits / rec_tot, 4) if rec_tot else None)


def reference(src, cache_dir, n_frames, k=20):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_dir / f"frcnn_ref_{Path(src).stem}.json"
    idx = frame_indices(n_frames, k)
    if cp.exists():
        d = json.loads(cp.read_text())
        if d["idx"] == idx:
            return idx, d["dets"]
    dets = detect(read_frames(src, idx), 0.5)
    cp.write_text(json.dumps({"idx": idx, "dets": dets}))
    return idx, dets


def evaluate(src, decoded, cache_dir, n_frames, k=20):
    idx, ref = reference(src, cache_dir, n_frames, k)
    # detections on decoded files are cached too (keyed by name + size), so
    # an interrupted verdict run resumes instead of recomputing
    st = Path(decoded).stat()
    tp = Path(cache_dir) / f"frcnn_test_{Path(decoded).stem}_{st.st_size}.json"
    if tp.exists() and json.loads(tp.read_text())["idx"] == idx:
        test = json.loads(tp.read_text())["dets"]
    else:
        test = detect(read_frames(decoded, idx), 0.05)
        tp.write_text(json.dumps({"idx": idx, "dets": test}))
    m, aps, rec = ap50(ref, test)
    return {"map50": m, "ap50": aps, "recall50": rec, "frames": len(idx),
            "ref_objects": sum(len(f) for f in ref)}
