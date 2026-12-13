#!/usr/bin/env python3
"""Agreement of the ONNX Runtime detector backend with the PyTorch backend
(task 4.4 follow-up).

detector.OnnxYoloDetector runs the same letterbox, NMS and box scaling as
detector.YoloDetector, the backend every evaluation uses. Only the network's
kernels differ. The test compares the two detection lists frame by frame, on
frames sampled from the thesis clips (720p to 4K) and the CDnet scenes, at the
node's two confidence thresholds (0.30, and 0.20 in low light).

Boxes are paired greedily by IoU within a class. A pair agrees when every
coordinate is within 1 px: coordinates differ by about 1e-3 px, and int
truncation can still move a box edge by one pixel. The test passes when at
least 99 % of the PyTorch boxes have an agreeing ONNX box and the ONNX backend
adds at most 1 % extra boxes. Timings are reported as well; they are relative
only, because they depend on the machine's load.

Run: python3 evaluation/test_onnx_detector.py [--frames 8] [--out experiments/onnx_detector_<date>]
(no pytest needed; exit status 1 on failure)
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "edge-node"))

CLIPS = [ROOT / "data" / "thesis_clips" / f for f in
         ("crowd.mp4", "day_empty.mp4", "day_person.mp4", "motion_only.mp4", "night.mp4")] + \
        [ROOT / "experiments" / "phase2_w2w3_20261116" / "sources" / f for f in
         ("cdnet_highway.mp4", "cdnet_pedestrians.mp4", "cdnet_streetCornerAtNight.mp4")]
CONFS = (0.30, 0.20)


def sample_frames(path, n):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(0, max(total - 1, 0), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append((int(i), f))
    cap.release()
    return frames


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def compare(ref, new):
    """Greedy IoU pairing within a class -> (agreeing pairs, max coordinate
    difference over pairs, unmatched ref boxes, unmatched new boxes)."""
    pairs, used = [], set()
    cand = sorted(((iou(r["bbox"], n["bbox"]), i, j) for i, r in enumerate(ref)
                   for j, n in enumerate(new) if r["class"] == n["class"]), reverse=True)
    taken = set()
    for v, i, j in cand:
        if v <= 0 or i in taken or j in used:
            continue
        taken.add(i)
        used.add(j)
        pairs.append(max(abs(p - q) for p, q in zip(ref[i]["bbox"], new[j]["bbox"])))
    agree = sum(1 for d in pairs if d <= 1)
    return agree, max(pairs, default=0), len(ref) - len(pairs), len(new) - len(pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--frames", type=int, default=8, help="frames sampled per clip")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    from detector import OnnxYoloDetector, YoloDetector
    weights = ROOT / "models" / "yolov8n.pt"
    torch_det = YoloDetector(model_path=str(weights))
    onnx_det = OnnxYoloDetector(model_path=str(weights))
    warm = np.zeros((480, 640, 3), np.uint8)
    torch_det.detect(warm, 0.3)
    onnx_det.detect(warm, 0.3)

    rows, t_torch, t_onnx = [], [], []
    for clip in CLIPS:
        if not clip.exists():
            print(f"skip (missing): {clip}")
            continue
        for idx, frame in sample_frames(clip, a.frames):
            for conf in CONFS:
                t0 = time.perf_counter()
                ref = torch_det.detect(frame, conf)
                t1 = time.perf_counter()
                new = onnx_det.detect(frame, conf)
                t2 = time.perf_counter()
                t_torch.append(t1 - t0)
                t_onnx.append(t2 - t1)
                agree, dmax, miss, extra = compare(ref, new)
                rows.append({"clip": clip.name, "frame": idx, "size": list(frame.shape[1::-1]),
                             "conf": conf, "torch_boxes": len(ref), "onnx_boxes": len(new),
                             "agree": agree, "max_px_diff": dmax, "missed": miss, "extra": extra,
                             "identical": ref == new})
    n_ref = sum(r["torch_boxes"] for r in rows)
    n_agree = sum(r["agree"] for r in rows)
    n_extra = sum(r["extra"] for r in rows)
    summary = {
        "frames": len(rows) // len(CONFS), "comparisons": len(rows),
        "torch_boxes": n_ref, "onnx_boxes": sum(r["onnx_boxes"] for r in rows),
        "agreeing_boxes": n_agree, "agree_frac": round(n_agree / max(n_ref, 1), 4),
        "extra_frac": round(n_extra / max(n_ref, 1), 4),
        "missed_boxes": sum(r["missed"] for r in rows), "extra_boxes": n_extra,
        "identical_lists_frac": round(sum(r["identical"] for r in rows) / max(len(rows), 1), 4),
        "max_px_diff": max((r["max_px_diff"] for r in rows), default=0),
        "median_ms": {"torch": round(1e3 * statistics.median(t_torch), 1),
                      "onnxruntime": round(1e3 * statistics.median(t_onnx), 1)},
        "speedup_median": round(statistics.median(t_torch) / statistics.median(t_onnx), 2),
        "note": "timings depend on machine load; relative only",
    }
    ok = summary["agree_frac"] >= 0.99 and summary["extra_frac"] <= 0.01
    summary["pass"] = ok
    print(json.dumps(summary, indent=1))
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    if not ok:
        bad = [r for r in rows if r["missed"] or r["extra"] or r["agree"] < r["torch_boxes"]]
        print("disagreements:", json.dumps(bad[:10], indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
