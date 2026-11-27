#!/usr/bin/env python3
"""Tests for edge-node/roi_recorder.py (task 2.6, live encoder-native ROI).

Run: python3 evaluation/test_roi_recorder.py   (works without pytest)
Needs ffmpeg with libx265. Uses a temp dir; ~20 s.
"""
import json
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "edge-node"))

from roi_recorder import RoiSegmentRecorder  # noqa: E402
from temporal_policy import StateFrameDecimator, state_output_fps, state_gop  # noqa: E402


def _scene(n, seed=1):
    rng = np.random.default_rng(seed)
    bg = cv2.GaussianBlur((rng.random((360, 640, 3)) * 255).astype(np.uint8), (0, 0), 2)
    obj = cv2.GaussianBlur((rng.random((80, 60, 3)) * 255).astype(np.uint8), (0, 0), 1.5)
    out = []
    for i in range(n):
        f = bg.copy()
        x = 50 + (8 * i) % 500
        f[150:230, x:x + 60] = obj
        out.append((f, (x, 150, x + 60, 230)))
    return out


def _decode_all(d):
    segs = [json.loads(l) for l in open(os.path.join(d, "segments.jsonl"))]
    frames = []
    for s in segs:
        cap = cv2.VideoCapture(os.path.join(d, s["file"]))
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    return segs, frames


def test_every_kept_frame_recorded_across_state_changes():
    d = tempfile.mkdtemp(prefix="roirec_")
    rec, dec = RoiSegmentRecorder(d), StateFrameDecimator(15)
    plan = ["normal"] * 150 + ["critical"] * 30 + ["alert"] * 45 + ["normal"] * 30
    scene, prev, kept = _scene(len(plan)), None, 0
    for (f, b), s in zip(scene, plan):
        if s != prev:
            rec.set_state(s, 640, 360, state_output_fps(15, s), state_gop(15, s))
            prev = s
        if dec.keep(s):
            rec.push(f, [{"bbox": list(b), "priority": "high"}])
            kept += 1
    rec.close()
    segs, frames = _decode_all(d)
    assert not rec.errors, rec.errors
    assert sum(s["frames"] for s in segs) == kept == len(frames)
    assert {s["state"] for s in segs} == {"normal", "critical", "alert"}
    assert all(len(s["sha256"]) == 64 for s in segs)
    # CRITICAL segments carry no ROI regions (full quality)
    assert all(not s["regions"] for s in segs if s["state"] == "critical")


def test_roi_offsets_raise_roi_quality_vs_neutral():
    scene = _scene(40)
    res = {}
    for name, off in [("neutral", {"q_high": 0, "q_med": 0, "q_bg": 0}), ("roi", None)]:
        d = tempfile.mkdtemp(prefix=f"roirec_{name}_")
        r = RoiSegmentRecorder(d, offsets=off)
        r.set_state("normal", 640, 360, 2.0, 20)
        for f, b in scene:
            r.push(f, [{"bbox": list(b), "priority": "high"}])
        r.close()
        _, frames = _decode_all(d)
        roi = []
        for (o, (x1, y1, x2, y2)), fr in zip(scene, frames):
            e = (o[y1:y2, x1:x2].astype(float) - fr[y1:y2, x1:x2].astype(float)) ** 2
            roi.append(10 * np.log10(255 ** 2 / e.mean()))
        res[name] = float(np.mean(roi))
    assert res["roi"] > res["neutral"] + 0.5, res


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                failed += 1
                print("FAIL", name, e)
    sys.exit(1 if failed else 0)
