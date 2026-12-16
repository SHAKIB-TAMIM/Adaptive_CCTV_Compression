#!/usr/bin/env python3
"""Tests for edge-node/roi_recorder.py (task 2.6, live encoder-native ROI).

Run: python3 evaluation/test_roi_recorder.py   (works without pytest)
Needs ffmpeg with libx265. Uses a temp dir; ~20 s.
"""
import json
import os
import sys
import tempfile
import time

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


def test_slow_encoder_holds_the_loop_and_bounds_the_memory():
    """An encoder slower than the scene: the pusher waits, the raw frames in
    memory stay below the limit, and every frame is still encoded, in order."""
    with tempfile.TemporaryDirectory() as d:
        frame = np.zeros((240, 360, 3), np.uint8)
        seg_mb = 5 * frame.nbytes / 2 ** 20
        r = RoiSegmentRecorder(d, max_pending_mb=2.5 * seg_mb)      # room for two segments
        done, peak = [], []

        def slow_encode(seq, state, w, h, fps, gop, frames, boxes, t):
            time.sleep(0.05)
            done.append((seq, len(frames)))
            if seq == 3:
                raise RuntimeError("one bad segment")               # must not block the rest
        r._encode = slow_encode
        r.set_state("critical", 360, 240, 15, 5)
        t0 = time.time()
        for _ in range(60):
            r.push(frame, [])
            peak.append(r._pending_bytes / 2 ** 20)
        waited = time.time() - t0
        r.close()
        assert done == [(i, 5) for i in range(12)], done
        assert max(peak) <= 2.5 * seg_mb and r._pending_bytes == 0
        assert r.held_s > 0.3 and waited > 0.3, (r.held_s, waited)
        assert len(r.errors) == 1 and "segment 3" in r.errors[0]
        # a single segment larger than the limit still goes through
        r = RoiSegmentRecorder(d, max_pending_mb=0.001)
        r._encode = lambda *a: done.append("big")
        r.set_state("critical", 360, 240, 15, 5)
        for _ in range(10):
            r.push(frame, [])
        r.close()
        assert done[-2:] == ["big", "big"]


def test_segments_carry_their_wall_clock_times():
    with tempfile.TemporaryDirectory() as d:
        r = RoiSegmentRecorder(d)
        r.set_state("alert", 640, 360, 7.5, 4)
        t0 = time.time()
        for f, _ in _scene(8):
            r.push(f, [])
            time.sleep(0.01)
        t1 = time.time()
        r.close()
        segs = [json.loads(x) for x in open(os.path.join(d, "segments.jsonl"))]
        assert [s["frames"] for s in segs] == [4, 4]
        ts = [x for s in segs for x in (s["t_first"], s["t_last"])]
        assert ts == sorted(ts) and t0 <= ts[0] and ts[-1] <= t1 and len(set(ts)) == 4


def test_record_scales_the_original_frame_and_its_boxes():
    """record(): the analysed frame and its boxes, at the state's stored size."""
    with tempfile.TemporaryDirectory() as d:
        r = RoiSegmentRecorder(d)
        got = []
        r.push = lambda f, b: got.append((f, b))
        big = cv2.resize(_scene(1)[0][0], (1280, 720))
        keep = big.copy()
        r.set_state("normal", 640, 360, 1.875, 19)
        r.record(big, [{"bbox": [100, 300, 221, 461], "priority": "high"}, {"bbox": [0, 0, 9, 9]}])
        r.set_state("critical", 1280, 720, 15, 10)
        r.record(big, [{"bbox": [100, 300, 221, 461], "priority": "high"}])
        assert np.array_equal(got[0][0], cv2.resize(keep, (640, 360), interpolation=cv2.INTER_AREA))
        assert got[0][1] == [{"bbox": [50, 150, 110, 230], "priority": "high"},
                             {"bbox": [0, 0, 4, 4], "priority": "low"}]
        assert got[1][0] is big and got[1][1][0]["bbox"] == [100, 300, 221, 461]
        assert np.array_equal(big, keep)                 # never modified
        assert r.pending() == 0
        r.close()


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
