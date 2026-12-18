#!/usr/bin/env python3
"""
Scene adaptivity for static-camera CCTV compression (W2).

Provides:
  * global-motion estimation (phase correlation on downscaled luma) to decide
    automatically whether a camera is STATIC or MOVING. Limits (C93): it compares
    neighbouring samples only, so slow drift and forward motion (a driving car)
    pass as static, and a crowd that fills the frame counts as moving. To check
    a scene properly, use camera_motion_check.py;
  * a MOG2-based foreground/motion model with motion-coverage statistics and
    per-window motion bounding boxes (usable as extra LOW-priority ROIs);
  * a temporal-median background estimate (ring buffer), the building block
    for the codec-independent composite mode (task 2.10).

CLI:
  python3 evaluation/scene_adaptivity.py --source clip.mp4 [--sample 5] [--json out.json]
prints a JSON verdict:
  {"static": true, "median_shift_px": 0.11, "p90_shift_px": 0.4,
   "motion_coverage": 0.013, "frames_sampled": 60}
"""

import argparse
import json
import sys

import cv2
import numpy as np

ANALYSIS_LONG = 320                 # long side of downscaled analysis luma
                                    # (aspect preserved, so portrait/4:3 clips
                                    # are not anisotropically squashed)
STATIC_MEDIAN_PX = 0.75             # static iff median global shift below this
STATIC_P90_PX = 2.0                 # ... and 90th percentile below this
RING = 25                           # background ring-buffer length


class SceneAnalyzer:
    """Feed frames (BGR or gray); query static-ness, motion stats, background."""

    def __init__(self):
        self._prev = None
        self._shifts = []
        self._ring = []
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=24, detectShadows=False)
        self._fg_ratio = []
        self._fg_accum = None
        self._size = None   # (w, h), fixed from the first frame
        self._win = None

    def _to_small_gray(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self._size is None:
            h, w = gray.shape[:2]
            k = ANALYSIS_LONG / max(w, h)
            self._size = (max(2, int(round(w * k / 2)) * 2),
                          max(2, int(round(h * k / 2)) * 2))
            self._win = (np.hanning(self._size[1])[:, None] *
                         np.hanning(self._size[0])[None, :]).astype(np.float32)
        return cv2.resize(gray, self._size, interpolation=cv2.INTER_AREA)

    def feed(self, frame):
        small = self._to_small_gray(frame)
        f32 = small.astype(np.float32)
        if self._prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(self._prev, f32, self._win)
            self._shifts.append(float(np.hypot(dx, dy)))
        self._prev = f32

        fg = self._mog2.apply(small)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        self._fg_ratio.append(float((fg > 0).mean()))
        self._fg_accum = fg if self._fg_accum is None else cv2.bitwise_or(self._fg_accum, fg)

        self._ring.append(small)
        if len(self._ring) > RING:
            self._ring.pop(0)

    # ── queries ──────────────────────────────────────────────────────────
    def shift_stats(self):
        if not self._shifts:
            return {"median_shift_px": None, "p90_shift_px": None}
        a = np.asarray(self._shifts)
        return {"median_shift_px": round(float(np.median(a)), 3),
                "p90_shift_px": round(float(np.percentile(a, 90)), 3)}

    def is_static(self):
        s = self.shift_stats()
        return (s["median_shift_px"] is not None and
                s["median_shift_px"] < STATIC_MEDIAN_PX and
                s["p90_shift_px"] < STATIC_P90_PX)

    def motion_coverage(self):
        return round(float(np.mean(self._fg_ratio)), 4) if self._fg_ratio else 0.0

    def motion_boxes(self, frame_w, frame_h, min_area_frac=0.0005, reset=True):
        """Bounding boxes of accumulated motion since last reset, scaled to
        full resolution. Suitable as extra LOW-priority ROIs per chunk."""
        if self._fg_accum is None:
            return []
        contours, _ = cv2.findContours(self._fg_accum, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        sx = frame_w / self._size[0]
        sy = frame_h / self._size[1]
        boxes = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if (w * h) / (self._size[0] * self._size[1]) >= min_area_frac:
                boxes.append({"bbox": [int(x * sx), int(y * sy),
                                       int((x + w) * sx), int((y + h) * sy)],
                              "priority": "low", "class": -1})
        if reset:
            self._fg_accum = None
        return boxes

    def background(self):
        """Temporal-median background estimate (analysis resolution)."""
        if not self._ring:
            return None
        return np.median(np.stack(self._ring), axis=0).astype(np.uint8)

    def verdict(self):
        v = {"static": bool(self.is_static()),
             "motion_coverage": self.motion_coverage(),
             "frames_sampled": len(self._fg_ratio)}
        v.update(self.shift_stats())
        return v


def analyze_clip(path, sample=5, max_samples=120):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    an = SceneAnalyzer()
    idx = 0
    while len(an._fg_ratio) < max_samples:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % sample == 0:
            an.feed(frame)
        idx += 1
    cap.release()
    return an.verdict()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--sample", type=int, default=5)
    p.add_argument("--max-samples", type=int, default=120)
    p.add_argument("--json", default=None, help="also write verdict to this path")
    args = p.parse_args()
    v = analyze_clip(args.source, args.sample, args.max_samples)
    print(json.dumps(v, indent=1))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(v, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
