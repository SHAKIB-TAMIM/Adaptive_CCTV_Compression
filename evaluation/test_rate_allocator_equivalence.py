#!/usr/bin/env python3
"""Equivalence test for RateAllocator.build_rd_model (2026-11-27 refactor).

The refactor computes each ROI's complexity and the budget normaliser once
instead of inside the per-ROI loop (O(n^2) -> O(n) crop statistics; found
by the task 2.6 live check, where a crowd cost ~0.6 s/frame). The output
must be bit-identical, because the allocator also feeds evaluated methods
(phase4_sota.py, the G1 S5-allocator arm). `_reference_build_rd_model` is
a verbatim copy of the pre-refactor method (git 8e4b5a6), kept frozen here.

2026-12-07: compute_region_complexity got an exact uint8 fast path (channel
sum in uint16, then / 3). `_reference_complexity` is a frozen copy of the
method before that change; the reference allocators below use it, so the
end-to-end comparisons cover both refactors.

Run: python3 evaluation/test_rate_allocator_equivalence.py   (no pytest needed)
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rate_allocator import (  # noqa: E402
    PRIORITY_WEIGHTS, STATE_BUDGET_RATIO, RateAllocator, RegionOfInterest)
from typing import Dict, List  # noqa: E402,F401  (used by the frozen copy)


# ---- frozen copy of the pre-refactor method (do not edit) -------------------
def _reference_build_rd_model(
    self,
    rois: List[RegionOfInterest],
    frame: np.ndarray,
    risk_state: str,
) -> Dict:
    """
    Build the Rate-Distortion model for all regions.

    D_i(R_i) = α_i · β_i · exp(-γ_i · R_i) + δ_i

    Returns model parameters per region.
    """
    budget_ratio = STATE_BUDGET_RATIO.get(risk_state, STATE_BUDGET_RATIO["normal"])
    roi_budget = self.total_budget * budget_ratio["roi_fraction"]
    bg_budget = self.total_budget * budget_ratio["bg_fraction"]

    # Sort ROIs by priority (high first)
    priority_order = {"high": 0, "medium": 1, "low": 2}
    sorted_rois = sorted(
        rois, key=lambda r: priority_order.get(r.priority, 2)
    )

    regions = []

    # Background region
    bg_complexity = 0.3  # background is low-complexity by design
    bg_weight = 0.2  # low semantic importance
    bg_min = self.min_bg_kbps
    regions.append({
        "id": "bg",
        "alpha": bg_weight,
        "beta": bg_complexity,
        "min_kbps": bg_min,
        "max_kbps": bg_budget,
        "budget_kbps": bg_budget,
    })

    # ROI regions
    for i, roi in enumerate(sorted_rois):
        complexity = self.compute_region_complexity(frame, roi.bbox)
        alpha = PRIORITY_WEIGHTS.get(roi.priority, 0.1)

        # Boost weight for tracked individuals (temporal consistency)
        if roi.track_id is not None:
            alpha *= 1.3

        roi_area = max(1, (roi.bbox[2] - roi.bbox[0]) * (roi.bbox[3] - roi.bbox[1]))
        frame_area = self.res_w * self.res_h
        area_fraction = roi_area / frame_area

        # Allocate proportional to importance × complexity × area
        importance = alpha * complexity * (0.5 + 0.5 * area_fraction)
        per_roi_budget = roi_budget * importance / max(
            sum(
                PRIORITY_WEIGHTS.get(r.priority, 0.1)
                * self.compute_region_complexity(frame, r.bbox)
                * (0.5 + 0.5 * ((r.bbox[2]-r.bbox[0])*(r.bbox[3]-r.bbox[1]))/frame_area)
                for r in sorted_rois
            ),
            1e-6,
        )
        per_roi_budget = max(self.min_roi_kbps, min(per_roi_budget, roi_budget * 0.6))

        regions.append({
            "id": i,
            "alpha": alpha,
            "beta": complexity,
            "min_kbps": self.min_roi_kbps,
            "max_kbps": roi_budget,
            "budget_kbps": per_roi_budget,
            "bbox": roi.bbox,
            "priority": roi.priority,
            "track_id": roi.track_id,
        })

    return {
        "regions": regions,
        "roi_budget": roi_budget,
        "bg_budget": bg_budget,
    }


# ------------------------------------------------------------------------------


# ---- frozen copy of compute_region_complexity before 2026-12-07 (do not edit)
def _reference_complexity(self, frame, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, min(x1, frame.shape[1] - 1))
    y1 = max(0, min(y1, frame.shape[0] - 1))
    x2 = max(x1 + 1, min(x2, frame.shape[1]))
    y2 = max(y1 + 1, min(y2, frame.shape[0]))

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.3

    gray = np.mean(crop, axis=2) if len(crop.shape) == 3 else crop.astype(float)
    variance = float(np.var(gray))
    # Normalize: low variance → 0.1, high variance → 1.0
    normalized = 0.1 + 0.9 * min(variance / 2000.0, 1.0)
    return normalized
# ------------------------------------------------------------------------------


def _reference_allocator(**kw):
    """An allocator running both frozen methods."""
    ref = RateAllocator(**kw)
    ref.compute_region_complexity = lambda f, b, _ra=ref: _reference_complexity(_ra, f, b)
    ref.build_rd_model = lambda r, f, s, _ra=ref: _reference_build_rd_model(_ra, r, f, s)
    return ref


def _random_case(rng, n_max=40):
    h, w = int(rng.integers(120, 721)), int(rng.integers(160, 1281))
    frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    rois = []
    for _ in range(int(rng.integers(0, n_max + 1))):
        x1, y1 = int(rng.integers(-50, w + 20)), int(rng.integers(-50, h + 20))
        bw, bh = int(rng.integers(0, w // 2 + 2)), int(rng.integers(0, h // 2 + 2))
        rois.append(RegionOfInterest(
            bbox=[x1, y1, x1 + bw, y1 + bh],          # incl. empty/out-of-frame boxes
            priority=str(rng.choice(["high", "medium", "low", "unknown"])),
            track_id=None if rng.random() < 0.5 else int(rng.integers(0, 99))))
    return frame, rois, (w, h)


def test_build_rd_model_bit_identical():
    rng = np.random.default_rng(0)
    for k in range(300):
        frame, rois, res = _random_case(rng)
        ra = RateAllocator(total_budget_kbps=float(rng.choice([20, 600, 2000])), fps=15,
                           resolution=res)
        state = str(rng.choice(list(STATE_BUDGET_RATIO)))
        new = ra.build_rd_model(rois, frame, state)
        ref = _reference_allocator(total_budget_kbps=ra.total_budget, fps=15, resolution=res)
        old = ref.build_rd_model(rois, frame, state)
        assert new == old, f"case {k}: models differ"


def test_allocate_bit_identical():
    rng = np.random.default_rng(1)
    for k in range(100):
        frame, rois, res = _random_case(rng, n_max=30)
        state = str(rng.choice(list(STATE_BUDGET_RATIO)))
        ra = RateAllocator(total_budget_kbps=2000, fps=15, resolution=res)
        new = ra.allocate(rois, frame, state)
        ref = _reference_allocator(total_budget_kbps=2000, fps=15, resolution=res)
        old = ref.allocate(rois, frame, state)
        assert new == old, f"case {k}: allocations differ"


def test_complexity_bit_identical():
    """The uint8 fast path against the frozen method: random boxes on random
    frames (incl. empty, 1-pixel and out-of-frame boxes), plus the dtypes and
    layouts that take the fallback (grey, BGRA, float, non-contiguous)."""
    rng = np.random.default_rng(3)
    ra = RateAllocator()
    frames = [rng.integers(0, 256, (int(rng.integers(1, 400)), int(rng.integers(1, 600)), 3),
                           dtype=np.uint8) for _ in range(40)]
    frames += [np.full((50, 60, 3), v, np.uint8) for v in (0, 255)]
    big = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    frames += [big, big[::2, ::3], np.asfortranarray(big[:300, :400]),
               rng.integers(0, 256, (90, 120), dtype=np.uint8),
               rng.integers(0, 256, (90, 120, 4), dtype=np.uint8),
               rng.random((90, 120, 3)).astype(np.float32) * 255,
               rng.random((90, 120, 3)) * 255]
    n = 0
    for f in frames:
        h, w = f.shape[:2]
        for _ in range(60):
            x1, y1 = int(rng.integers(-20, w + 5)), int(rng.integers(-20, h + 5))
            b = [x1, y1, x1 + int(rng.integers(0, w + 2)), y1 + int(rng.integers(0, h + 2))]
            new, old = ra.compute_region_complexity(f, b), _reference_complexity(ra, f, b)
            assert new == old, f"{f.shape} {f.dtype} {b}: {new!r} != {old!r}"
            n += 1
    assert n == 60 * len(frames)
    # speed on a crowded 1080p frame: 16 person-sized boxes of 300 x 500 px
    boxes = [[110 * i, 200 + 20 * (i % 4), 110 * i + 300, 700 + 20 * (i % 4)] for i in range(16)]
    t = {}
    for name, fn in (("frozen", lambda b: _reference_complexity(ra, big, b)),
                     ("new", lambda b: ra.compute_region_complexity(big, b))):
        t0 = time.perf_counter()
        for _ in range(5):
            for b in boxes:
                fn(b)
        t[name] = (time.perf_counter() - t0) / 5
    print(f"    16 boxes of 300x500 px on 1080p: {t['frozen'] * 1e3:.1f} ms -> "
          f"{t['new'] * 1e3:.1f} ms per frame ({t['frozen'] / t['new']:.1f}x)")


def test_crowd_is_linear_not_quadratic():
    rng = np.random.default_rng(2)
    frame = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    rois = [RegionOfInterest(bbox=[40 * i, 100, 40 * i + 90, 300], priority="high")
            for i in range(25)]
    ra = RateAllocator(total_budget_kbps=2000, fps=15, resolution=(1280, 720))
    calls = {"n": 0}
    orig = ra.compute_region_complexity

    def counting(f, b):
        calls["n"] += 1
        return orig(f, b)

    ra.compute_region_complexity = counting
    t0 = time.perf_counter()
    ra.build_rd_model(rois, frame, "critical")
    t_new = time.perf_counter() - t0
    assert calls["n"] == 25, calls          # was 25 + 25*25 = 650
    ref = _reference_allocator(total_budget_kbps=2000, fps=15, resolution=(1280, 720))
    t0 = time.perf_counter()
    ref.build_rd_model(rois, frame, "critical")
    t_old = time.perf_counter() - t0
    print(f"    25-person crowd: {t_old * 1e3:.1f} ms -> {t_new * 1e3:.1f} ms per frame")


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
