#!/usr/bin/env python3
"""Equivalence test for RateAllocator.build_rd_model (2026-11-27 refactor).

The refactor computes each ROI's complexity and the budget normaliser once
instead of inside the per-ROI loop (O(n^2) -> O(n) crop statistics; found
by the task 2.6 live check, where a crowd cost ~0.6 s/frame). The output
must be bit-identical, because the allocator also feeds evaluated methods
(phase4_sota.py, the G1 S5-allocator arm). `_reference_build_rd_model` is
a verbatim copy of the pre-refactor method (git 8e4b5a6), kept frozen here.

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
        old = _reference_build_rd_model(ra, rois, frame, state)
        assert new == old, f"case {k}: models differ"


def test_allocate_bit_identical():
    rng = np.random.default_rng(1)
    for k in range(100):
        frame, rois, res = _random_case(rng, n_max=30)
        state = str(rng.choice(list(STATE_BUDGET_RATIO)))
        ra = RateAllocator(total_budget_kbps=2000, fps=15, resolution=res)
        new = ra.allocate(rois, frame, state)
        ref = RateAllocator(total_budget_kbps=2000, fps=15, resolution=res)
        ref.build_rd_model = lambda r, f, s, _ra=ref: _reference_build_rd_model(_ra, r, f, s)
        old = ref.allocate(rois, frame, state)
        assert new == old, f"case {k}: allocations differ"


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
    t0 = time.perf_counter()
    _reference_build_rd_model(ra, rois, frame, "critical")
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
