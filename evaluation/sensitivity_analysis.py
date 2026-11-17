#!/usr/bin/env python3
"""
sensitivity_analysis.py — weight/threshold grid + lambda convergence log (U4).

Addresses: hand-tuned risk weights (0.30/0.10/0.03...), thresholds 0.30/0.65,
splits 30/70,55/45,80/20, and asserted RD model. Produces CSVs for thesis
validity section instead of claiming optimality/provability (cf. JCAB bounds).

Usage:
    python3 sensitivity_analysis.py --output sensitivity_results.csv
"""
import os
import sys
import csv
import itertools
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from rate_allocator import RateAllocator, RegionOfInterest


def risk_with_weights(rois, motion, hour, scene, w):
    s = 0.0
    for r in rois:
        p = r.get("priority", "low")
        s += w["high"] if p == "high" else (w["med"] if p == "medium" else w["low"])
    s += min(motion, 1.0) * w["motion"]
    if hour < 6 or hour >= 22:
        s += w["night"]
    s += min(scene, 1.0) * w["scene"]
    s += min(len(rois) * w["density_each"], w["density_cap"])
    return min(s, 1.0)


def lambda_sweep(budget=1000, state="alert"):
    rng = np.random.default_rng(3)
    frame = (rng.random((480, 640, 3)) * 255).astype(np.uint8)
    rois = [RegionOfInterest(bbox=[100, 100, 220, 300], priority="high"),
            RegionOfInterest(bbox=[300, 200, 420, 320], priority="medium")]
    ra = RateAllocator(total_budget_kbps=budget, resolution=(640, 480))
    model = ra.build_rd_model(rois, frame, state)
    out = []
    lam = 1e-6
    while lam <= 100:
        total = sum(ra.optimal_rate(rg, lam) for rg in model["regions"])
        out.append((lam, round(float(total), 1)))
        lam *= 10
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="sensitivity_results.csv")
    a = ap.parse_args()

    base = {"high": 0.30, "med": 0.10, "low": 0.03, "motion": 0.25,
            "night": 0.20, "scene": 0.15, "density_each": 0.04, "density_cap": 0.15}
    # representative scenes: empty day, person day, crowd night
    scenes = [
        ("empty_day", [], 0.02, 14, 0.02),
        ("person_day", [{"priority": "high"}], 0.12, 14, 0.18),
        ("crowd_night", [{"priority": "high"}] * 2 + [{"priority": "medium"}], 0.3, 23, 0.3),
    ]
    grids = {
        "high": [0.20, 0.30, 0.40],
        "motion": [0.15, 0.25, 0.35],
        "night": [0.10, 0.20, 0.30],
    }
    rows = []
    for scene_name, rois, motion, hour, sc in scenes:
        base_score = risk_with_weights(rois, motion, hour, sc, base)
        for k, vals in grids.items():
            for v in vals:
                w = dict(base); w[k] = v
                s = risk_with_weights(rois, motion, hour, sc, w)
                rows.append({"scene": scene_name, "varied": k, "value": v,
                             "score": round(s, 4), "base_score": round(base_score, 4),
                             "delta": round(s - base_score, 4)})
    # threshold fragility: how many scenes flip state at 0.30/0.65
    for thr_set in [(0.30, 0.65), (0.25, 0.60), (0.35, 0.70)]:
        for scene_name, rois, motion, hour, sc in scenes:
            s = risk_with_weights(rois, motion, hour, sc, base)
            state = "critical" if s >= thr_set[1] else ("alert" if s >= thr_set[0] else "normal")
            rows.append({"scene": scene_name, "varied": f"thr_{thr_set[0]}/{thr_set[1]}",
                         "value": state, "score": round(s, 4),
                         "base_score": "", "delta": ""})
    with open(a.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "varied", "value", "score", "base_score", "delta"])
        w.writeheader(); w.writerows(rows)

    conv = lambda_sweep()
    with open("lambda_convergence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["lambda", "total_kbps"]); w.writeheader()
        for lam, tot in conv:
            w.writerow({"lambda": lam, "total_kbps": tot})
    print(f"Saved {a.output} ({len(rows)} rows) + lambda_convergence.csv")
    for lam, tot in conv:
        print(f"  lambda={lam:.0e} -> {tot} kbps")


if __name__ == "__main__":
    main()
