#!/usr/bin/env python3
"""
multicam_budget_sim.py — shared-budget simulation: even vs risk-proportional (U5).

Compares (a) even split and (b) risk-proportional split of a shared bit budget
across N virtual cameras (default: the 5 local thesis clips as risk traces).
Recognition-aware (Beye 2023) and JCAB (Zhang 2022) do cross-stream optimization;
this is a lightweight thesis-level analogue, not a re-implementation.

Usage:
    python3 multicam_budget_sim.py --budget 2000 --output multicam_results.csv
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "edge-node"))
try:
    from capture_stream import risk_score
except Exception:
    def risk_score(rois, motion, hour, scene=0.0):
        s = sum(0.30 if r.get("priority") == "high" else 0.10 for r in rois)
        s += min(motion, 1.0) * 0.25 + min(scene, 1.0) * 0.15 + min(len(rois) * 0.04, 0.15)
        if hour < 6 or hour >= 22:
            s += 0.20
        return min(s, 1.0)

# risk traces: YOLO-measured means on user clips 2026-09-16 (n=13 each, conf 0.30,
# downscaled 640x360 sampling). See evaluation/results/upgrade/realclip_results.csv.
TRACES = [
    ("cam_day_empty", 0.016),
    ("cam_day_person", 0.507),
    ("cam_night", 0.162),
    ("cam_crowd", 1.00),
    ("cam_motion", 0.227),
]


def allocate(budget, risks, policy):
    n = len(risks)
    if policy == "even":
        return [budget / n] * n
    # risk-proportional with 10% floor per cam (forensic minimum)
    floor = 0.10 * budget / n
    avail = budget - floor * n
    tot = sum(risks) or 1.0
    return [floor + avail * (r / tot) for r in risks]


def utility(kbps, risk):
    # diminishing returns: utility = risk * log(1+kbps/200), normalized
    import math
    return risk * math.log1p(kbps / 200.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=2000)
    ap.add_argument("--output", default="multicam_results.csv")
    a = ap.parse_args()
    risks = [r for _, r in TRACES]
    rows = []
    for policy in ("even", "risk_proportional"):
        allocs = allocate(a.budget, risks, policy)
        utils = [utility(k, r) for k, r in zip(allocs, risks)]
        # Jain fairness on allocation
        import numpy as np
        x = np.array(allocs)
        jain = float(x.sum() ** 2 / (len(x) * (x ** 2).sum()))
        for (cam, r), k, u in zip(TRACES, allocs, utils):
            rows.append({"policy": policy, "camera": cam, "risk": r,
                         "kbps": round(k, 1), "utility": round(u, 4),
                         "budget": a.budget, "jain": round(jain, 4),
                         "total_utility": round(float(sum(utils)), 4)})
        print(f"{policy}: total_u={sum(utils):.3f} jain={jain:.3f} " +
              ", ".join(f"{c}={k:.0f}k" for (c, _), k in zip(TRACES, allocs)))
    with open(a.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"Saved {a.output}")


if __name__ == "__main__":
    main()
