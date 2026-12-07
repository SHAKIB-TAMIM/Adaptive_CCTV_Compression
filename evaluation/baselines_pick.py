#!/usr/bin/env python3
"""
Baselines B / C (tasks 3.6 / 3.7): pick each baseline's offsets on DEV by the
rule fixed in experiments/baselines_20261207/PREREGISTRATION.md, and print
the TEST arm list for g1_calibration.py --stage test --arms.

Rule (the one that chose S3's G1-primary): within each family, among arms
whose ROI BD-rate vs A0-uniform is valid on all 8 DEV scenes, take the
lowest mean ROI BD-rate. If no arm is valid on all 8, take the most valid
scenes, then the lowest mean. C-center runs on TEST at C-zone's offsets.

Usage:
  python3 evaluation/baselines_pick.py --out experiments/baselines_20261207
"""

import argparse
import json
from pathlib import Path

FAMILIES = ("B-det", "C-zone")
FIXED_TEST = ["A0-uniform", "S1-longgop", "S3[qh-0.05,qbg0.15]", "S3[qh-0.05,qbg0.05]"]


def pick(summary, family):
    cand = [(arm, v["roi_psnr"]) for arm, v in summary.items() if arm.startswith(family + "[")]
    if not cand:
        raise SystemExit(f"no {family} arms in the DEV summary")
    n_max = max(r["n_valid"] for _, r in cand)
    ok = [(arm, r) for arm, r in cand if r["n_valid"] == n_max and r["mean"] is not None]
    arm, r = min(ok, key=lambda x: x[1]["mean"])
    return arm, {"roi_bd_mean": r["mean"], "n_valid": r["n_valid"], "all_valid": n_max == 8,
                 "candidates": {a: [x["mean"], x["n_valid"]] for a, x in sorted(cand)}}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    summary = json.loads((out / "summary_dev.json").read_text())
    chosen = {f: pick(summary, f) for f in FAMILIES}
    c_zone = chosen["C-zone"][0]
    arms = FIXED_TEST + [chosen["B-det"][0], c_zone, c_zone.replace("C-zone", "C-center")]
    (out / "chosen.json").write_text(json.dumps(
        {"rule": "lowest mean DEV ROI BD-rate vs A0 among arms valid on the most (ideally all 8) "
                 "scenes; C-center uses C-zone's offsets",
         "chosen": {f: {"arm": c[0], **c[1]} for f, c in chosen.items()},
         "test_arms": arms}, indent=1))
    print(";".join(arms))


if __name__ == "__main__":
    main()
