#!/usr/bin/env python3
"""Does the ROI coverage explain the matched-quality cut on all 14 ROI scenes?
(Two of them are filmed by moving cameras, C93; fixed_camera_reread.py repeats
this without them, C94.)

Exploratory (2026-12-16, after the new scenes' results were known). C34 found on
the eight G1 TEST scenes that the cut at matched ROI quality falls with the ROI
coverage. Here the six new scenes are added and the cut is split in two:
  * the long GOP alone (S1-longgop vs uniform), which uses no regions;
  * what the offsets add to it: 1 - R(S3) / R(S1), both rates interpolated at
    the ROI quality of uniform CRF 28 (from the two cuts vs uniform).
Spearman rank correlation with the ROI share of the frame (TEST, encoded
regions). Reads existing results only.

  python3 evaluation/coverage_explanation.py --out experiments/coverage_explanation_20261216/results.json
"""
import argparse
import csv
import json

from scipy.stats import spearmanr

G1 = "experiments/g1_calibration_20261117"
LONGGOP = "experiments/baselines_20261207/g1_verdict.csv"   # S1-longgop on the eight scenes (C60)
NEW = "experiments/new_scenes_20261211/run"
ARMS = {"balanced": "S3[qh-0.05,qbg0.05]", "aggressive": "S3[qh-0.05,qbg0.15]"}


def cuts(path, arm):
    return {r["scene"]: float(r["bitrate_cut_interp_pct"]) for r in csv.DictReader(open(path))
            if r["arm"] == arm and r["bitrate_cut_interp_pct"] not in ("", "None")}


def rho(cov, val, scenes):
    r = spearmanr([cov[s] for s in scenes], [val[s] for s in scenes])
    return {"n": len(scenes), "rho": round(float(r.statistic), 2), "p": round(float(r.pvalue), 4)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cov = {}
    for d in (G1, NEW):
        for s, c in json.load(open(f"{d}/g1_map_ci.json"))["scene_coverage"].items():
            cov[s] = c["roi_area_pct"]
    gop = {**cuts(LONGGOP, "S1-longgop"), **cuts(f"{NEW}/g1_verdict.csv", "S1-longgop")}
    old, new = sorted(cuts(LONGGOP, "S1-longgop")), sorted(cuts(f"{NEW}/g1_verdict.csv", "S1-longgop"))
    res = {"note": "exploratory; matched quality = ROI-PSNR of uniform CRF 28, interpolated",
           "roi_area_pct": cov, "longgop_cut_pct": gop,
           "longgop_cut_vs_coverage": {"8": rho(cov, gop, old), "6_new": rho(cov, gop, new), "14": rho(cov, gop, old + new)}}
    for name, arm in ARMS.items():
        cut = {**cuts(f"{G1}/g1_verdict.csv", arm), **cuts(f"{NEW}/g1_verdict.csv", arm)}
        add = {s: round(100 * (1 - (1 - cut[s] / 100) / (1 - gop[s] / 100)), 2) for s in cut}
        res[name] = {"cut_pct": cut, "offsets_add_pct": add,
                     "cut_vs_coverage": {"8": rho(cov, cut, old), "6_new": rho(cov, cut, new), "14": rho(cov, cut, old + new)},
                     "offsets_vs_coverage": {"8": rho(cov, add, old), "6_new": rho(cov, add, new), "14": rho(cov, add, old + new)},
                     "cut_ge40": {s: cov[s] for s in sorted(cut, key=cov.get) if cut[s] >= 40}}
    json.dump(res, open(a.out, "w"), indent=1)
    print("long GOP alone vs coverage:", res["longgop_cut_vs_coverage"], "range", min(gop.values()), max(gop.values()))
    for name in ARMS:
        r = res[name]; print(name, "| cut:", r["cut_vs_coverage"], "\n   | offsets add:", r["offsets_vs_coverage"], "\n   | >= 40 %:", r["cut_ge40"])


if __name__ == "__main__":
    main()
