#!/usr/bin/env python3
"""
Bandwidth test of the held still areas: the read that
experiments/still_hold_20261217/PROTOCOL.md fixes.

For each of the 14 scenes the size of an arm is compared with that of a reference at the
same quality of the objects: ROI-PSNR inside the real detection boxes, at the value that
uniform encoding has at CRF 28; log-rate interpolation between the two ladder points
around it, as in g1_calibration.g1_verdict. Printed and written per arm: the mean over
the scenes with a 95 % bootstrap interval, per scene, for both groups apart, without the
two scenes whose camera moves, against uniform and against uniform with the long
key-frame interval; the quality of the background at that point; the detection loss,
when the map stage has run. Encodes nothing.

  python3 evaluation/hold_report.py --out experiments/still_hold_20261217
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from stats_report import summary

UNIFORM, LONG = "A0-uniform", "L-gop[g600]"
NODE, OFFSETS = "H-hold[qh0,qbg0,g600]", "H-hold[qh-0.05,qbg0.05,g600]"
ARMS = (NODE, OFFSETS, LONG, "S1-longgop", "S3[qh-0.05,qbg0.05]", "S3[qh-0.05,qbg0.15]")
MOVING = {"day_person", "night"}             # camera moves (C93)


def rows(path):
    return [r for r in map(json.loads, path.read_text().splitlines()) if "error" not in r]


def at(points, q, metric):
    """An arm's rate (log) or quality where its ROI-PSNR is q; None outside its ladder."""
    c = sorted((r["roi_psnr"], r[metric]) for r in points if r["roi_psnr"] != "")
    for (q0, v0), (q1, v1) in zip(c, c[1:]):
        if q0 <= q <= q1 and q1 > q0:
            if metric == "kbps":
                v0, v1 = np.log(v0), np.log(v1)
            v = v0 + (q - q0) / (q1 - q0) * (v1 - v0)
            return float(np.exp(v)) if metric == "kbps" else float(v)
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    per, groups = {}, {}
    for g in ("g1", "new"):
        data = rows(a.out / g / "rows_test.jsonl")
        groups[g] = sorted({r["scene"] for r in data})
        for sc in groups[g]:
            of = lambda arm: [r for r in data if r["scene"] == sc and r["arm"] == arm]
            ref = next(r for r in of(UNIFORM) if r["crf"] == 28)
            q = ref["roi_psnr"]
            per[sc] = {"uniform_kbps": ref["kbps"]}
            long_rate = at(of(LONG), q, "kbps")
            for arm in ARMS:
                rate = at(of(arm), q, "kbps")
                if rate is None:
                    continue
                per[sc][arm] = {
                    "kbps": round(rate, 1), "cut": round(100 * (1 - rate / ref["kbps"]), 2),
                    "cut_vs_long_gop": None if long_rate is None else round(100 * (1 - rate / long_rate), 2),
                    "background_db": round(at(of(arm), q, "bg_psnr") - ref["bg_psnr"], 2),
                    "picture_db": round(at(of(arm), q, "psnr") - ref["psnr"], 2)}
        verdict = a.out / g / "g1_verdict.csv"
        if verdict.exists():
            for r in csv.DictReader(open(verdict)):
                if r["arm"] in ARMS and r.get("map_drop_pts"):
                    per[r["scene"]][r["arm"]].update(map_drop_pts=float(r["map_drop_pts"]),
                                                     cut_at_map_point=float(r["bitrate_cut_pct"]))
    sets = {"all 14": groups["g1"] + groups["new"], "8 G1": groups["g1"], "6 new": groups["new"]}
    sets["12 fixed"] = [s for s in sets["all 14"] if s not in MOVING]
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for name, scenes in sets.items():
            s = {}
            for m in ("cut", "cut_vs_long_gop", "background_db", "picture_db", "map_drop_pts"):
                v = [per[x][arm][m] for x in scenes if per[x].get(arm, {}).get(m) is not None]
                if v:
                    s[m] = {"n": len(v), **summary(v), "min": min(v), "max": max(v)}
            v = [per[x][arm]["cut"] for x in scenes if arm in per[x]]
            result[arm][name] = {**s, "scenes_cut_ge40": sum(c >= 40 for c in v), "scenes": len(v)}
    (a.out / "report.json").write_text(json.dumps({"per_scene": per, "groups": groups, "arms": result}, indent=1))
    for arm in ARMS:
        for name in sets:
            r = result[arm][name]
            line = "  ".join(f"{m} {r[m]['mean']:.2f} [{r[m]['ci95_boot'][0]:.1f}, {r[m]['ci95_boot'][1]:.1f}] n={r[m]['n']}"
                             if "ci95_boot" in r[m] else f"{m} {r[m]['mean']} n={r[m]['n']}"
                             for m in r if isinstance(r[m], dict))
            print(f"{arm:32s} {name:9s} >=40: {r['scenes_cut_ge40']}/{r['scenes']}  {line}")
    for sc in sets["all 14"]:
        print(f"{sc:14s}", "  ".join(f"{per[sc][arm]['cut']:6.1f}" if arm in per[sc] else "     -" for arm in ARMS))


if __name__ == "__main__":
    main()
