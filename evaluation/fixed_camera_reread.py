#!/usr/bin/env python3
"""
The ROI-coding results on the fixed-camera scenes only (claim C94).

Two of the eight G1 scenes are not from fixed cameras (C93,
camera_motion_check.py), although the gate, the paper and the thesis called
all eight static. This script re-reads the existing results without them. It
encodes nothing and changes no verdict; the pre-registered analysis on all
eight scenes stays as it was run. For the scene sets

    8  = the G1 scenes, as reported          6 fixed  = without the moving two
    14 = with the six scenes added later    12 fixed  = the same without them

it recomputes the BD-rate statistics (C47, C59, C60, C69, C70, C86), the
matched-quality cuts and gate passes (C33, C85), the coverage correlations
(C34, C88), the detection losses (C35, C76, C87), the objects outside the
regions (C37, C70) and, on the DEV segments, what the written selection rules
would have chosen from the fixed scenes alone. The columns for 8 and 14 scenes
are checked against the published files before anything is written.

  python3 evaluation/fixed_camera_reread.py \
      --motion experiments/camera_motion_20261216/results.json \
      --out experiments/fixed_camera_20261216
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.stats import spearmanr

from stats_report import METRICS, load, summary

ROOT = Path(__file__).resolve().parent.parent
E = ROOT / "experiments"
G1, BASE, SMART = E / "g1_calibration_20261117", E / "baselines_20261207", E / "smartcodec_20261208"
X264, NEW = E / "codec_matrix_x264_20261207", E / "new_scenes_20261211" / "run"
BAL, AGG, GOP = "S3[qh-0.05,qbg0.05]", "S3[qh-0.05,qbg0.15]", "S1-longgop"
B, ZONE, CENTER = "B-det[q-0.1]", "C-zone[qh-0.1,qbg0.05]", "C-center[qh-0.1,qbg0.05]"
MOTION, ALLOC = "M-motion[v64,qh-0.05,qbg0.0]", "S5-allocator[qbg0.05]"
COMPOSITE = "S4-composite"
PAIRS = [(BAL, AGG), (BAL, B), (BAL, ZONE), (BAL, CENTER), (BAL, MOTION), (BAL, ALLOC)]


def subset(data, scenes):
    return {k: {s: v for s, v in d.items() if s in scenes} for k, d in data.items()}


def bd(data, scenes):
    """Mean, CI and Wilcoxon per arm and metric, as stats_report.py."""
    d = subset(data, scenes)
    out = {}
    for arm in sorted({k[0] for k in d}):
        out[arm] = {m: summary(list(d.get((arm, m), {}).values())) for m in METRICS}
    return out


def paired(data, scenes):
    d = subset(data, scenes)
    out = {}
    for x, y in PAIRS:
        r = {}
        for m in METRICS:
            dx, dy = d.get((x, m), {}), d.get((y, m), {})
            common = sorted(set(dx) & set(dy))
            if len(common) < 2:
                continue
            v = np.array([dx[s] - dy[s] for s in common])
            r[m] = {"n": len(v), "mean_diff": round(float(v.mean()), 2),
                    "wilcoxon_p": round(float(stats.wilcoxon(v, method="exact").pvalue), 4),
                    "n_first_lower": int((v < 0).sum())}
        if r:
            out[f"{x} - {y}"] = r
    return out


def verdicts(*dirs):
    """{arm: {scene: (interpolated cut, G1 pass)}}"""
    out = {}
    for d in dirs:
        for r in csv.DictReader(open(d / "g1_verdict.csv")):
            c = r["bitrate_cut_interp_pct"]
            out.setdefault(r["arm"], {})[r["scene"]] = (
                float(c) if c not in ("", "None") else None, r["g1_scene_pass"] == "True")
    return out


def cut_stats(ver, scenes):
    out = {}
    for arm, per in ver.items():
        c = [per[s][0] for s in scenes if s in per and per[s][0] is not None]
        if c:
            out[arm] = {"n": len(c), "mean_cut": round(float(np.mean(c)), 2),
                        "n_ge40": sum(x >= 40 for x in c),
                        "g1_passes": sum(per[s][1] for s in scenes if s in per)}
    return out


def rho(x, y, scenes):
    r = spearmanr([x[s] for s in scenes], [y[s] for s in scenes])
    return {"n": len(scenes), "rho": round(float(r.statistic), 2), "p": round(float(r.pvalue), 4)}


def losses(path, scenes):
    """Scenes whose detection loss has a 95 % CI above 1 point / above 0."""
    out = {}
    for r in csv.DictReader(open(path)):
        if r["scene"] not in scenes:
            continue
        a = out.setdefault(r["arm"], {"n": 0, "pooled_gt1": [], "map_gt1": [],
                                      "pooled_gt0": [], "map_gt0": []})
        a["n"] += 1
        for key, col in (("pooled", "pooled_drop_ci95"), ("map", "map_drop_ci95")):
            if not r[col] or r[col] == "None":
                continue
            lo = json.loads(r[col])[0]
            if lo > 1:
                a[f"{key}_gt1"].append(r["scene"])
            if lo > 0:
                a[f"{key}_gt0"].append(r["scene"])
    return out


def pick(data, family, scenes):
    """baselines_pick.py's rule: lowest mean ROI BD-rate among the arms valid on most scenes."""
    cand = {}
    for (arm, m), per in data.items():
        if m == "roi_psnr" and arm.startswith(family + "["):
            v = [x for s, x in per.items() if s in scenes]
            cand[arm] = (len(v), round(float(np.mean(v)), 2) if v else None)
    top = max(n for n, _ in cand.values())
    return min((a for a, (n, _) in cand.items() if n == top), key=lambda a: cand[a][1]), cand


def balanced_pick(data, scenes):
    """The balanced candidate: lowest mean ROI BD-rate among the arms whose mean
    full-frame BD-rate is below uniform's (PREREGISTRATION.md: better on both)."""
    ok = {}
    for (arm, m), per in data.items():
        if m != "roi_psnr" or not arm.startswith("S3["):
            continue
        roi = [x for s, x in per.items() if s in scenes]
        full = [x for s, x in data[(arm, "psnr")].items() if s in scenes]
        if len(roi) == len(scenes) and np.mean(full) < 0:
            ok[arm] = (round(float(np.mean(roi)), 2), round(float(np.mean(full)), 2))
    return min(ok, key=lambda a: ok[a][0]), ok


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motion", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cam = json.loads(Path(a.motion).read_text())["scenes"]
    old = sorted(s for s, v in cam.items() if v["group"] == "original")
    new = sorted(s for s, v in cam.items() if v["group"] == "new")
    fixed = {s for s, v in cam.items() if v["dev"]["fixed"] and v["test"]["fixed"]}
    sets = {"8": old, "6 fixed": [s for s in old if s in fixed],
            "14": old + new, "12 fixed": [s for s in old + new if s in fixed]}
    moving = [s for s in old + new if s not in fixed]
    assert len(old) == 8 and len(new) == 6 and all(s in fixed for s in new), moving

    res = {"sets": sets, "moving": moving}

    # BD-rates. The eight-scene table of the smart-codec run holds every arm but the allocator
    # and the composite archive (its rows were linked from the G1 and baseline runs).
    a0, _ = load(SMART / "bd_test.csv")
    g1, _ = load(G1 / "bd_test.csv")
    a0.update({k: v for k, v in g1.items() if k[0] in (ALLOC, COMPOSITE)})
    s1, _ = load(SMART / "bd_test_vs_S1.csv")
    p0, _ = load(NEW / "bd_pooled14.csv")
    p1, _ = load(NEW / "bd_pooled14_vs_S1.csv")
    x0, _ = load(X264 / "bd_test.csv")
    x1, _ = load(X264 / "bd_test_vs_S1.csv")
    for name, scenes in sets.items():
        big = name in ("14", "12 fixed")
        res[name] = {"bd_vs_uniform": bd(p0 if big else a0, scenes),
                     "bd_vs_longgop": bd(p1 if big else s1, scenes),
                     "pairs_vs_uniform": paired(p0 if big else a0, scenes)}
        if not big:
            res[name]["x264_vs_uniform"] = bd(x0, scenes)
            res[name]["x264_vs_longgop"] = bd(x1, scenes)

    # Matched-quality cut, gate passes, coverage.
    ver = verdicts(G1, SMART)
    for arm, per in verdicts(NEW).items():
        ver.setdefault(arm, {}).update(per)
    cov = {}
    for d in (G1, NEW):
        for s, c in json.loads((d / "g1_map_ci.json").read_text())["scene_coverage"].items():
            cov[s] = c
    area = {s: c["roi_area_pct"] for s, c in cov.items()}
    gop = {s: ver[GOP][s][0] for s in area}
    for name, scenes in sets.items():
        r = res[name]
        r["matched_cut"] = cut_stats(ver, scenes)
        r["longgop_cut_range"] = [min(gop[s] for s in scenes), max(gop[s] for s in scenes)]
        r["coverage_rho"] = {"longgop": rho(area, gop, scenes)}
        for tag, arm in (("balanced", BAL), ("aggressive", AGG)):
            cut = {s: ver[arm][s][0] for s in scenes}
            add = {s: 100 * (1 - (1 - cut[s] / 100) / (1 - gop[s] / 100)) for s in scenes}
            r["coverage_rho"][f"{tag}_cut"] = rho(area, cut, scenes)
            r["coverage_rho"][f"{tag}_offsets_add"] = rho(area, add, scenes)
            r[f"{tag}_ge40"] = {s: area[s] for s in sorted(scenes, key=area.get) if cut[s] >= 40}
    res["scene_coverage"] = cov
    res["per_scene_cut"] = {arm: {s: ver[arm][s][0] for s in ver[arm]} for arm in (BAL, AGG, GOP)}

    # Detection losses on the original scenes (20 and 100 frames).
    for name in ("8", "6 fixed"):
        res[name]["detection_loss_20f"] = {**losses(G1 / "g1_map_ci.csv", sets[name]),
                                           **losses(SMART / "g1_map_ci.csv", sets[name])}
        res[name]["detection_loss_100f"] = losses(E / "g1_map100_20261207" / "g1_map_ci.csv",
                                                  sets[name])

    # What the written DEV rules would have chosen from the fixed scenes alone.
    dev = {}
    for d in (G1, BASE, SMART):
        dev.update(load(d / "bd_dev.csv")[0])
    for name in ("8", "6 fixed"):
        res[name]["dev_picks"] = {f: {"arm": pick(dev, f, sets[name])[0],
                                      "candidates": pick(dev, f, sets[name])[1]}
                                  for f in ("S3", "B-det", "C-zone", "M-motion")}
        arm, ok = balanced_pick(dev, sets[name])
        res[name]["dev_picks"]["S3 balanced"] = {"arm": arm, "better_on_both": ok}

    # The reported sets must reproduce the published numbers.
    def same(x, y, what):
        assert abs(x - y) < 0.006, (what, x, y)
    for f, key, n in (("stats_test.json", "bd_vs_uniform", "8"),
                      ("stats_test_vs_S1.json", "bd_vs_longgop", "8")):
        for arm, ms in json.loads((SMART / f).read_text())["arms"].items():
            for m, v in ms.items():
                if v["n"]:
                    same(v["mean"], res[n][key][arm][m]["mean"], (f, arm, m))
                    same(v["wilcoxon_p"], res[n][key][arm][m]["wilcoxon_p"], (f, arm, m, "p"))
    for f, key in (("stats_pooled14.json", "bd_vs_uniform"), ("stats_pooled14_vs_S1.json", "bd_vs_longgop")):
        for arm, ms in json.loads((NEW / f).read_text())["arms"].items():
            for m, v in ms.items():
                if v["n"]:
                    same(v["mean"], res["14"][key][arm][m]["mean"], (f, arm, m))
                    same(v["ci95_boot"][0], res["14"][key][arm][m]["ci95_boot"][0], (f, arm, m, "ci"))
    for f, key in (("stats_vs_A0.json", "x264_vs_uniform"), ("stats_vs_S1.json", "x264_vs_longgop")):
        for arm, ms in json.loads((X264 / f).read_text())["arms"].items():
            for m, v in ms.items():
                if v["n"]:
                    same(v["mean"], res["8"][key][arm][m]["mean"], (f, arm, m))
    same(res["8"]["matched_cut"][BAL]["mean_cut"], 32.88, "C33 balanced cut")
    same(res["8"]["coverage_rho"]["balanced_cut"]["rho"], -0.71, "C34")
    same(res["14"]["coverage_rho"]["balanced_cut"]["rho"], -0.49, "C88")
    same(res["14"]["coverage_rho"]["balanced_offsets_add"]["rho"], -0.73, "C88")
    for fam, d in (("B-det", BASE), ("C-zone", BASE), ("M-motion", SMART)):
        assert json.loads((d / "chosen.json").read_text())["chosen"][fam]["arm"] == \
            res["8"]["dev_picks"][fam]["arm"], fam
    assert res["8"]["dev_picks"]["S3"]["arm"] == AGG and res["8"]["dev_picks"]["S3 balanced"]["arm"] == BAL
    res["check"] = "8- and 14-scene columns reproduce C33, C34, C47, C59, C60, C69, C70, C86, C88"

    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("moving:", moving, "|", res["check"])
    names = list(sets)
    print("\nBD-rate vs uniform, mean [95 % CI] p")
    for arm in (BAL, AGG, GOP, B, ZONE, CENTER, MOTION, ALLOC, COMPOSITE):
        for m in METRICS:
            row = []
            for n in names:
                v = res[n]["bd_vs_uniform"].get(arm, {}).get(m)
                row.append(f"{v['mean']:8.2f} {v.get('ci95_boot')} p={v.get('wilcoxon_p')} "
                           f"{v.get('n_negative')}/{v['n']}" if v and v["n"] else "-")
            print(f"{arm:30s} {m:9s} | " + " | ".join(row))
    print("\nBD-rate vs the long GOP")
    for arm in (BAL, AGG, B, ZONE, MOTION):
        for m in METRICS:
            row = []
            for n in names:
                v = res[n]["bd_vs_longgop"].get(arm, {}).get(m)
                row.append(f"{v['mean']:8.2f} {v.get('ci95_boot')} p={v.get('wilcoxon_p')} "
                           f"{v.get('n_negative')}/{v['n']}" if v and v["n"] else "-")
            print(f"{arm:30s} {m:9s} | " + " | ".join(row))
    print("\npairs (first - second, vs uniform)")
    for x, y in PAIRS:
        for m in METRICS:
            row = []
            for n in names:
                v = res[n]["pairs_vs_uniform"].get(f"{x} - {y}", {}).get(m)
                row.append(f"{v['mean_diff']:8.2f} p={v['wilcoxon_p']} {v['n_first_lower']}/{v['n']}" if v else "-")
            print(f"{x} - {y:28s} {m:9s} | " + " | ".join(row))
    print("\nmatched cut: mean, scenes >= 40 %, G1 passes")
    for arm in (BAL, AGG, GOP, B, ZONE, CENTER, MOTION):
        print(f"{arm:30s} | " + " | ".join(str(res[n]["matched_cut"].get(arm)) for n in names))
    print("\ncoverage")
    for n in names:
        print(n, res[n]["longgop_cut_range"], json.dumps(res[n]["coverage_rho"]))
        print("   >= 40 %: balanced", res[n]["balanced_ge40"], "| aggressive", res[n]["aggressive_ge40"])
    print("\nx264 (8 / 6 fixed)")
    for key in ("x264_vs_uniform", "x264_vs_longgop"):
        for arm in res["8"][key]:
            for m in METRICS:
                row = []
                for n in ("8", "6 fixed"):
                    v = res[n][key][arm][m]
                    row.append(f"{v['mean']} {v.get('ci95_boot')} p={v.get('wilcoxon_p')} {v.get('n_negative')}/{v['n']}")
                print(f"{key} {arm:24s} {m:9s} | " + " | ".join(row))
    print("\nDEV picks")
    for n in ("8", "6 fixed"):
        for f, v in res[n]["dev_picks"].items():
            print(n, f, v["arm"], json.dumps(v.get("candidates", v.get("better_on_both"))))
    print("\ndetection loss, scenes with CI above 1 point / above 0")
    for n in ("8", "6 fixed"):
        for k in ("detection_loss_20f", "detection_loss_100f"):
            for arm, v in res[n][k].items():
                print(n, k, arm, v)


if __name__ == "__main__":
    main()
