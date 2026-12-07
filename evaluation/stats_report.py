#!/usr/bin/env python3
"""
BD-rate statistics across sequences (tasks 4.2 / 4.3).

Reads the per-sequence BD-rate tables the G1 harness writes
(bd_<split>[_vs_<anchor>].csv: scene, arm, metric, bd_rate_pct, valid; BD
validity = validate_bd overlap gating, >= 4 points inside >= 1 dB) and
reports, per arm and metric, over the valid sequences:

  mean with a 95 % CI (percentile bootstrap over sequences, 10,000
  resamples, seed 0, and the t interval), median, and the exact two-sided
  Wilcoxon signed-rank test of median BD-rate = 0 (H0: no difference from
  the anchor; with n = 8 the smallest attainable p is 2 / 2^8 = 0.0078);

and, for chosen arm pairs, the paired exact Wilcoxon test on the sequences
valid for both (H0: equal BD-rate).

BD-rate sign: negative = fewer bits than the anchor at equal quality.

Usage:
  python3 evaluation/stats_report.py --bd experiments/g1_calibration_20261117/bd_test.csv \
      --out experiments/stats_20261207/g1_test \
      [--pair "S3[qh-0.05,qbg0.05]:B-det[q-0.1]" ...]
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

METRICS = ("roi_psnr", "psnr", "bg_psnr")


def load(path):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for r in rows:
        if r["valid"] == "True" and r["bd_rate_pct"] != "":
            out.setdefault((r["arm"], r["metric"]), {})[r["scene"]] = float(r["bd_rate_pct"])
    scenes = sorted({r["scene"] for r in rows})
    return out, scenes


def summary(values, n_boot=10000, seed=0):
    v = np.asarray(values, float)
    n = len(v)
    res = {"n": n, "mean": round(float(v.mean()), 2) if n else None,
           "median": round(float(np.median(v)), 2) if n else None}
    if n >= 2:
        rng = np.random.default_rng(seed)
        boots = v[rng.integers(0, n, (n_boot, n))].mean(1)
        res["ci95_boot"] = [round(float(np.percentile(boots, 2.5)), 2),
                            round(float(np.percentile(boots, 97.5)), 2)]
        h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
        res["ci95_t"] = [round(float(v.mean() - h), 2), round(float(v.mean() + h), 2)]
    if n >= 1 and np.any(v != 0):
        w = stats.wilcoxon(v, alternative="two-sided", method="exact")
        res["wilcoxon_p"] = round(float(w.pvalue), 4)
        res["n_negative"] = int((v < 0).sum())
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bd", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pair", action="append", default=[], help="ARM_A:ARM_B paired test")
    a = p.parse_args()
    data, scenes = load(a.bd)
    arms = sorted({k[0] for k in data})
    res = {"source": a.bd, "sequences": scenes, "arms": {}, "pairs": {}}
    for arm in arms:
        res["arms"][arm] = {m: dict(summary(list(data.get((arm, m), {}).values())),
                                    per_scene=data.get((arm, m), {}))
                            for m in METRICS}
    for pair in a.pair:
        x, y = pair.split(":", 1)
        res["pairs"][pair] = {}
        for m in METRICS:
            dx, dy = data.get((x, m), {}), data.get((y, m), {})
            common = sorted(set(dx) & set(dy))
            d = np.array([dx[s] - dy[s] for s in common])
            r = {"n": len(common), "mean_diff": round(float(d.mean()), 2) if len(d) else None}
            if len(d) and np.any(d != 0):
                r["wilcoxon_p"] = round(float(stats.wilcoxon(d, method="exact").pvalue), 4)
                r["n_first_lower"] = int((d < 0).sum())
            res["pairs"][pair][m] = r
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    lines = ["| Arm | Metric | n valid | Mean BD-rate (%) | 95 % CI (bootstrap) | Median | Wilcoxon p | Negative |",
             "|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        for m in METRICS:
            s = res["arms"][arm][m]
            if not s["n"]:
                lines.append(f"| {arm} | {m} | 0 | — | — | — | — | — |")
                continue
            lines.append(f"| {arm} | {m} | {s['n']} | {s['mean']} | {s.get('ci95_boot', '—')} | "
                         f"{s['median']} | {s.get('wilcoxon_p', '—')} | {s.get('n_negative', '—')}/{s['n']} |")
    if res["pairs"]:
        lines += ["", "| Pair (A − B) | Metric | n | Mean difference (pts) | Wilcoxon p | A lower |",
                  "|---|---|---|---|---|---|"]
        for pair, ms in res["pairs"].items():
            for m, r in ms.items():
                lines.append(f"| {pair} | {m} | {r['n']} | {r['mean_diff']} | {r.get('wilcoxon_p', '—')} | "
                             f"{r.get('n_first_lower', '—')}/{r['n']} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
