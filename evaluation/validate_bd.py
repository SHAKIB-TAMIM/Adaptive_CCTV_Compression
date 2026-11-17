#!/usr/bin/env python3
"""validate_bd.py — INDEPENDENT BD-rate cross-check for Phase-4.

Reads experiments/phase4_sota/runs.csv (authoritative measurements) and
recomputes Bjontegaard delta-rate WITHOUT importing evaluation/phase4_sota.py.
Independent implementation: cubic polyfit via Vandermonde least-squares
(np.linalg.lstsq, not np.polyfit) + trapezoidal integration on a dense grid
(not mean-of-polyval). Compares against bd_diagnostics.json within tolerance.

Checks per eligible comparison and metric:
  n_measured>=4/curve, n_inside>=4/curve, overlap>=1dB, finite fits,
  integration strictly inside shared interval (interpolation only).

Usage: python3 evaluation/validate_bd.py [--output experiments/phase4_sota]
Exit 0 = all reported values reproduce; nonzero = mismatch/invalid.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def vander_fit(q, lr):
    """Cubic least-squares fit via explicit Vandermonde (independent path)."""
    q = np.asarray(q, float)
    V = np.column_stack([q ** 3, q ** 2, q, np.ones_like(q)])
    coef, *_ = np.linalg.lstsq(V, np.asarray(lr, float), rcond=None)
    return coef


def vander_val(coef, q):
    q = np.asarray(q, float)
    return coef[0] * q ** 3 + coef[1] * q ** 2 + coef[2] * q + coef[3]


def bd_rate_independent(q_a, r_a, q_t, r_t, n_grid=2000):
    qa, ra = np.asarray(q_a, float), np.asarray(r_a, float)
    qt, rt = np.asarray(q_t, float), np.asarray(r_t, float)
    if len(qa) < 4 or len(qt) < 4:
        return None, {"ok": False, "reason": "fewer than four measured points",
                      "n_a": len(qa), "n_t": len(qt),
                      "overlap_db": 0.0, "n_in_a": 0, "n_in_t": 0}
    lo, hi = float(max(qa.min(), qt.min())), float(min(qa.max(), qt.max()))
    info = {"lo": lo, "hi": hi, "overlap_db": hi - lo,
            "n_a": len(qa), "n_t": len(qt),
            "n_in_a": int(np.sum((qa >= lo) & (qa <= hi))),
            "n_in_t": int(np.sum((qt >= lo) & (qt <= hi)))}
    if hi - lo < 1.0:
        return None, {**info, "ok": False, "reason": "overlap<1dB"}
    if info["n_in_a"] < 4 or info["n_in_t"] < 4:
        return None, {**info, "ok": False, "reason": "fewer than 4 pts inside"}
    la, lt = np.log2(ra), np.log2(rt)
    ca, ct = vander_fit(qa, la), vander_fit(qt, lt)
    if not (np.all(np.isfinite(ca)) and np.all(np.isfinite(ct))):
        return None, {**info, "ok": False, "reason": "non-finite fit"}
    g = np.linspace(lo, hi, n_grid)  # inside shared => interpolation only
    ia = np.trapezoid(vander_val(ca, g), g) / (hi - lo)
    it = np.trapezoid(vander_val(ct, g), g) / (hi - lo)
    val = (2 ** it / 2 ** ia - 1) * 100
    rmse_a = float(np.sqrt(np.mean((vander_val(ca, qa) - la) ** 2)))
    rmse_t = float(np.sqrt(np.mean((vander_val(ct, qt) - lt) ** 2)))
    return round(float(val), 2), {**info, "ok": True, "rmse_a": rmse_a,
                                  "rmse_t": rmse_t}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="experiments/phase4_sota")
    ap.add_argument("--tol", type=float, default=1.0,
                    help="pp tolerance vs bd_diagnostics.json")
    args = ap.parse_args()
    out = Path(args.output)
    rows = list(csv.DictReader(open(out / "runs.csv")))
    diag = json.loads((out / "bd_diagnostics.json").read_text())
    prim = diag.get("primary_metric", "roi_psnr")
    sec = diag.get("secondary_metric", "psnr")
    anchor = diag.get("anchor", "A-uniform")
    clip = diag.get("clip", "motion_only")
    fails = []
    for metric in [prim, sec]:
        for m in ["B-roi_qp", "D-proposed"]:
            A = sorted([r for r in rows if r["clip"] == clip and r["method"] == anchor
                        and str(r.get(metric, "")).strip() != ""],
                       key=lambda x: float(x["actual_kbps"]))
            T = sorted([r for r in rows if r["clip"] == clip and r["method"] == m
                        and str(r.get(metric, "")).strip() != ""],
                       key=lambda x: float(x["actual_kbps"]))
            val, info = bd_rate_independent(
                [float(r[metric]) for r in A], [float(r["actual_kbps"]) for r in A],
                [float(r[metric]) for r in T], [float(r["actual_kbps"]) for r in T])
            comparisons = diag.get("metrics", {}).get(metric, {}).get("comparisons", {})
            rep = comparisons.get(m, {"valid": False, "eligible": True,
                                      "reason": "pipeline withheld comparison"})
            status = "valid" if rep.get("valid") else "INVALID"
            print(f"[{metric} {m} vs {anchor}] indep={val} reported={rep.get('bd_rate_pct')} "
                  f"status={status} overlap={info.get('overlap_db', 0.0):.3f}dB "
                  f"inA/inT={info.get('n_in_a', 0)}/{info.get('n_in_t', 0)} "
                  f"nA/nT={info.get('n_a', len(A))}/{info.get('n_t', len(T))} rmse={info.get('rmse_a', float('nan')):.4f}/"
                  f"{info.get('rmse_t', float('nan')):.4f} {info.get('reason', 'pass')}")
            if rep.get("valid"):
                if val is None:
                    fails.append(f"{metric}/{m}: reported valid but indep invalid")
                elif abs(val - rep["bd_rate_pct"]) > args.tol:
                    fails.append(f"{metric}/{m}: {val} vs {rep['bd_rate_pct']} (>tol)")
                if info["n_in_a"] < 4 or info["n_in_t"] < 4 or info["overlap_db"] < 1.0:
                    fails.append(f"{metric}/{m}: gate not actually met")
            else:
                if val is not None and rep.get("eligible"):
                    print(f"  note: indep computable ({val}) but pipeline reports invalid: "
                          f"{rep.get('reason')}")
    # C must remain invalid/N/A on both metrics
    for metric in [prim, sec]:
        c = diag.get("metrics", {}).get(metric, {}).get(
            "comparisons", {}).get("C-fg_bg_split", {})
        print(f"[{metric} C-fg_bg_split] valid={c.get('valid')} bd={c.get('bd_rate_pct')} "
              f"overlap={c.get('overlap_db')} reason={c.get('reason')}")
        if c.get("valid") or c.get("bd_rate_pct") is not None:
            fails.append(f"{metric}/C: must stay invalid/N/A")
    if fails:
        print("VALIDATION FAILED:")
        for f in fails:
            print(" -", f)
        return 1
    print("VALIDATION PASSED: reported BD-rates reproduce from runs.csv "
          "(interpolation only, gates met); withheld values remain unreported.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
