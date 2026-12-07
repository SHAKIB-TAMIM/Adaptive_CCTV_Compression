#!/usr/bin/env python3
"""
Aggregate the MEVA long-run (task 2.14) into per-camera storage results and
the G2 gate check.

Per camera:
  * measured state occupancy over ALL analysed clips (hours, % N/A/C,
    CRITICAL onsets per hour);
  * storage cut per arm = 1 - sum(adaptive bytes) / sum(uniform bytes) over
    the storage-measured clips (systematic 1-in-k sample), with a clip-level
    bootstrap 95 % CI (2000 resamples, seed 0);
  * representativeness: occupancy of the measured clips vs all clips;
  * GB per recorded hour for uniform and each arm (1080p, 15 fps,
    x265 veryfast CRF 28).

G2 (>= 70 % storage cut at 100 % CRITICAL recall): recall is 100 % by
construction (analysis is never decimated, w3_event_recall: 65/65), so the
check is on the measured cut. MEVA covers ~09:00-18:00 only, so this is a
DAYTIME figure; no night hours are extrapolated.

Usage:
  python3 evaluation/w3_meva_summary.py --run experiments/phase2_meva_longrun_20261117
"""

import argparse
import json
from pathlib import Path

import numpy as np

STATES = ("normal", "alert", "critical")


def by_hour(rows, arms):
    """Occupancy, CRITICAL onsets/h and storage cut per hour of day (cut =
    ratio estimator over that hour's storage-measured clips)."""
    out = {}
    for h in sorted({r["hour"] for r in rows}):
        rr = [r for r in rows if r["hour"] == h]
        dur = sum(r["duration_s"] for r in rr)
        m = [r for r in rr if r.get("storage_measured") and "uniform" in r["bytes"]]
        u = sum(r["bytes"]["uniform"] for r in m)
        out[str(h)] = {
            "clips": len(rr), "minutes": round(dur / 60, 1),
            "occupancy_pct": {s: round(100 * sum(r["state_seconds"][s] for r in rr) / dur, 2)
                              for s in STATES},
            "critical_onsets_per_hour": round(sum(r["critical_onsets"] for r in rr) / (dur / 3600), 1),
            "storage_clips": len(m),
            "storage_cut_pct": {a: round(100 * (1 - sum(r["bytes"][a] for r in m) / u), 2)
                                for a in arms} if u else {},
        }
    return out


def summarise(rows, arms):
    dur = sum(r["duration_s"] for r in rows)
    occ = {s: sum(r["state_seconds"][s] for r in rows) for s in STATES}
    meas = [r for r in rows if r.get("storage_measured") and "uniform" in r["bytes"]]
    mdur = sum(r["duration_s"] for r in meas)
    mocc = {s: sum(r["state_seconds"][s] for r in meas) for s in STATES}
    out = {
        "clips_analysed": len(rows), "hours_analysed": round(dur / 3600, 3),
        "occupancy_pct_all": {s: round(100 * occ[s] / dur, 2) for s in STATES} if dur else {},
        "critical_onsets": sum(r["critical_onsets"] for r in rows),
        "critical_onsets_per_hour": round(sum(r["critical_onsets"] for r in rows) / (dur / 3600), 1)
        if dur else None,
        "clips_storage_measured": len(meas), "hours_storage_measured": round(mdur / 3600, 3),
        "occupancy_pct_measured": {s: round(100 * mocc[s] / mdur, 2) for s in STATES} if mdur else {},
        "by_hour": by_hour(rows, arms),
        "arms": {},
    }
    if not meas:
        return out
    uni = np.array([r["bytes"]["uniform"] for r in meas], float)
    out["gb_per_hour"] = {"uniform": round(uni.sum() / 1e9 / (mdur / 3600), 4)}
    rng = np.random.default_rng(0)
    for arm in arms:
        ad = np.array([r["bytes"][arm] for r in meas], float)
        cut = 100 * (1 - ad.sum() / uni.sum())
        boots = []
        for _ in range(2000):
            i = rng.integers(0, len(meas), len(meas))
            boots.append(100 * (1 - ad[i].sum() / uni[i].sum()))
        per_clip = 100 * (1 - ad / uni)
        # per-state stored rate relative to the camera's mean uniform rate,
        # over STORAGE-state seconds (after the arm's hold/debounce)
        uni_rate = uni.sum() / mdur
        st_s = {s: sum(r["bytes_seconds_by_state"][arm].get(s, 0) for r in meas) for s in STATES}
        st_b = {s: sum(r["bytes_by_state"][arm].get(s, 0) for r in meas) for s in STATES}
        rel = {s: round(float(st_b[s] / st_s[s] / uni_rate), 4) if st_s[s] > 0 else None
               for s in STATES}
        # largest CRITICAL storage share that still gives a 70 % cut, rest NORMAL:
        # (1-c) r_N + c r_C = 0.30
        c_star = None
        if rel["normal"] is not None and rel["critical"] is not None \
                and rel["critical"] > rel["normal"]:
            c_star = round(100 * min(1.0, max(0.0, (0.30 - rel["normal"])
                                              / (rel["critical"] - rel["normal"]))), 1)
        out["arms"][arm] = {
            "storage_occupancy_pct": {s: round(100 * st_s[s] / sum(st_s.values()), 2)
                                      for s in STATES},
            "rate_vs_uniform_by_state": rel,
            "critical_share_for_g2_pct": c_star,
            "storage_cut_pct": round(float(cut), 2),
            "ci95_pct": [round(float(np.percentile(boots, 2.5)), 2),
                         round(float(np.percentile(boots, 97.5)), 2)],
            "per_clip_min_max_pct": [round(float(per_clip.min()), 2),
                                     round(float(per_clip.max()), 2)],
            "clips_below_zero": int((per_clip < 0).sum()),
            "mean_storage_runs_per_clip": round(float(np.mean(
                [r["storage_runs"][arm] for r in meas])), 1),
            "g2_pass_point_estimate": bool(cut >= 70),
            "g2_pass_ci_lower": bool(np.percentile(boots, 2.5) >= 70)}
        out["gb_per_hour"][arm] = round(ad.sum() / 1e9 / (mdur / 3600), 4)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    a = p.parse_args()
    run = Path(a.run)
    res = {}
    for cam_dir in sorted(d for d in run.iterdir() if (d / "clips.jsonl").exists()):
        rows = [json.loads(l) for l in (cam_dir / "clips.jsonl").read_text().splitlines()]
        arms = sorted({k for r in rows for k in r["bytes"] if k != "uniform"})
        res[cam_dir.name] = summarise(rows, arms)
    (run / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
