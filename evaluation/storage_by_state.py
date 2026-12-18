#!/usr/bin/env python3
"""
Where the state-driven recorder's bytes go (C89, C91; written 2026-12-16,
after the gym's calibrated run finished).

  cameras   the three long runs with the calibrated rule (MEVA corridor G423
            and gym G299, ADOC walkway over 24 h): share of the stored time in
            each state, what a stored second of each state costs relative to
            the camera's mean uniform rate, and each state's contribution to
            the day in percent of uniform recording, plus the event archives.
            critical_events = the CRITICAL state's stream plus the archives.
            always_alert_cut_pct = 100 * (1 - ALERT rate): the cut a scene
            that is never empty would reach without a single critical event.
            Descriptive and post hoc; no number here was pre-registered.
  same_clips  the gym's storage clips measured under both risk rules (the
            hand-set run stopped after 25 of 44 clips): pooled cut per rule,
            without and with one H.264 archive per onset, and the paired
            difference with a clip bootstrap (2000 resamples, seed 0).

Archives: MEVA is charged one full 25 s clip per onset (archive_cost.py, an
upper bound); ADOC its coalesced windows (adoc_read.json).

    python3 evaluation/storage_by_state.py --out experiments/storage_by_state_20261216
"""
import argparse
import json
from pathlib import Path

import numpy as np

import adoc_read
import archive_cost as ac

ROOT = Path(__file__).resolve().parent.parent
E = ROOT / "experiments"
CAL = E / "meva_longrun_cal_20261211"
HAND = E / "phase2_meva_longrun_20261117"
ADOC = E / "adoc_24h_20261211"
PER_ONSET = E / "archive_cost_20261206" / "results.json"
STATES = ("normal", "alert", "critical")
ARMS = ("W3-tuned", "W3-design")


def load(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def stored(rows):
    return [r for r in rows if r.get("storage_measured") and r["bytes"].get("uniform")]


def by_state(rows, arm):
    """Stored time, rate and contribution of each state, against uniform."""
    uni = sum(r["bytes"]["uniform"] for r in rows)
    sec = {s: sum(r["bytes_seconds_by_state"][arm].get(s, 0) for r in rows) for s in STATES}
    byt = {s: sum(r["bytes_by_state"][arm].get(s, 0) for r in rows) for s in STATES}
    total = sum(sec.values())
    rate = {s: byt[s] / sec[s] / (uni / total) if sec[s] else None for s in STATES}
    return {"stored_time_pct": {s: round(100 * sec[s] / total, 2) for s in STATES},
            "rate_vs_uniform": {s: None if rate[s] is None else round(rate[s], 4) for s in STATES},
            "pct_of_uniform": {s: round(100 * byt[s] / uni, 2) for s in STATES},
            "stream_cut_pct": round(100 * (1 - sum(r["bytes"][arm] for r in rows) / uni), 2),
            "always_alert_cut_pct": round(100 * (1 - rate["alert"]), 1)}


def camera(rows, archive_pct):
    s = stored(rows)
    hours = sum(r["duration_s"] for r in s) / 3600
    onsets = sum(r["critical_onsets"] for r in s)
    occ = {k: sum(r["state_seconds"].get(k, 0) for r in s) for k in STATES}
    out = {"storage_clips": len(s), "storage_hours": round(hours, 3), "onsets": onsets,
           "onsets_per_hour": round(onsets / hours, 1),
           "state_time_pct": {k: round(100 * v / sum(occ.values()), 2) for k, v in occ.items()},
           "arms": {}}
    for arm in ARMS:
        a, arch = by_state(s, arm), archive_pct(s, arm)
        crit = 100 * sum(r["bytes_by_state"][arm].get("critical", 0) for r in s) / sum(r["bytes"]["uniform"] for r in s)
        a["archives_pct_of_uniform"] = round(arch, 2)
        a["critical_events_pct_of_uniform"] = round(crit + arch, 1)
        a["cut_with_archives_pct"] = round(a["stream_cut_pct"] - arch, 1)
        out["arms"][arm] = a
    return out


def same_clips(b_onset):
    """Both rules on the gym's common storage clips."""
    old = {r["key"]: r for r in stored(load(HAND / "G299" / "clips.jsonl"))}
    new = {r["key"]: r for r in stored(load(CAL / "G299" / "clips.jsonl"))}
    keys = [k for k in new if k in old]
    assert all(old[k]["bytes"]["uniform"] == new[k]["bytes"]["uniform"] for k in keys), \
        "the two runs encoded different uniform streams"
    a, b = [old[k] for k in keys], [new[k] for k in keys]
    res = {"clips": len(keys), "hours": round(sum(r["duration_s"] for r in b) / 3600, 3),
           "first": keys[0], "last": keys[-1],
           "onsets": {"hand-set": sum(r["critical_onsets"] for r in a),
                      "calibrated": sum(r["critical_onsets"] for r in b)},
           "critical_time_pct": {n: round(100 * sum(r["state_seconds"].get("critical", 0) for r in rs)
                                          / sum(sum(r["state_seconds"].values()) for r in rs), 2)
                                 for n, rs in (("hand-set", a), ("calibrated", b))},
           "arms": {}}
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(keys), len(keys)) for _ in range(2000)]
    for arm in ARMS:
        res["arms"][arm] = {}
        for name, charge in (("stream", 0.0), ("with_archives", b_onset)):
            d = [100 * (ac.cut([b[i] for i in ix], arm, charge) - ac.cut([a[i] for i in ix], arm, charge))
                 for ix in idx]
            o, n = 100 * ac.cut(a, arm, charge), 100 * ac.cut(b, arm, charge)
            res["arms"][arm][name] = {
                "hand-set_cut_pct": round(o, 1), "hand-set_ci95": ac.boot(a, arm, charge),
                "calibrated_cut_pct": round(n, 1), "calibrated_ci95": ac.boot(b, arm, charge),
                "difference_points": round(n - o, 1),
                "difference_ci95": [round(float(np.percentile(d, q)), 1) for q in (2.5, 97.5)]}
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    per = json.loads(PER_ONSET.read_text())["per_onset"]
    adoc = json.loads((ADOC / "adoc_read.json").read_text())["storage"]["day+night"]["arms"]
    res = {"cameras": {}}
    for cam in ("G423", "G299"):
        b = per[cam]["video_mb_per_onset"] * 1e6
        res["cameras"][cam] = camera(load(CAL / cam / "clips.jsonl"), lambda s, arm, b=b: 100 * sum(
            r["critical_onsets"] for r in s) * b / sum(r["bytes"]["uniform"] for r in s))
    res["cameras"]["ADOC"] = camera(
        adoc_read.load(ADOC / "run"), lambda s, arm: adoc[arm]["cut_pct"] - adoc[arm]["with_archives"]["cut_pct"])
    for arm in ARMS:    # the same footage and byte counts as the published read
        assert abs(res["cameras"]["ADOC"]["arms"][arm]["stream_cut_pct"] - adoc[arm]["cut_pct"]) < 0.06
    res["gym_same_clips"] = same_clips(per["G299"]["video_mb_per_onset"] * 1e6)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    for cam, c in res["cameras"].items():
        t = c["arms"]["W3-tuned"]
        print(f"[state] {cam}: {c['storage_clips']} clips, {c['storage_hours']} h, {c['onsets_per_hour']} onsets/h, "
              f"time {c['state_time_pct']}\n    tuned: stored time {t['stored_time_pct']}, rate {t['rate_vs_uniform']}\n"
              f"    of uniform {t['pct_of_uniform']} + archives {t['archives_pct_of_uniform']} -> stream cut "
              f"{t['stream_cut_pct']}, with archives {t['cut_with_archives_pct']}; critical events "
              f"{t['critical_events_pct_of_uniform']}; always ALERT {t['always_alert_cut_pct']}")
    print(json.dumps(res["gym_same_clips"], indent=1))


if __name__ == "__main__":
    main()
