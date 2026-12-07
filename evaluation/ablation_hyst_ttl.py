#!/usr/bin/env python3
"""
Ablation 5.5: state hysteresis and ROI time-to-live on / off.

The live node's state machine holds ALERT for 8 frames after a CRITICAL
period (hysteresis), and tracked ROIs survive 30 frames between detections
(TTL; detection runs every 3rd frame). This replays the live per-frame
logic (w3_event_recall.Runner, REF policy = analysis at the native frame
rate) on the 11 clips of the W3 event-recall study, at a day hour (14) and an
after-hours hour (23), with the study's cached detections (no detector
call), under four variants:

  base     TTL 30, hysteresis 8 (shipped)
  no_hyst  TTL 30, hysteresis 0
  no_ttl   TTL 0 (ROIs exist only on detection frames), hysteresis 8
  neither  TTL 0, hysteresis 0

Reported per clip / hour / variant: state changes per minute (= stored-
stream encoder restarts per minute), CRITICAL onsets per minute, CRITICAL
episodes shorter than 1 s, state occupancy, and recall of the base
variant's CRITICAL episodes (CRITICAL at any analysed frame inside
[onset, end + 1 s], the W3 study's rule).

Usage:
  python3 evaluation/ablation_hyst_ttl.py --out experiments/ablation_hyst_ttl_20261207
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(BASE))

import temporal_policy as tp  # noqa: E402
import w3_event_recall as rec  # noqa: E402

DET_DIR = ROOT / "experiments" / "phase2_w2w3_20261116" / "event_recall"
VARIANTS = {"base": (30, 8), "no_hyst": (30, 0), "no_ttl": (0, 8), "neither": (0, 0)}


def replay(path, det_cache, merge_rois, ttl, hyst):
    rec.ROI_TTL = ttl
    tp.HYSTERESIS_FRAMES = hyst              # read by RiskStateMachine.step at call time
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    runners = {h: rec.Runner("REF", h, fps) for h in rec.HOURS}
    missing, idx = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        def get_det(i):
            nonlocal missing
            if i not in det_cache:
                missing += 1
                return []
            return [dict(d) for d in det_cache[i]]
        for r in runners.values():
            r.step(idx, frame, gray, get_det, merge_rois)
        idx += 1
    cap.release()
    if missing:
        raise RuntimeError(f"{path.name}: {missing} detection frames not in the cache")
    return runners, idx / fps


def metrics(timeline, end_t, ref_eps):
    states = [s for _, s in timeline]
    minutes = end_t / 60.0
    changes = sum(1 for a, b in zip(states, states[1:]) if a != b)
    eps = rec.episodes(timeline, end_t)
    crit_t = [t for t, s in timeline if s == tp.STATE_CRITICAL]
    hits = sum(1 for a, b in ref_eps if any(a - 1e-9 <= t <= b + rec.GRACE_S for t in crit_t))
    n = max(1, len(states))
    return {"minutes": round(minutes, 3),
            "state_changes_per_min": round(changes / minutes, 2) if minutes else None,
            "critical_onsets_per_min": round(len(eps) / minutes, 2) if minutes else None,
            "critical_episodes": len(eps),
            "short_critical_lt1s": sum(1 for a, b in eps if b - a < 1.0),
            "occupancy_pct": {s: round(100 * states.count(s) / n, 2)
                              for s in (tp.STATE_NORMAL, tp.STATE_ALERT, tp.STATE_CRITICAL)},
            "base_events": len(ref_eps), "base_events_recalled": hits}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    merge_rois, _ = rec._live_fns()
    ttl0, hyst0 = rec.ROI_TTL, tp.HYSTERESIS_FRAMES
    rows = []
    for path in rec.CLIPS:
        if not path.exists():
            print(f"[abl] missing {path}", flush=True)
            continue
        det = {int(k): v for k, v in
               json.loads((DET_DIR / f"det_{path.stem}.json").read_text()).items()}
        results = {}
        for name, (ttl, hyst) in VARIANTS.items():
            results[name] = replay(path, det, merge_rois, ttl, hyst)
        base_runners, end_t = results["base"]
        for h in rec.HOURS:
            ref_eps = rec.episodes(base_runners[h].timeline, end_t)
            for name, (runners, _) in results.items():
                m = metrics(runners[h].timeline, end_t, ref_eps)
                rows.append({"clip": path.stem, "hour": h, "variant": name,
                             "ttl": VARIANTS[name][0], "hysteresis": VARIANTS[name][1], **m})
        line = " | ".join(f"{n}: {r['state_changes_per_min']} chg/min, {r['critical_episodes']} crit"
                          for n, r in ((r["variant"], r) for r in rows[-4:]))
        print(f"[abl] {path.stem} (h{rec.HOURS[-1]}): {line}", flush=True)
    rec.ROI_TTL, tp.HYSTERESIS_FRAMES = ttl0, hyst0
    with open(out / "rows.csv", "w", newline="") as fh:
        keys = [k for k in rows[0] if k != "occupancy_pct"] + ["normal_pct", "alert_pct", "critical_pct"]
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            o = r["occupancy_pct"]
            w.writerow({**{k: v for k, v in r.items() if k != "occupancy_pct"},
                        "normal_pct": o["normal"], "alert_pct": o["alert"],
                        "critical_pct": o["critical"]})
    summ = {}
    for name in VARIANTS:
        rr = [r for r in rows if r["variant"] == name]
        mins = sum(r["minutes"] for r in rr)
        summ[name] = {
            "clip_hours": len(rr), "minutes": round(mins, 2),
            "state_changes_per_min": round(sum(r["state_changes_per_min"] * r["minutes"]
                                               for r in rr) / mins, 2),
            "critical_onsets_per_min": round(sum(r["critical_episodes"] for r in rr) / mins, 2),
            "short_critical_lt1s": sum(r["short_critical_lt1s"] for r in rr),
            "critical_occupancy_pct": round(sum(r["occupancy_pct"]["critical"] * r["minutes"]
                                                for r in rr) / mins, 2),
            "base_events": sum(r["base_events"] for r in rr),
            "base_events_recalled": sum(r["base_events_recalled"] for r in rr)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
