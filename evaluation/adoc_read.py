#!/usr/bin/env python3
"""
ADOC 24 h read: the analysis fixed in experiments/adoc_24h_20261211/PROTOCOL.md
(items 1-5) over the rows of adoc_longrun.py.

 1. state occupancy and CRITICAL onsets per hour, per risk model, whole day
    and day / night (camera mean luma < 90 = night);
 2. storage cut per W3 arm over the storage-measured clips (ratio estimator,
    95 % clip-bootstrap CI, 2000 resamples, seed 0), whole day and day / night;
 3. the same with coalesced event archives charged at the bytes per archived
    second of a real EventArchive fed ADOC frames (3 fps, native resolution;
    measured here on three 25 s windows: evening, night, midday);
    the original model's cut is estimated from its state seconds and the
    learned run's measured bytes per stored second and state;
 4. event read against ADOC's low-frequency annotations (one event = one
    (part, track)); a camera frame's state is the highest state of its five
    loop frames;
 5. the G2 comparison (pre-registered 70 %).

Usage:
  python3 evaluation/adoc_read.py --run experiments/adoc_24h_20261211/run \\
      --data experiments/adoc_24h_20261211/data --out experiments/adoc_24h_20261211/adoc_read.json
"""

import argparse
import collections
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ROOT / "edge-node"))

import archive_cost as ac  # noqa: E402

LOOP_FPS, CAM_FPS, REP, CLIP_FRAMES = 15.0, 3.0, 5, 900
NIGHT_LUMA = 90.0
ARMS = ("W3-design", "W3-tuned")
STATES = ("normal", "alert", "critical")
RANK = {s: i for i, s in enumerate(STATES)}
PRE_S, POST_S = 15.0, 10.0
ARCH_WINDOWS = [(1, 30 * 60), (2, 3 * 3600), (4, 3 * 3600)]   # (part, s): evening, night, midday


def load(run):
    """Every worker's rows (clips.jsonl, clips_<shard>.jsonl), in time order."""
    rows, seen = [], set()
    for f in sorted(Path(run).glob("clips*.jsonl")):
        for l in f.read_text().splitlines():
            r = json.loads(l)
            if r["key"] in seen:
                sys.exit(f"[adoc-read] clip {r['key']} appears twice in {run}")
            seen.add(r["key"])
            rows.append(r)
    rows.sort(key=lambda r: (r["part"], r["frame0"]))
    for r in rows:
        r["contiguous_with_prev"] = not r["runner_restarted"]
        r["night"] = r["mean_luma"] is not None and r["mean_luma"] < NIGHT_LUMA
    return rows


def occupancy(rows, sub=None):
    """sub: None = the calibrated (primary) model, "original" = the original."""
    out = {}
    for name, sel in (("day+night", rows), ("day", [r for r in rows if not r["night"]]),
                      ("night", [r for r in rows if r["night"]])):
        if not sel:
            continue
        src = [r[sub] if sub else r for r in sel]
        sec = {s: sum(x["state_seconds"][s] for x in src) for s in STATES}
        tot = sum(sec.values())
        hours = sum(r["duration_s"] for r in sel) / 3600
        on = sum(x["critical_onsets"] for x in src)
        out[name] = {"clips": len(sel), "hours": round(hours, 2),
                     "occupancy_pct": {s: round(100 * v / tot, 2) for s, v in sec.items()},
                     "critical_onsets": on, "onsets_per_hour": round(on / hours, 2)}
    return out


def measure_archive(data, work):
    """Bytes per archived second: the real EventArchive (H.264 event clip) fed
    25 s of native ADOC frames at the camera's 3 fps (45 pre + 30 post)."""
    import cv2
    import adoc_longrun as al
    from event_archive import EventArchive, verify_archive
    res = []
    for part, t in ARCH_WINDOWS:
        n = int((PRE_S + POST_S) * CAM_FPS)
        clip = Path(work) / "arch_src.mkv"
        al.cut_clip(data, {"key": f"arch_p{part}_{t}", "part": part, "frame0": int(t * CAM_FPS),
                           "frames": n}, clip)
        cap = cv2.VideoCapture(str(clip))
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        d = Path(tempfile.mkdtemp(prefix="arc_", dir=work)) / "event"
        arc = EventArchive(str(d), {"event_id": "measure"}, fps=CAM_FPS,
                           size=(frames[0].shape[1], frames[0].shape[0]))
        for k, f in enumerate(frames):
            arc.add(f, {"frame_id": k, "t": k / CAM_FPS, "rois": [], "risk": 0.7},
                    "pre" if k < PRE_S * CAM_FPS else "post")
            while arc._q.qsize() > 30:
                time.sleep(0.01)
        arc.close()
        arc.join()
        ok, rep = verify_archive(str(d))
        b = sum(p.stat().st_size for p in d.iterdir())
        res.append({"part": part, "t_s": t, "frames": len(frames), "bytes": b,
                    "verify_ok": ok, "bytes_per_s": round(b / (PRE_S + POST_S), 1)})
        clip.unlink()
    return {"windows": res, "bytes_per_archived_s": round(float(np.mean([w["bytes_per_s"]
                                                                          for w in res])), 1)}


def storage(rows, per_s):
    arch = ac.archived_seconds(rows, pre_s=PRE_S, post_s=POST_S)
    meas = [dict(r, archive_s=arch[r["key"]]) for r in rows if r["storage_measured"]]
    out = {}
    for name, sel in (("day+night", meas), ("day", [r for r in meas if not r["night"]]),
                      ("night", [r for r in meas if r["night"]])):
        if not sel:
            continue
        hours = sum(r["duration_s"] for r in sel) / 3600
        u = sum(r["bytes"]["uniform"] for r in sel)
        res = {"clips": len(sel), "hours": round(hours, 2),
               "uniform_gb_per_day": round(u / hours * 24 / 1e9, 3), "arms": {}}
        for arm in ARMS:
            a = sum(r["bytes"][arm] for r in sel)
            ab = a + sum(r["archive_s"] * per_s for r in sel)
            res["arms"][arm] = {
                "cut_pct": round(100 * (1 - a / u), 1),
                "ci95": ac.boot(sel, arm, 0.0, per_s=0.0),
                "with_archives": {"cut_pct": round(100 * (1 - ab / u), 1),
                                  "ci95": ac.boot(sel, arm, 0.0, per_s=per_s),
                                  "archive_gb_per_day": round(sum(r["archive_s"] for r in sel)
                                                              * per_s / hours * 24 / 1e9, 3)},
                "gb_per_day": round(a / hours * 24 / 1e9, 3)}
        out[name] = res
    return out


def original_estimate(rows, per_s):
    """The original model's cut, estimated: its state seconds (every clip, no
    storage hold) x the learned run's bytes per stored second and state, per
    arm, vs the measured uniform bytes per second; archives from its onsets."""
    meas = [r for r in rows if r["storage_measured"]]
    u_rate = sum(r["bytes"]["uniform"] for r in meas) / sum(r["duration_s"] for r in meas)
    dur = sum(r["duration_s"] for r in rows)
    orig_rows = [dict(r, critical_onset_s=r["original"]["critical_onset_s"]) for r in rows]
    arch_s = sum(v for v in ac.archived_seconds(orig_rows, pre_s=PRE_S, post_s=POST_S).values())
    out = {}
    for arm in ARMS:
        rate = {}
        for s in STATES:
            sec = sum(r["bytes_seconds_by_state"][arm][s] for r in meas)
            rate[s] = sum(r["bytes_by_state"][arm].get(s, 0) for r in meas) / sec if sec else None
        sec_o = {s: sum(r["original"]["state_seconds"][s] for r in rows) for s in STATES}
        a = sum(sec_o[s] * rate[s] for s in STATES if rate[s] is not None)
        out[arm] = {"bytes_per_s_by_state": {s: (round(v, 1) if v else None) for s, v in rate.items()},
                    "cut_pct_est": round(100 * (1 - a / (u_rate * dur)), 1),
                    "with_archives_cut_pct_est": round(100 * (1 - (a + arch_s * per_s)
                                                              / (u_rate * dur)), 1),
                    "states_without_rate": [s for s in STATES if rate[s] is None
                                            and sec_o[s] > 0]}
    return out


def frame_state(rows, sub=None):
    """(part, camera frame) -> highest state over its loop frames."""
    st = {}
    for r in rows:
        runs = (r[sub] if sub else r)["runs"]
        lab = np.zeros(r["camera_frames"], np.int8)
        for s, a, b in runs:
            v = RANK[s]
            fa, fb = a // REP, (b - 1) // REP + 1
            lab[fa:fb] = np.maximum(lab[fa:fb], v)
        st[(r["part"], r["frame0"] // CLIP_FRAMES)] = lab
    return st


def event_read(rows, data, sub=None):
    st = frame_state(rows, sub)

    def lab(part, f):
        a = st.get((part, f // CLIP_FRAMES))
        return None if a is None or f % CLIP_FRAMES >= len(a) else int(a[f % CLIP_FRAMES])
    events = collections.defaultdict(list)          # (part, track, class) -> frames
    for part in range(1, 5):
        with open(Path(data) / f"low_mot_part{part}.csv", newline="") as fh:
            for row in csv.reader(fh):
                if len(row) < 8:
                    continue
                events[(part, int(row[1]), row[7].strip())].append(int(float(row[0])))
    per_class = collections.defaultdict(lambda: {"events": 0, "any_alert": 0, "any_critical": 0,
                                                 "frames": 0, "frames_alert": 0})
    tot = per_class["__all__"]
    for (part, trk, cls), frames in events.items():
        labs = [x for x in (lab(part, f) for f in sorted(set(frames))) if x is not None]
        if not labs:
            continue
        for c in (per_class[cls], tot):
            c["events"] += 1
            c["any_alert"] += int(max(labs) >= 1)
            c["any_critical"] += int(max(labs) >= 2)
            c["frames"] += len(labs)
            c["frames_alert"] += sum(1 for x in labs if x >= 1)
    allf = np.concatenate(list(st.values()))
    base = {"frames": int(allf.size), "alert_or_higher_pct": round(100 * float(np.mean(allf >= 1)), 2),
            "critical_pct": round(100 * float(np.mean(allf >= 2)), 2)}
    out = {"base_rate": base, "classes": {}}
    for cls, c in sorted(per_class.items(), key=lambda kv: -kv[1]["events"]):
        f_al = 100 * c["frames_alert"] / max(c["frames"], 1)
        out["classes"][cls] = {
            "events": c["events"],
            "any_frame_alert_or_higher_pct": round(100 * c["any_alert"] / c["events"], 1),
            "any_frame_critical_pct": round(100 * c["any_critical"] / c["events"], 1),
            "event_frames_alert_or_higher_pct": round(f_al, 1),
            "lift_vs_base": round(f_al / base["alert_or_higher_pct"], 2)
            if base["alert_or_higher_pct"] else None}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = load(a.run)
    rate_path = Path(a.run) / "archive_rate.json"
    if not rate_path.exists():
        with tempfile.TemporaryDirectory(dir=a.run) as w:
            rate_path.write_text(json.dumps(measure_archive(a.data, w), indent=1))
    arch = json.loads(rate_path.read_text())
    per_s = arch["bytes_per_archived_s"]
    hours = sum(r["duration_s"] for r in rows) / 3600
    res = {"protocol": "experiments/adoc_24h_20261211/PROTOCOL.md",
           "clips": len(rows), "hours": round(hours, 2),
           "runner_restarts": sum(r["runner_restarted"] for r in rows),
           "start_clock": rows[0]["start_clock"], "risk_model": rows[0]["risk_model"],
           "night_luma_threshold": NIGHT_LUMA,
           "night_clips": sum(r["night"] for r in rows),
           "archive": arch,
           "occupancy": {rows[0]["risk_model"]: occupancy(rows), "original": occupancy(rows, "original")},
           "storage": storage(rows, per_s),
           "original_storage_estimate": original_estimate(rows, per_s),
           "events": {rows[0]["risk_model"]: event_read(rows, a.data),
                      "original": event_read(rows, a.data, "original")}}
    w = res["storage"]["day+night"]["arms"]["W3-tuned"]["with_archives"]
    res["g2"] = {"criterion": ">= 70 % 24 h storage cut (W3-tuned, with archives)",
                 "cut_pct": w["cut_pct"], "ci95": w["ci95"],
                 "met": w["ci95"][0] >= 70.0, "point_met": w["cut_pct"] >= 70.0,
                 "complete_day": hours >= 23.9}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("clips", "hours", "night_clips", "g2")}, indent=1))
    for m, o in res["occupancy"].items():
        print(m, json.dumps(o["day+night"]))
    for name, s in res["storage"].items():
        print(name, {arm: (v["cut_pct"], v["with_archives"]["cut_pct"]) for arm, v in s["arms"].items()})


if __name__ == "__main__":
    main()
