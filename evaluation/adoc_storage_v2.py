#!/usr/bin/env python3
"""
What recording policy v2 stores on the ADOC day (2026-12-17).

adoc_longrun.py measured policy v1 on every 4th five-minute clip of the day
with its own copy of the encoder commands. This run feeds the same 72 clips to
the node's own modules: motion_regions (with the pictures of the half minute
before the clip as its memory), hold_recorder and event_archive. The states
are those of alarm rule v2 over the whole day (alarm_rule_v2.py --stage test),
raised to ALERT where the motion analysis asks for it, as in the node.

  stream   hold_recorder.HoldRecorder at the 15 fps loop of adoc_longrun.py
           (every camera frame fed five times). The camera gives 3 pictures a
           second, so ALERT is stored at 3 fps and never repeats one; NORMAL is
           2 fps as designed (2.14 on the 15 fps grid), as in the v1 runs.
  events   the frames that the node's event clips hold (15 s before an onset
           until the state has left CRITICAL, at least 10 s after the onset,
           no frame twice), at 3 fps and full size through
           event_archive.EventArchive; all files of the archive count. While a
           clip records, the stream pauses.
  uniform  adoc_longrun.py's reference, measured there on the same clips: x265
           veryfast CRF 28, key frame every 2 s, full size, 3 fps.
  long     the same with the 20 s key-frame interval of policy v2: how much a
           plain recorder would gain from that alone (--long, every 4th of the
           storage clips).

  python3 evaluation/adoc_storage_v2.py --states experiments/alarm_rule_v2_20261217/adoc_states_v2.json \\
      --out experiments/adoc_storage_v2_20261217 [--shard 0/2]
  python3 evaluation/adoc_storage_v2.py --read --out experiments/adoc_storage_v2_20261217

The event clips above are made by the processor encoder (--archive-encoder
x264); start.sh makes them on the graphics chip (gpu). --events-only redoes
only the event clips of the measured clips with another encoder, and --read
--events-from puts their bytes in place of the measured ones (2026-12-18):

  python3 evaluation/adoc_storage_v2.py --states ... --out ... --events-only x264 --keys k1,k2   # must repeat the bytes
  python3 evaluation/adoc_storage_v2.py --states ... --out ... --events-only gpu
  python3 evaluation/adoc_storage_v2.py --read --out ... --events-from .../events_gpu.jsonl

ADOC licence: internal research use, no redistribution. Everything written
stays under the git-ignored experiments/ directory; pictures are deleted.
"""

import argparse
import gzip
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "edge-node"))

import adoc_longrun as al  # noqa: E402
import w3_meva_longrun as ml  # noqa: E402
from event_archive import ARCHIVE_ENCODERS, EventArchive  # noqa: E402
from hold_recorder import HoldRecorder  # noqa: E402
from motion_regions import MotionRegions  # noqa: E402
from risk_model import small_size  # noqa: E402
from temporal_policy import POLICIES, STATE_ALERT, STATE_CRITICAL, STATE_NORMAL  # noqa: E402

E = ROOT / "experiments"
DATA = E / "adoc_24h_20261211/data"
V1_RUN = E / "adoc_24h_20261211/run"
SCORES = E / "adoc_scores_20261217"
LOOP, REP, CAM = al.LOOP_FPS, al.REP, al.CAM_FPS
PRE, POST = int(15 * LOOP), int(10 * LOOP)          # loop frames
WARM = 100                                          # camera pictures before the clip
EVERY = 4                                           # adoc_longrun's storage sample
RANK = {STATE_NORMAL: 0, STATE_ALERT: 1, STATE_CRITICAL: 2}
NAMES = (STATE_NORMAL, STATE_ALERT, STATE_CRITICAL)
POLICY = dict(POLICIES["v2"], state_fps={STATE_NORMAL: 2.0, STATE_ALERT: CAM, STATE_CRITICAL: CAM})


def day_states(rows):
    """Per clip key (first loop frame, state codes); all states in one array."""
    rows = sorted(rows, key=lambda r: (r["part"], r["frame0"]))
    at, parts, n = {}, [], 0
    for r in rows:
        s = np.concatenate([np.full(b - a, RANK[x], np.int8) for x, a, b in r["runs"]])
        at[r["key"]] = (n, n + len(s))
        parts.append(s)
        n += len(s)
    return at, np.concatenate(parts)


def event_spans(s):
    """What the node's EvidenceRecorder would hold: [(first stored, onset,
    closing frame)], in loop frames; the closing frame is stored too."""
    crit = s == 2
    out, until, j, n = [], 0, 0, len(s)
    on = np.flatnonzero(crit & ~np.r_[False, crit[:-1]])
    k = 0
    while k < len(on):
        a = int(on[k])
        until, j = a + POST, a
        while j < n and (j < until or crit[j]):
            if crit[j] and not crit[j - 1]:
                until = max(until, j + POST)        # an onset inside the window extends it
            j += 1
        first = max(a - PRE, out[-1][2] + 1 if out else 0, 0)
        out.append((first, a, min(j, n - 1)))
        k = int(np.searchsorted(on, j, side="right"))
    return out


def pictures(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f
    cap.release()


def measure(c, clips, at, states, spans, work):
    """Bytes of the clip's five minutes under policy v2."""
    a0, b0 = at[c["key"]]
    with gzip.open(SCORES / f"{c['key']}.json.gz", "rt") as f:
        rois = json.load(f)["rois"]
    warm = []                                       # [(clip dict to cut, pictures)]
    if c["frame0"]:
        warm.append(dict(c, frame0=c["frame0"] - WARM, frames=WARM + c["frames"]))
    else:
        if c["part"] > 1:
            last = [x for x in clips if x["part"] == c["part"] - 1][-1]
            warm.append(dict(last, frame0=last["frame0"] + last["frames"] - WARM, frames=WARM))
        warm.append(c)
    n_warm = sum(x["frames"] for x in warm) - c["frames"]
    mine = [(i, s) for i, s in enumerate(spans) if s[2] >= a0 and s[0] < b0]
    paused = np.full(b0 - a0, -1, np.int32)         # event clip that records a loop frame instead of the stream
    stored = np.full(b0 - a0, -1, np.int32)         # event clip that holds it
    for i, (first, on, end) in mine:
        paused[max(on, a0) - a0:max(0, min(end, b0) - a0)] = i
        stored[max(first, a0) - a0:max(0, min(end + 1, b0) - a0)] = i
    d = work / c["key"]
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    rec = arc = motion = None
    arcs, k, size, moved = [], -n_warm, None, 0
    sec = np.zeros(3)
    try:
        for x in warm:
            src = d / "clip.mkv"
            al.cut_clip(str(DATA), x, src)
            for frame in pictures(src):
                h, w = frame.shape[:2]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                small = cv2.resize(gray, small_size(w, h), interpolation=cv2.INTER_AREA)
                if motion is None:
                    size, motion = (w, h), MotionRegions(LOOP)
                    rec = HoldRecorder(str(d / "stream"), LOOP, size, POLICY, max_wait_s=1.0)
                for r in range(REP):
                    j = k * REP + r                 # loop frame of the clip, negative while warming up
                    boxes = [{"bbox": b[:4]} for b in rois[j]] if j >= 0 else []
                    motion.update(gray, boxes, small)
                    moving = bool(motion.movers) or motion.view.moving
                    code = int(states[a0 + j]) if a0 + j >= 0 else 0
                    if moving and code == 0:
                        code = 1
                        moved += j >= 0
                    if j < 0:                       # what the recorder remembers of the time before
                        rec.storage.step(NAMES[code], j / LOOP)
                        continue
                    sec[code] += 1 / LOOP
                    rec.frame(NAMES[code], frame, boxes, j / LOOP, j, motion.mask, motion.whole,
                              clip=f"event_{paused[j]}" if paused[j] >= 0 else None)
                if k >= 0:
                    e = int(stored[k * REP + REP - 1])
                    if arc is not None and arc[0] != e:
                        arc[1].close()
                        arc = None
                    if e >= 0:
                        if arc is None:
                            arc = (e, EventArchive(str(d / f"event_{e}"), {"event_id": f"event_{e}"}, fps=CAM,
                                                   size=size, encoder=ARCHIVE_ENCODERS["x264"]))
                            arcs.append(arc[1])
                        arc[1].add(frame, {"frame_id": k, "t": k / CAM, "rois": [{"bbox": b[:4]} for b in rois[k * REP]],
                                           "risk": 0.7}, "post")
                        while arc[1]._q.qsize() > 10:
                            time.sleep(0.01)
                k += 1
            src.unlink()
    finally:
        if rec is not None:
            rec.close(600)
        if arc is not None:
            arc[1].close()
        for x in arcs:
            x.join(600)
    if rec.errors or any(x.status != "complete" for x in arcs) or k != c["frames"]:
        raise RuntimeError(f"{c['key']}: {rec.errors} {[x.error for x in arcs]} {k} pictures")
    lines = [json.loads(x) for x in (d / "stream" / "segments.jsonl").read_text().splitlines()]
    by = {}
    for x in lines:
        if x["file"]:
            by[x["state"]] = by.get(x["state"], 0) + x["bytes"]
    files = sum(x["bytes"] for x in lines if x["file"])
    live = [x["live"] for x in lines if x["file"]]
    events = sum(p.stat().st_size for q in d.glob("event_*") for p in q.iterdir())
    out = {"stream": files, "stream_by_state": by, "segments_jsonl": (d / "stream" / "segments.jsonl").stat().st_size,
           "events": events, "event_clips": len(arcs), "event_s": round(float((stored >= 0).sum()) / LOOP, 2),
           "paused_s": round(float((paused >= 0).sum()) / LOOP, 2), "moving_s": round(moved / LOOP, 2),
           "state_s": {n: round(float(v), 2) for n, v in zip(NAMES, sec)},
           "live_share": round(float(np.mean(live)), 4) if live else None, "files": len(live)}
    shutil.rmtree(d)
    return out


def events_only(c, at, spans, work, enc, keep=False):
    """Bytes of the clip's event clips made by another encoder of the node
    (--events-only). The same frames, metadata and archive class as the event
    part of measure(), without the stream; with enc="x264" it must give the
    bytes of measure() again (checked before the other encoder is trusted).
    keep: leave the archives in work/<clip> (adoc_event_quality.py)."""
    a0, b0 = at[c["key"]]
    with gzip.open(SCORES / f"{c['key']}.json.gz", "rt") as f:
        rois = json.load(f)["rois"]
    stored = np.full(b0 - a0, -1, np.int32)
    for i, (first, on, end) in enumerate(spans):
        if end >= a0 and first < b0:
            stored[max(first, a0) - a0:max(0, min(end + 1, b0) - a0)] = i
    d = work / c["key"]
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    src = d / "clip.mkv"
    # cut as measure() does: the cut is re-encoded, so its pictures depend on where it starts
    al.cut_clip(str(DATA), dict(c, frame0=c["frame0"] - WARM, frames=WARM + c["frames"]) if c["frame0"] else c, src)
    arcs, arc, k = [], None, -WARM if c["frame0"] else 0
    try:
        for frame in pictures(src):
            if k < 0:
                k += 1
                continue
            e = int(stored[k * REP + REP - 1])
            if arc is not None and arc[0] != e:
                arc[1].close()
                arc = None
            if e >= 0:
                if arc is None:
                    size = (frame.shape[1], frame.shape[0])
                    arc = (e, EventArchive(str(d / f"event_{e}"), {"event_id": f"event_{e}"}, fps=CAM,
                                           size=size, encoder=ARCHIVE_ENCODERS[enc]))
                    arcs.append(arc[1])
                arc[1].add(frame, {"frame_id": k, "t": k / CAM, "rois": [{"bbox": b[:4]} for b in rois[k * REP]],
                                   "risk": 0.7}, "post")
                while arc[1]._q.qsize() > 10:
                    time.sleep(0.01)
            k += 1
    finally:
        if arc is not None:
            arc[1].close()
        for x in arcs:
            x.join(600)
    if any(x.status != "complete" for x in arcs) or k != c["frames"]:
        raise RuntimeError(f"{c['key']}: {[x.error for x in arcs]} {k} pictures")
    src.unlink()
    out = {"events": sum(p.stat().st_size for q in d.glob("event_*") for p in q.iterdir()),
           "event_clips": len(arcs), "fell_back": sum(bool(x.fell_back) for x in arcs),
           "video": sum((q / "archive.mp4").stat().st_size for q in d.glob("event_*"))}
    if not keep:
        shutil.rmtree(d)
    return out


def long_gop(c, work):
    """The uniform reference with policy v2's key-frame interval."""
    src, dst = work / f"{c['key']}_u.mkv", work / f"{c['key']}_u.mp4"
    al.cut_clip(str(DATA), c, src)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src)]
                   + ml.enc_args(int(20 * CAM), True, dst), check=True)
    n = dst.stat().st_size
    src.unlink()
    dst.unlink()
    return n


def read(out, events_from=None):
    rows = [json.loads(x) for f in sorted(out.glob("rows*.jsonl")) for x in f.read_text().splitlines()]
    rows = [r for r in rows if not r.get("dev")]
    target = out / "read.json"
    if events_from:                                 # the event clips of another encoder
        other = {r["key"]: r for r in map(json.loads, Path(events_from).read_text().splitlines())}
        missing = [r["key"] for r in rows if r["event_clips"] and r["key"] not in other]
        if missing or any(other[k]["event_clips"] != r["event_clips"] for r in rows for k in [r["key"]] if k in other):
            sys.exit(f"[storage-v2] {events_from} does not cover the event clips: {missing}")
        for r in rows:
            if r["key"] in other:
                r["total"] += other[r["key"]]["events"] - r["events"]
                r["events"] = other[r["key"]]["events"]
        target = out / f"read_{Path(events_from).stem}.json"
    rng = np.random.default_rng(0)

    def cut(sel, f):
        num = np.array([f(r) for r in sel], float)
        den = np.array([r["uniform"] for r in sel], float)
        idx = rng.integers(0, len(sel), (2000, len(sel)))
        b = 1 - num[idx].sum(1) / den[idx].sum(1)
        return {"cut_pct": round(100 * (1 - num.sum() / den.sum()), 1),
                "ci95": [round(100 * float(np.percentile(b, q)), 1) for q in (2.5, 97.5)]}
    res = {}
    for name, sel in (("day+night", rows), ("day", [r for r in rows if not r["night"]]),
                      ("night", [r for r in rows if r["night"]])):
        if not sel:
            continue
        u, h = sum(r["uniform"] for r in sel), sum(r["duration_s"] for r in sel) / 3600
        st = {s: sum(r["stream_by_state"].get(s, 0) for r in sel) for s in NAMES}
        tot = sum(sum(r["state_s"].values()) for r in sel)
        res[name] = {
            "clips": len(sel), "hours": round(h, 2), "uniform_gb_per_day": round(u / h * 24 / 1e9, 3),
            "stored_gb_per_day": round(sum(r["total"] for r in sel) / h * 24 / 1e9, 3),
            "total": cut(sel, lambda r: r["total"]), "stream_only": cut(sel, lambda r: r["stream"]),
            "contribution_pct": {**{s: round(100 * v / u, 2) for s, v in st.items()},
                                 "events": round(100 * sum(r["events"] for r in sel) / u, 2)},
            "state_time_pct": {s: round(100 * sum(r["state_s"][s] for r in sel) / tot, 2) for s in NAMES},
            "event_time_pct": round(100 * sum(r["event_s"] for r in sel) / (3600 * h), 2),
            "event_clips": sum(r["event_clips"] for r in sel),
            "v1_tuned_stream_only": cut(sel, lambda r: r["v1_tuned"])}
        lg = [r for r in sel if r.get("uniform_long")]
        if lg:
            res[name]["uniform_with_20s_gop"] = dict(cut(lg, lambda r: r["uniform_long"]), clips=len(lg))
            res[name]["total_against_20s_gop_pct"] = round(
                100 * (1 - sum(r["total"] for r in lg) / sum(r["uniform_long"] for r in lg)), 1)
    target.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--states", help="adoc_states_v2.json")
    p.add_argument("--shard", default="0/1", help="i/n: every n-th storage clip, from the i-th")
    p.add_argument("--dev", default="", help="clips outside the storage sample, to try the harness")
    p.add_argument("--long", action="store_true", help="also the uniform reference with a 20 s key-frame interval")
    p.add_argument("--read", action="store_true")
    p.add_argument("--events-only", choices=sorted(ARCHIVE_ENCODERS),
                   help="redo only the event clips of the measured clips with this encoder -> events_<enc>.jsonl")
    p.add_argument("--keys", default="", help="with --events-only: only these clips (to check the harness)")
    p.add_argument("--events-from", help="with --read: event bytes from an events_<enc>.jsonl (-> read_events_<enc>.json)")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.read:
        read(out, a.events_from)
        return
    cv2.setNumThreads(2)
    at, states = day_states(json.loads(Path(a.states).read_text()))
    spans = event_spans(states)
    clips = al.clip_list(str(DATA), 16 * 3600)
    if a.events_only:
        measured = {r["key"]: r for f in sorted(out.glob("rows*.jsonl")) for r in map(json.loads, f.read_text().splitlines())
                    if not r.get("dev")}
        keys = a.keys.split(",") if a.keys else [k for k, r in measured.items() if r["event_clips"]]
        dst = out / (f"events_{a.events_only}" + ("_check" if a.keys else "") + ".jsonl")
        done = {json.loads(x)["key"] for x in dst.read_text().splitlines()} if dst.exists() else set()
        work = out / f"work_events_{a.events_only}"
        work.mkdir(exist_ok=True)
        for c in clips:
            if c["key"] not in keys or c["key"] in done:
                continue
            t = time.perf_counter()
            r = dict(key=c["key"], encoder=a.events_only, **events_only(c, at, spans, work, a.events_only))
            r["measured_events"] = measured[c["key"]]["events"]
            r["wall_s"] = round(time.perf_counter() - t, 1)
            with open(dst, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"[storage-v2] {c['key']} {a.events_only}: {r['event_clips']} clips {r['events'] / 1e6:.2f} MB "
                  f"(measured {r['measured_events'] / 1e6:.2f} MB), fell back {r['fell_back']}; {r['wall_s']} s", flush=True)
        print("[storage-v2] DONE", flush=True)
        return
    v1 = {r["key"]: r for f in sorted(V1_RUN.glob("clips*.jsonl")) for r in map(json.loads, f.read_text().splitlines())}
    i, n = (int(x) for x in a.shard.split("/"))
    todo = [c for c in clips if c["key"] in a.dev.split(",")] if a.dev else clips[::EVERY]
    if not a.dev and any(not v1[c["key"]]["storage_measured"] for c in todo):
        sys.exit("[storage-v2] the storage sample is not adoc_longrun's")
    rows = out / f"rows_{i}.jsonl"
    done = {json.loads(x)["key"] for f in out.glob("rows*.jsonl") for x in f.read_text().splitlines()}
    work = out / f"work_{i}"
    work.mkdir(exist_ok=True)
    for q, c in enumerate(todo):
        if q % n != i or c["key"] in done:
            continue
        t, u = time.perf_counter(), v1[c["key"]]
        r = measure(c, clips, at, states, spans, work)
        if a.long and q % 4 == 0:
            r["uniform_long"] = long_gop(c, work)
        row = {"key": c["key"], "dev": bool(a.dev), "duration_s": u["duration_s"], "hour": c["hour"],
               "night": u["mean_luma"] is not None and u["mean_luma"] < 90, "uniform": u["bytes"].get("uniform"),
               "v1_tuned": u["bytes"].get("W3-tuned"), **r}
        row["total"] = r["stream"] + r["segments_jsonl"] + r["events"]
        row["wall_s"] = round(time.perf_counter() - t, 1)
        with open(rows, "a") as f:
            f.write(json.dumps(row) + "\n")
        pct = "" if not row["uniform"] else f" = {100 * row['total'] / row['uniform']:.1f} % of uniform"
        print(f"[storage-v2] {q + 1}/{len(todo)} {c['key']} stream {r['stream'] / 1e6:.2f} MB, events {r['event_clips']} "
              f"({r['event_s']:.0f} s) {r['events'] / 1e6:.2f} MB{pct}; {r['state_s']}; {row['wall_s']} s", flush=True)
    print("[storage-v2] DONE", flush=True)


if __name__ == "__main__":
    main()
