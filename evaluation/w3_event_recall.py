#!/usr/bin/env python3
"""
W3 tasks 2.12 + 2.15: event recall and event-buffer integrity under
risk-state frame-rate reduction.

Replays the live edge-node per-frame logic offline (capture_stream.main:
frame-diff scene change, CLAHE + conf 0.20 in low light, YOLO every
DETECT_EVERY_N loop frames, ROI TTL merge/decay, motion fallback,
risk_model.RiskModel = risk_score + RiskStateMachine by default) on recorded clips, under
four frame-rate policies, in one decode pass with shared detections:

  REF        analysis at native fps            (reference event list)
  W3         analysis at native fps, STORAGE decimated per state
             (temporal_policy; the shipped design) -> events identical to
             REF by construction; this run checks the pre/post event
             archives (time-based, full-rate) for gaps and coverage.
  LEGACY     the pre-W3 live loop: whole loop slowed to max(5, fps//2) in
             NORMAL with no ROIs (analysis AND pre-event buffer slowed)
  COUPLED    analysis itself follows the state rate (NORMAL 2 fps,
             ALERT 10 fps, CRITICAL native) - what a compute-saving
             design would do; shows why W3 decouples analysis.

A reference CRITICAL episode counts as recalled if the policy is CRITICAL
at any analysed frame inside [onset, end + 1 s]. Onset delay = first such
frame - reference onset. Pre-event archive check: every frame period
<= 1.5/native and span >= min(15 s, time since clip start).

Clip-level ground truth is the REF run (the question is whether frame-rate
reduction loses events relative to full-rate operation), not semantic
anomaly labels. Each clip is replayed at a day hour (14) and an after-hours
hour (23), since risk_score adds an after-hours bonus.

Usage:
  python3 evaluation/w3_event_recall.py --out experiments/phase2_w2w3_20261116/event_recall
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "edge-node"))

from temporal_policy import (  # noqa: E402
    TimeWindowBuffer, buffer_integrity, state_stride,
    STATE_NORMAL, STATE_CRITICAL)
from motion_regions import MotionRegions  # noqa: E402
from risk_model import RiskModel, small_size  # noqa: E402  (score + state machine of the live node)

SRC = ROOT / "experiments" / "phase2_w2w3_20261116" / "sources"
CLIPS = [
    SRC / "cdnet_highway.mp4", SRC / "cdnet_pedestrians.mp4",
    SRC / "cdnet_streetCornerAtNight.mp4",
    ROOT / "data/public/ucf_crime/Abnormal/Fighting002_x264.mp4",
    ROOT / "data/public/ucf_crime/Normal/Normal_Videos_015_x264.mp4",
    ROOT / "data/public/ucf_crime/Normal/Normal_Videos_050_x264.mp4",
    ROOT / "data/thesis_clips/day_empty.mp4",
    ROOT / "data/thesis_clips/day_person.mp4",
    ROOT / "data/thesis_clips/night.mp4",
    ROOT / "data/thesis_clips/crowd.mp4",
    ROOT / "data/thesis_clips/motion_only.mp4",
]
HOURS = [14, 23]
POLICIES = ["REF", "W3", "LEGACY", "COUPLED"]
DETECT_EVERY_N = 3      # capture_stream control default
ROI_TTL = 30            # capture_stream roi_ttl
PRE_S, POST_S = 15, 10  # capture_stream PRE/POST_EVENT_SECONDS
GRACE_S = 1.0


def _live_fns():
    import importlib
    old = sys.argv
    sys.argv = ["x"]
    try:
        cs = importlib.import_module("capture_stream")
    finally:
        sys.argv = old
    return cs.merge_rois, cs.risk_score


class Runner:
    """One policy x hour replay of the live per-frame logic.

    `model` is a risk-model settings dict (risk_model.load_settings); None =
    the original model. `motion`: also the node's motion analysis (recording
    policy v2: undetected movers and a moving camera raise ALERT); off in
    every result before 2026-12-17. After each step, `last` holds the frame's
    original risk, CRITICAL score, ROI area fraction and scene change."""

    def __init__(self, policy, hour, fps, model=None, motion=False):
        self.policy, self.hour, self.fps = policy, hour, fps
        self.rm = RiskModel(model, fps)
        self.motion = MotionRegions(fps) if motion else None
        self.last = {}
        self.state = STATE_NORMAL
        self.rois = []
        self.prev_gray = None
        self.loop_id = 0
        self.next_idx = 0
        self.timeline = []          # (t, state)
        self.pre = TimeWindowBuffer(PRE_S, max_frames=10 ** 6)
        self.archives = []          # per CRITICAL onset: integrity dicts
        self._posts = []            # open post windows (until, archive)

    def wants(self, idx):
        return idx >= self.next_idx

    def _advance(self, idx):
        if self.policy in ("REF", "W3"):
            step = 1
        elif self.policy == "LEGACY":
            slow = self.state == STATE_NORMAL and len(self.rois) == 0
            eff = max(5, int(self.fps) // 2) if slow else self.fps
            step = max(1, int(round(self.fps / eff)))
        else:  # COUPLED
            step = state_stride(self.fps, self.state)
        self.next_idx = idx + step

    def step(self, idx, frame, gray, get_det, merge_rois):
        t = idx / self.fps
        self.loop_id += 1
        diff = None
        if self.prev_gray is not None:
            diff = cv2.absdiff(gray, self.prev_gray)
            scene = float(np.mean(diff)) / 128.0
        else:
            scene = 0.0
        self.prev_gray = gray
        if self.loop_id % DETECT_EVERY_N == 0:
            self.rois = merge_rois(self.rois, get_det(idx), ROI_TTL)
        else:
            self.rois = [r for r in self.rois if r["ttl"] > 0]
            for r in self.rois:
                r["ttl"] -= 1
        if diff is not None and not self.rois and scene > 0.10:
            _, mm = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            mm = cv2.dilate(cv2.erode(mm, None, iterations=1), None, iterations=3)
            cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            mr = []
            for c in cnts:
                if cv2.contourArea(c) < 400:
                    continue
                x, y, cw, ch = cv2.boundingRect(c)
                mr.append({"bbox": [x, y, x + cw, y + ch], "priority": "low", "class": -1})
            if mr:
                self.rois = merge_rois(self.rois, mr, ROI_TTL)
        h, w = gray.shape
        px = sum(max(0, r["bbox"][2] - r["bbox"][0]) * max(0, r["bbox"][3] - r["bbox"][1])
                 for r in self.rois)
        area = min(px / max(h * w, 1), 1.0)
        small, moving = None, False
        if self.motion is not None:
            small = cv2.resize(gray, small_size(w, h), interpolation=cv2.INTER_AREA)
            self.motion.update(gray, self.rois, small)
            moving = bool(self.motion.movers) or self.motion.view.moving
        self.state, prev = self.rm.step(self.rois, area, self.hour, scene, gray, moving=moving, small=small)
        self.last = {"risk": self.rm.risk, "score": self.rm.score, "area": area, "scene": scene, "moving": moving}
        self.timeline.append((t, self.state))
        # event archive bookkeeping (pre buffer fed with every analysed frame)
        if prev != STATE_CRITICAL and self.state == STATE_CRITICAL:
            pre_ts = self.pre.timestamps()
            self.archives.append({"onset_t": round(t, 3),
                                  "pre": buffer_integrity(pre_ts, self.fps, PRE_S, t),
                                  "post_ts": []})
            self._posts.append((t + POST_S, self.archives[-1]))
        still = []
        for until, arc in self._posts:       # concurrent windows (live fix)
            arc["post_ts"].append(t)
            if t < until:
                still.append((until, arc))
        self._posts = still
        self.pre.append(t, None)
        self._advance(idx)

    def finish(self, clip_end):
        for arc in self.archives:
            ts = arc.pop("post_ts")
            arc["post"] = buffer_integrity(ts, self.fps, POST_S,
                                           clip_end - arc["onset_t"])


def episodes(timeline, end_t):
    eps, start = [], None
    for t, s in timeline:
        if s == STATE_CRITICAL and start is None:
            start = t
        elif s != STATE_CRITICAL and start is not None:
            eps.append((start, t))
            start = None
    if start is not None:
        eps.append((start, end_t))
    return eps


def run_clip(path, detector, merge_rois, det_dir=None):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    runners = {(p, h): Runner(p, h, fps) for p in POLICIES for h in HOURS}
    det_cache, n_det = {}, [0]
    dpath = Path(det_dir) / f"det_{path.stem}.json" if det_dir else None
    if dpath and dpath.exists():   # detections are deterministic per frame
        det_cache = {int(k): v for k, v in json.loads(dpath.read_text()).items()}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        active = [r for r in runners.values() if r.wants(idx)]
        if active:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            def get_det(i, frame=frame, gray=gray):
                if i not in det_cache:
                    mean = float(cv2.mean(gray)[0])
                    df = frame
                    if mean < 80:
                        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                        l, a, b = cv2.split(lab)
                        l = cv2.createCLAHE(clipLimit=4.0 if mean < 40 else 3.0,
                                            tileGridSize=(8, 8)).apply(l)
                        df = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
                    det_cache[i] = detector.detect(df, conf=0.20 if mean < 80 else 0.30)
                    n_det[0] += 1
                return [dict(d) for d in det_cache[i]]
            for r in active:
                r.step(idx, frame, gray, get_det, merge_rois)
        idx += 1
    cap.release()
    if dpath:
        dpath.write_text(json.dumps({str(k): v for k, v in det_cache.items()}))
    end_t = idx / fps
    rows, archives = [], []
    for (p, h), r in runners.items():
        r.finish(end_t)
    for h in HOURS:
        ref_eps = episodes(runners[("REF", h)].timeline, end_t)
        for p in POLICIES:
            r = runners[(p, h)]
            crit_t = [t for t, s in r.timeline if s == STATE_CRITICAL]
            hits, delays = 0, []
            for (a, b) in ref_eps:
                inside = [t for t in crit_t if a - 1e-9 <= t <= b + GRACE_S]
                if inside:
                    hits += 1
                    delays.append(max(0.0, inside[0] - a))
            test_eps = episodes(r.timeline, end_t)
            pre_ok = sum(1 for a in r.archives if a["pre"]["ok"])
            post_ok = sum(1 for a in r.archives if a["post"]["ok"])
            rows.append({
                "clip": path.stem, "hour": h, "policy": p, "fps": round(fps, 3),
                "frames": idx, "analysed_frames": len(r.timeline),
                "ref_events": len(ref_eps), "recalled": hits,
                "recall": round(hits / len(ref_eps), 4) if ref_eps else "",
                "mean_onset_delay_s": round(float(np.mean(delays)), 3) if delays else "",
                "max_onset_delay_s": round(float(np.max(delays)), 3) if delays else "",
                "policy_events": len(test_eps),
                "archives": len(r.archives), "pre_archive_ok": pre_ok,
                "post_archive_ok": post_ok})
            for a in r.archives:
                archives.append({"clip": path.stem, "hour": h, "policy": p, **a})
    print(f"[w3] {path.stem}: {idx} frames @ {fps:.2f}, YOLO calls {n_det[0]}, "
          + ", ".join(f"h{r['hour']} {r['policy']}={r['recalled']}/{r['ref_events']}"
                      for r in rows), flush=True)
    return rows, archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--clips", default=None, help="comma list of clip stems")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from detector import create_detector
    det = create_detector("yolo", str(ROOT / "models" / "yolov8n.pt"))
    merge_rois, _ = _live_fns()
    clips = CLIPS if not a.clips else [c for c in CLIPS if c.stem in a.clips.split(",")]
    t0 = time.perf_counter()
    rows, arcs = [], []
    for c in clips:
        r, ar = run_clip(c, det, merge_rois, det_dir=out)
        rows += r
        arcs += ar
    with open(out / "recall.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "archives.json").write_text(json.dumps(arcs, indent=1))
    summ = {}
    for pol in POLICIES:
        rs = [r for r in rows if r["policy"] == pol]
        ref = sum(r["ref_events"] for r in rs)
        hit = sum(r["recalled"] for r in rs)
        dl = [float(r["max_onset_delay_s"]) for r in rs if r["max_onset_delay_s"] != ""]
        arc = [x for x in arcs if x["policy"] == pol]
        summ[pol] = {"ref_events": ref, "recalled": hit,
                     "recall": round(hit / ref, 4) if ref else None,
                     "worst_onset_delay_s": max(dl) if dl else None,
                     "archives": len(arc),
                     "pre_archive_ok": sum(x["pre"]["ok"] for x in arc),
                     "post_archive_ok": sum(x["post"]["ok"] for x in arc)}
    summ["_meta"] = {"wall_s": round(time.perf_counter() - t0, 1),
                     "clips": [c.stem for c in clips], "hours": HOURS,
                     "detect_every_n": DETECT_EVERY_N, "roi_ttl": ROI_TTL,
                     "grace_s": GRACE_S, "pre_s": PRE_S, "post_s": POST_S,
                     "command": " ".join(sys.argv)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
