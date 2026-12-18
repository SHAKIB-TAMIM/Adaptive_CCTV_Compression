#!/usr/bin/env python3
"""
Per-frame risk-feature cache for risk-model calibration (tasks 3.5 / 5.6).

Replays the live edge-node analysis on a video exactly as the W3 replays do
(w3_event_recall.Runner: frame-diff scene change, CLAHE + conf 0.20 in low
light, YOLOv8n every 3rd loop frame, ROI TTL merge/decay, motion fallback,
original risk_score + RiskStateMachine at a reference hour) at LOOP_FPS, and
stores per analysed frame what a risk model may use, so risk models can be
swept offline without decoding the video again:

  live    scene change, ROI-area fraction, the live ROI list, raw detections
          on detect frames, original risk score and state (the reference
          for the offline-replay equivalence check)
  motion  on a 320-px luma: moving-pixel fraction (|diff| > 25), DIS optical
          flow (mean, p95, coherence = |mean vector| / mean magnitude) and,
          over person ROIs, the max of: mean flow magnitude, the same
          divided by box height, and moving-pixel fraction
  scene   brightness, histogram correlation to the previous analysed frame
          (shot cuts), phase-correlation global shift every 5th source frame
          (scene_adaptivity's static/moving test; for its limits see C93)

Flow and motion are in pixels of the 320-px luma per analysed-frame step;
times are source time (frame index / source fps). The motion and brightness
values come from edge-node/risk_model.MotionFeatures, the code the live node
runs for the learned risk model.

Sources:
  video  local files:  --videos a.mp4 b.mp4
  ucf    UCF-Crime test videos with temporal annotations, fetched one at a
         time from the official archive by HTTP range (ucf_crime_fetch) and
         deleted after analysis. All anomaly videos plus a seeded random
         subset of the normal test videos, in a seeded random order so a
         partial run stays balanced. Resumable (finished videos are skipped).

Usage:
  python3 evaluation/risk_features.py ucf --out experiments/risk_calibration_20261206/features \
      --work /path/to/new/empty/dir --normals 60 --seed 0
  python3 evaluation/risk_features.py video --out DIR --videos clip.mp4
"""

import argparse
import gzip
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(BASE))

import w3_event_recall as rec  # noqa: E402  (Runner, _live_fns)
from risk_model import ANALYSIS_LONG as _AL, MotionFeatures, roi_box  # noqa: E402
from scene_adaptivity import ANALYSIS_LONG, SceneAnalyzer  # noqa: E402

assert _AL == ANALYSIS_LONG, "risk_model and scene_adaptivity analysis sizes differ"

VERSION = 1
LOOP_FPS = 15.0          # as w3_meva_longrun (the storage measurement)
SHIFT_EVERY = 5          # scene_adaptivity.analyze_clip sampling
REF_HOUR = 14            # day hour: no after-hours bonus in the reference
STATE = {"normal": 0, "alert": 1, "critical": 2}
UCF_ANN = (ROOT / "data/public/ucf_crime/annotations/Temporal_Anomaly_Annotation_For_Testing_Videos"
           / "Txt_formate/Temporal_Anomaly_Annotation.txt")
COLS = ("t", "scene", "area", "risk", "state", "bright", "hcorr", "mot",
        "fmean", "fp95", "fcoh", "fper", "fper_rel", "mper")


def live_detect(det, frame, gray):
    """The live node's detector call (as w3_event_recall / w3_meva_longrun):
    CLAHE and conf 0.20 when mean luma < 80, else conf 0.30."""
    mean = float(cv2.mean(gray)[0])
    df = frame
    if mean < 80:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=4.0 if mean < 40 else 3.0,
                            tileGridSize=(8, 8)).apply(l)
        df = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    return det.detect(df, conf=0.20 if mean < 80 else 0.30)


def extract(path, det, merge_rois, hour=REF_HOUR):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / LOOP_FPS)))
    runner = rec.Runner("REF", hour, LOOP_FPS)       # original model: reference state
    sa = SceneAnalyzer()
    mf = MotionFeatures()                             # the live node's motion features
    col = {k: [] for k in COLS}
    rois_out, dets, shifts = [], {}, []
    w = h = 0
    i = j = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % SHIFT_EVERY == 0:
            n0 = len(sa._shifts)
            sa.feed(frame)
            if len(sa._shifts) > n0:
                shifts.append([round(i / src_fps, 3), round(sa._shifts[-1], 3)])
        if i % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape

            def get_det(_idx, frame=frame, gray=gray, j=j):
                d = live_detect(det, frame, gray)
                dets[j] = [roi_box(r) for r in d]
                return [dict(r) for r in d]

            runner.step(j, frame, gray, get_det, merge_rois)
            m = mf.update(gray, runner.rois)
            last = runner.last
            vals = (i / src_fps, last["scene"], last["area"], last["risk"],
                    STATE[runner.state], m["bright"], m["hcorr"], m["mot"],
                    m["fmean"], m["fp95"], m["fcoh"], m["fper"], m["fper_rel"], m["mper"])
            for k, v in zip(COLS, vals):
                col[k].append(v if k == "state" else round(float(v), 5))
            rois_out.append([roi_box(r) for r in runner.rois])
            j += 1
        i += 1
    cap.release()
    meta = {"version": VERSION, "src_fps": src_fps, "step": step, "loop_fps": LOOP_FPS,
            "w": w, "h": h, "n_src_frames": i, "n_frames": j, "duration_s": i / src_fps,
            "hour_ref": hour, "yolo_calls": len(dets), "shift_every": SHIFT_EVERY}
    return {"meta": meta, "cols": col, "rois": rois_out,
            "dets": {str(k): v for k, v in dets.items()}, "shifts": shifts}


def save(obj, path):
    tmp = str(path) + ".part"
    with gzip.open(tmp, "wt") as f:
        json.dump(obj, f, separators=(",", ":"))
    os.replace(tmp, path)


def load_models(threads):
    import torch
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    from detector import create_detector
    det = create_detector("yolo", str(ROOT / "models" / "yolov8n.pt"))
    merge_rois, _ = rec._live_fns()
    return det, merge_rois


def ucf_manifest(n_normals, seed):
    rows = [l.split() for l in UCF_ANN.read_text().splitlines() if l.strip()]
    items = []
    for r in rows:
        name, cat = r[0], r[1]
        wins = [[int(r[k]), int(r[k + 1])] for k in (2, 4) if int(r[k]) >= 0]
        folder = "Testing_Normal_Videos_Anomaly" if cat == "Normal" else cat
        items.append({"name": name, "category": cat, "windows_frames": wins,
                      "member": f"UCF_Crimes/Videos/{folder}/{name}"})
    anom = [x for x in items if x["category"] != "Normal"]
    norm = sorted((x for x in items if x["category"] == "Normal"), key=lambda x: x["name"])
    rng = random.Random(seed)
    rng.shuffle(norm)
    pick = anom + norm[:n_normals]
    rng.shuffle(pick)
    return pick


def run_ucf(a):
    import ucf_crime_fetch as uf
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    todo = ucf_manifest(a.normals, a.seed)
    (out / "ucf_manifest.json").write_text(json.dumps(todo, indent=1))
    todo = [x for x in todo if not (out / (Path(x["name"]).stem + ".json.gz")).exists()]
    print(f"[feat] UCF: {len(todo)} videos to do", flush=True)
    _, zf = uf.open_archive()
    det, merge_rois = load_models(a.threads)
    fetched = {}

    def fetch(x):
        try:
            fetched[x["name"]] = uf.fetch(zf, zf.getinfo(x["member"]), str(work))
        except Exception as e:
            print(f"[feat] FETCH FAILED {x['name']}: {e}", flush=True)
            fetched[x["name"]] = None

    th = threading.Thread(target=fetch, args=(todo[0],)) if todo else None
    if th:
        th.start()
    for k, x in enumerate(todo):
        th.join()
        src = fetched.pop(x["name"])
        if k + 1 < len(todo):
            th = threading.Thread(target=fetch, args=(todo[k + 1],))
            th.start()
        if src is None:
            continue
        t0 = time.perf_counter()
        try:
            obj = extract(src, det, merge_rois)
        except Exception as e:
            print(f"[feat] EXTRACT FAILED {x['name']}: {e}", flush=True)
            os.remove(src)
            continue
        obj["meta"].update({"source": "ucf_crime_test", "name": x["name"],
                            "category": x["category"], "member": x["member"],
                            "windows_frames": x["windows_frames"],
                            "wall_s": round(time.perf_counter() - t0, 1)})
        save(obj, out / (Path(x["name"]).stem + ".json.gz"))
        os.remove(src)
        m = obj["meta"]
        print(f"[feat] {k + 1}/{len(todo)} {x['name']} {x['category']} "
              f"{m['duration_s']:.0f}s {m['w']}x{m['h']}@{m['src_fps']:.0f} "
              f"yolo={m['yolo_calls']} wall={m['wall_s']}s", flush=True)


def run_video(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    det, merge_rois = load_models(a.threads)
    for v in a.videos:
        t0 = time.perf_counter()
        obj = extract(v, det, merge_rois)
        obj["meta"].update({"source": "video", "name": Path(v).name,
                            "wall_s": round(time.perf_counter() - t0, 1)})
        save(obj, out / (Path(v).stem + ".json.gz"))
        print(f"[feat] {v} {obj['meta']['duration_s']:.0f}s wall={obj['meta']['wall_s']}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("ucf")
    u.add_argument("--out", required=True)
    u.add_argument("--work", required=True, help="new empty dir for transient downloads")
    u.add_argument("--normals", type=int, default=60)
    u.add_argument("--seed", type=int, default=0)
    u.add_argument("--threads", type=int, default=2)
    v = sub.add_parser("video")
    v.add_argument("--out", required=True)
    v.add_argument("--videos", nargs="+", required=True)
    v.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    run_ucf(a) if a.cmd == "ucf" else run_video(a)


if __name__ == "__main__":
    main()
