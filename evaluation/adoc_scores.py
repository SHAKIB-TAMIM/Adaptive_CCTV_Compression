#!/usr/bin/env python3
"""
Per-frame risk inputs of the ADOC day (adoc_longrun.py's replay), cached.

The 24 h run of 2026-12-11 kept the node's states, not its scores, so no other
alarm rule could be tried on it. This pass repeats the analysis (same frames,
same detector, same 15 fps loop with every 3 fps camera frame fed five times)
and stores what any rule needs, in risk_features.py's cache format, one file
per 5-minute clip: regions, scene change, ROI area, original risk and state,
motion features. risk_calibration.load() / build_meva() read them.

Two differences from adoc_longrun.py, both checked by --check:
 * frames are read from the AVI itself, not from a CRF 12 copy of each clip;
 * on the four repeats of a camera frame the motion features are set to their
   known values for identical pictures (no change, no flow) instead of being
   computed again.

ADOC licence: internal research use, no redistribution. The cache stays under
the git-ignored experiments/ directory.

  python3 evaluation/adoc_scores.py --data experiments/adoc_24h_20261211/data \\
      --out experiments/adoc_scores_20261217 --part 1
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "edge-node"))

import adoc_longrun as al  # noqa: E402
import risk_features as rf  # noqa: E402
import w3_event_recall as rec  # noqa: E402
from risk_model import MOTION_KEYS, MotionFeatures, RiskModel, load_settings, roi_box  # noqa: E402

LOOP_FPS, REP, CAM_FPS = al.LOOP_FPS, al.REP, al.CAM_FPS
STILL = {"hcorr": 1.0, "mot": 0.0, "fmean": 0.0, "fp95": 0.0, "fcoh": 0.0,
         "fper": 0.0, "fper_rel": 0.0, "mper": 0.0}


class Day:
    """One 6 h part, read in order; state carries over between its clips."""

    def __init__(self, data, clips, det, merge_rois, start_frame=0):
        self.det, self.merge = det, merge_rois
        self.cap = cv2.VideoCapture(str(Path(data) / f"part{clips[0]['part']}.avi"))
        if start_frame:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        self.runner = rec.Runner("REF", clips[0]["hour"], LOOP_FPS)
        self.mf, self.j = MotionFeatures(), 0

    def clip(self, c, check=None):
        col = {k: [] for k in rf.COLS}
        rois, worst = [], 0.0
        self.runner.hour = c["hour"]
        for f in range(c["frames"]):
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError(f"{c['key']}: frame {f} missing")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            memo = []

            def get_det(_i, frame=frame, gray=gray, memo=memo):
                if not memo:
                    memo.append(rf.live_detect(self.det, frame, gray))
                return copy.deepcopy(memo[0])
            for r in range(REP):
                self.runner.step(self.j, frame, gray, get_det, self.merge)
                if r == 0:
                    m = self.mf.update(gray, self.runner.rois)
                else:
                    m = dict(STILL, bright=m["bright"])
                last = self.runner.last
                vals = ((f * REP + r) / LOOP_FPS, last["scene"], last["area"], last["risk"],
                        rf.STATE[self.runner.state], *(m[k] for k in MOTION_KEYS))
                for k, v in zip(rf.COLS, vals):
                    col[k].append(v if k == "state" else round(float(v), 5))
                rois.append([roi_box(b) for b in self.runner.rois])
                if check is not None:
                    check.step(self.runner.rois, last["area"], c["hour"], last["scene"], gray)
                    worst = max(worst, max(abs(check.motion[k] - m[k]) for k in MOTION_KEYS))
                self.j += 1
        h, w = gray.shape
        meta = {"version": rf.VERSION, "src_fps": LOOP_FPS, "step": 1, "loop_fps": LOOP_FPS, "w": w, "h": h,
                "n_src_frames": len(rois), "n_frames": len(rois), "duration_s": len(rois) / LOOP_FPS,
                "hour_ref": c["hour"], "source": "adoc", "camera": "adoc", "key": c["key"],
                "start_s": c["start_s"], "camera_fps": CAM_FPS}
        return {"meta": meta, "cols": col, "rois": rois, "dets": {}, "shifts": []}, worst


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--start-clock", default="16:00:00", help="as adoc_longrun.py")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--check", type=int, default=0, help="compare N camera frames with the node's own path, then stop")
    a = p.parse_args()
    hh, mm, ss = (int(x) for x in a.start_clock.split(":"))
    clips = [c for c in al.clip_list(a.data, hh * 3600 + mm * 60 + ss) if c["part"] == a.part]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    from detector import create_detector
    det = create_detector("yolo-onnx", str(ROOT / "models" / "yolov8n.pt"), threads=a.threads)
    merge_rois, _ = rec._live_fns()
    if a.check:
        s = load_settings(ROOT / "experiments/risk_calibration_20261206/risk_model_learned.json")
        t = time.perf_counter()
        _, worst = Day(a.data, clips, det, merge_rois).clip(dict(clips[0], frames=a.check), check=RiskModel(s, LOOP_FPS))
        print(f"[check] {a.check} camera frames: largest difference in a motion feature {worst:.2e}, "
              f"{1000 * (time.perf_counter() - t) / a.check:.0f} ms per camera frame (both paths)")
        return
    done = [(out / f"{c['key']}.json.gz").exists() for c in clips]
    first = done.index(False) if False in done else len(clips)     # in order: a part stops only at its end
    if first == len(clips):
        print(f"[adoc-scores] part {a.part}: nothing to do")
        return
    day = Day(a.data, clips, det, merge_rois, start_frame=clips[first]["frame0"])
    for c in clips[first:]:
        t = time.perf_counter()
        o, _ = day.clip(c)
        o["meta"]["fresh_start"] = c is clips[first]
        rf.save(o, out / f"{c['key']}.json.gz")
        print(f"[adoc-scores] {c['key']} {len(o['rois'])} loop frames in {time.perf_counter() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
