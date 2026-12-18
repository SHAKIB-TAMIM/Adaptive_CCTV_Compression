#!/usr/bin/env python3
"""Does motion without people raise CRITICAL? Both risk rules on a clip of
trees in strong wind under fast clouds, nobody in view (data/thesis_clips/
day_empty.mp4, 26 s), through the evaluated node's per-frame logic
(w3_event_recall.Runner) at the 15 fps loop rate and 14:00.

Found while timing the node (2026-12-16); post hoc, one clip, not a test of
the calibrated rule's error rate (that is C73, on UCF-Crime's normal videos).

Since 2026-12-17 also the rule of recording policy v2 with the node's motion
analysis. The clip is the reason v2 asks for a person or a vehicle, so this
shows that the fix works here, not how often it fails elsewhere.

Run: python3 evaluation/wind_false_alarm.py --out experiments/wind_false_alarm_v2_20261217
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(ROOT / "evaluation"))
import risk_features as rf  # noqa: E402
import risk_model as rm  # noqa: E402
import w3_event_recall as rec  # noqa: E402

FPS = 15.0
RULES = {"hand-set": None,
         "calibrated": "experiments/risk_calibration_20261206/risk_model_learned.json",
         "v2": "configs/alarm_rule_v2.json"}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--clip", default="data/thesis_clips/day_empty.mp4")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from detector import create_detector
    det = create_detector("yolo", str(ROOT / "models" / "yolov8n.pt"))
    merge_rois, _ = rec._live_fns()
    out = {"clip": a.clip, "loop_fps": FPS, "rules": {}}
    for name, path in RULES.items():
        settings = rm.load_settings(ROOT / path) if path else None
        runner = rec.Runner("REF", 14, FPS, model=settings, motion=name == "v2")
        cap = cv2.VideoCapture(str(ROOT / a.clip))
        step = cap.get(cv2.CAP_PROP_FPS) / FPS
        states, detected, i, j = [], 0, 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i >= round(j * step):
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                def detect(_i, f=frame, g=gray):
                    nonlocal detected
                    d = rf.live_detect(det, f, g)
                    detected += len(d)
                    return d
                runner.step(j, frame, gray, detect, merge_rois)
                states.append(runner.state)
                j += 1
            i += 1
        cap.release()
        n = len(states)
        onsets = sum(b == "critical" and c != "critical" for c, b in zip(["normal"] + states, states))
        out["rules"][name] = {"frames": n, "seconds": round(n / FPS, 2), "objects_detected": detected,
                              "critical_onsets": onsets,
                              "share_pct": {s: round(100 * states.count(s) / n, 1)
                                            for s in ("normal", "alert", "critical")}}
        print(name, out["rules"][name])
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
