#!/usr/bin/env python3
"""
W2 task 2.7 validation: automatic static-camera detection.

Runs scene_adaptivity.analyze_clip on a labelled clip set and writes a CSV
(clip, label, predicted, median/p90 global shift, motion coverage, correct).

Labels: 'static' for fixed-mount footage (CDnet-2014 baseline, UCF-Crime CCTV,
day_empty, crowd), 'moving' for synthetic pan/shake derivatives of static CDnet
scenes and for clips whose camera moves (day_person, night, motion_only).

Corrected 2026-12-16: three hand labels were wrong, each in the direction of the
test's own answer, which made the score of 2026-11-16 (14/14, static_detection.csv)
look perfect. camera_motion_check.py --c23 measured the cameras: day_person
drifts and night is filmed from a car (both were labelled static), and crowd is a
fixed camera in front of a dense crowd (was labelled moving). The test is right
on 11/14: it misses slow drift and forward motion, and it takes a crowd that
fills the frame for camera motion (claim C93).

Usage:
  python3 evaluation/w2_static_detect_eval.py --out experiments/<dir>/static_detection.csv
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene_adaptivity import analyze_clip  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "experiments/phase2_w2w3_20261116/sources"

CLIPS = [
    (f"{SRC}/cdnet_highway.mp4", "static"),
    (f"{SRC}/cdnet_pedestrians.mp4", "static"),
    (f"{SRC}/cdnet_streetCornerAtNight.mp4", "static"),
    ("data/public/ucf_crime/Abnormal/Fighting002_x264.mp4", "static"),
    ("data/public/ucf_crime/Normal/Normal_Videos_015_x264.mp4", "static"),
    ("data/public/ucf_crime/Normal/Normal_Videos_050_x264.mp4", "static"),
    ("data/thesis_clips/day_empty.mp4", "static"),
    ("data/thesis_clips/day_person.mp4", "moving"),
    ("data/thesis_clips/night.mp4", "moving"),
    (f"{SRC}/neg_slowpan_pedestrians.mp4", "moving"),
    (f"{SRC}/neg_pan_highway.mp4", "moving"),
    (f"{SRC}/neg_shake_pedestrians.mp4", "moving"),
    ("data/thesis_clips/crowd.mp4", "static"),
    ("data/thesis_clips/motion_only.mp4", "moving"),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rows, correct = [], 0
    for rel, label in CLIPS:
        v = analyze_clip(os.path.join(ROOT, rel))
        pred = "static" if v["static"] else "moving"
        ok = pred == label
        correct += ok
        rows.append({"clip": os.path.basename(rel), "label": label,
                     "predicted": pred, "median_shift_px": v["median_shift_px"],
                     "p90_shift_px": v["p90_shift_px"],
                     "motion_coverage": v["motion_coverage"],
                     "frames_sampled": v["frames_sampled"], "correct": ok})
        print(f"{rows[-1]['clip']:32s} {label:7s} -> {pred:7s} "
              f"med={v['median_shift_px']} p90={v['p90_shift_px']}")
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"accuracy {correct}/{len(rows)}")
    return 0 if correct == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
