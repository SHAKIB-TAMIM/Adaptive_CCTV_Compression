#!/usr/bin/env python3
"""
Does the camera control keep a person in the picture? With a simulated camera.

People: the annotated persons of ADOC v1.1 (a campus day, 2048 x 1536, 3 positions per
second, interpolated; see person_tracking.py) who stay in view for at least 5 s.
Camera: a window of 640 x 480 in that scene, which starts centred on the person. It
turns at SPEED window widths per second, starts DELAY_S after a command, and its
pictures arrive VIDEO_S late. A command in the standard's default scale (1 = the whole
turning range) moves it RANGE half windows, one in the field-of-view scale 1. The node
sees the person when the middle of the person is in the window, every 3rd of its 15
pictures per second.

  still  no control          old  the control until 2026-12-17        new  the present one,
                             with the node's person numbers (person_tracker) in the loop

Measures, mean over the persons: share of the time in view; share in the middle half of
the window; turns per minute. --dev: parts 1 and 2 of the day (FREE was chosen there),
otherwise parts 3 and 4. A simulation of the logic, not of any real camera.

Usage: python3 evaluation/ptz_simulation.py --out experiments/ptz_simulation_20261218 [--dev]
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "edge-node"), str(ROOT / "evaluation")]
from person_tracking import DATA, NOT_ONE_PERSON            # noqa: E402

W, H, FPS = 640, 480, 15
SPEED, DELAY_S, VIDEO_S = 1.0, 0.2, 0.3
RANGE = 6.0           # half windows: 180 degrees for a window of 60


def people(parts):
    out = []
    for p in parts:
        rows = defaultdict(list)
        with open(DATA / f"low_mot_part{p}.csv") as fh:
            for r in csv.reader(fh):
                if r[7] not in NOT_ONE_PERSON:
                    x, y, w, h = (float(v) for v in r[2:6])
                    rows[r[1]].append((int(r[0]) / 3.0, x + w / 2, y + h / 2, w, h))
        for s in rows.values():
            s = np.array(sorted(s))
            if s[-1, 0] - s[0, 0] >= 5:
                t = np.arange(s[0, 0], s[-1, 0], 1 / FPS)
                out.append(np.column_stack([t - t[0]] + [np.interp(t, s[:, 0], s[:, k]) for k in (1, 2, 3, 4)]))
    return out


def old_turn(box):
    """center_on_bbox(deadzone 0.15) and the loop's rule, as until 2026-12-17."""
    cx, cy = (box[0] + box[2]) / 2 / W, (box[1] + box[3]) / 2 / H
    pan = (cx - 0.5) * 2 if abs(cx - 0.5) > 0.075 else 0.0
    tilt = (0.5 - cy) * 2 if abs(cy - 0.5) > 0.075 else 0.0
    return (pan * RANGE, tilt * RANGE) if abs(pan) > 0.05 or abs(tilt) > 0.05 else None


def run(s, control):
    """One person, one strategy: (in view, in the middle, turns per minute)."""
    from person_tracker import PersonTracker
    from ptz_controller import PtzController
    now, tracker = [0.0], PersonTracker()
    ptz = PtzController({"protocol": "none"}, clock=lambda: now[0])
    cam = np.array(s[0, 1:3])
    goal, queue, views, box = cam.copy(), [], [], None
    seen = mid = turns = 0
    for k, (t, x, y, w, h) in enumerate(s):
        now[0] = t
        while queue and queue[0][0] <= t:                    # a new command replaces the last one
            goal = cam + queue.pop(0)[1]
        d = goal - cam
        step = SPEED * W / FPS
        cam = goal.copy() if np.hypot(*d) <= step else cam + d / np.hypot(*d) * step
        dx, dy = x - cam[0], y - cam[1]
        inside = abs(dx) < W / 2 and abs(dy) < H / 2
        seen += inside
        mid += abs(dx) < W / 4 and abs(dy) < H / 4
        views.append([W / 2 + dx - w / 2, H / 2 + dy - h / 2, W / 2 + dx + w / 2, H / 2 + dy + h / 2] if inside else None)
        if k % 3 == 0:
            j = k - int(round(VIDEO_S * FPS))
            box = views[j] if j >= 0 else None
        if control == "still" or (control == "old" and box is None) or (control == "new" and k % 3):
            continue
        turn = old_turn(box) if control == "old" else ptz.step(
            [{"bbox": box, "priority": "high"}] if box else [], [{"bbox": box, "class": 0}] if box else [],
            tracker, t, W, H)
        if turn:
            turns += 1
            queue.append((t + DELAY_S, np.array([turn[0] * W / 2, -turn[1] * H / 2])))
    return 100 * seen / len(s), 100 * mid / len(s), turns / (s[-1, 0] / 60), tracker.next_number - 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    S = people((1, 2) if a.dev else (3, 4))
    R = {"persons": len(S), "seconds": round(sum(s[-1, 0] for s in S))}
    for c in ("still", "old", "new"):
        m = np.array([run(s, c) for s in S])
        R[c] = dict(zip(("in_view", "in_the_middle", "turns_per_min", "numbers"), np.round(m.mean(0), 1).tolist()),
                    never_lost=round(100 * float((m[:, 0] >= 99.9).mean()), 1))
        print(c, R[c])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / ("dev.json" if a.dev else "test.json")).write_text(json.dumps(R, indent=1))
    print(R["persons"], "persons,", R["seconds"], "s")


if __name__ == "__main__":
    main()
