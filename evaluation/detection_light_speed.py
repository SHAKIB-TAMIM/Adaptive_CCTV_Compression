#!/usr/bin/env python3
"""How well does the node find moving objects at night, and fast ones?

CDnet-2014 marks every moving pixel by hand. Three of its sequences are on
disk: highway (day, fast cars), pedestrians (day, people walking) and
streetCornerAtNight (night street, cars and people). The evaluated node's own
per-frame logic runs on them (w3_event_recall.Runner, live_detect with the
low-light branch: enhancement and confidence 0.20 below a mean luma of 80):
15 analysed frames per second out of 30, the detector on every third of them,
regions kept alive in between.

Rules, fixed before the first run (2026-12-17):
  object    connected region of "moving" pixels (label 255) of at least 0.2 %
            of the frame, only where and while CDnet gives ground truth
  found     at least half of its pixels lie inside the node's regions in that
            frame (detections and, if nothing is tracked, the motion fallback)
  detected  stricter, only on frames where the detector runs, so that a region
            left over from an earlier object cannot count: at least half of its
            pixels inside this frame's own detections; iou50 = one detection box
            overlaps the object's box with IoU >= 0.5
  speed     how far its centre moves in 0.2 s, in % of the frame width per
            second: slow < 10, medium 10-30, fast > 30
  track     the same object over consecutive frames (bounding-box IoU >= 0.3);
            tracks of at least 0.5 s count as objects. Delay = time from the
            first frame of the track to the first frame in which it is found.
The night street is lit and its mean luma stays above 80, so the node's
low-light branch never switches on there; the last run forces it on.

Post hoc and small (three scenes, one of them at night): a check of the
detection on known footage, not a benchmark of YOLOv8n.

  python3 evaluation/detection_light_speed.py --out experiments/detection_light_speed_20261217
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(ROOT / "evaluation"))
import risk_features as rf  # noqa: E402
import w3_event_recall as rec  # noqa: E402

SRC_FPS, LOOP_FPS, STEP = 30.0, 15.0, 2
MIN_AREA, FOUND, LINK_IOU, MIN_TRACK_S = 0.002, 0.5, 0.3, 0.5
BINS = (("slow", 0, 10), ("medium", 10, 30), ("fast", 30, 1e9))
SCENES = {"highway": ("day", "cars"), "pedestrians": ("day", "people"), "streetCornerAtNight": ("night", "cars and people")}


def iou(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def objects(gt, min_px):
    n, lab, stats, cen = cv2.connectedComponentsWithStats((gt == 255).astype(np.uint8), connectivity=8)
    return [(lab == k, tuple(int(v) for v in (x, y, x + w, y + h)), tuple(cen[k]), int(a))
            for k in range(1, n) for x, y, w, h, a in [stats[k]] if a >= min_px]


def pct(values):
    return round(100 * sum(values) / len(values), 1) if values else None


def summary(obs):
    """found = the node's regions; detected / iou50 = the detector's own boxes."""
    own = [o for o in obs if o["own"] is not None]
    return {"object_frames": len(obs), "found_pct": pct([o["cover"] >= FOUND for o in obs]),
            "detector_object_frames": len(own), "detected_pct": pct([o["own"] >= FOUND for o in own]),
            "iou50_pct": pct([o["iou"] >= 0.5 for o in own])}


def picture(o):
    """The object at its largest: green = the node's regions, white = this
    frame's detections, blue / red = object found / missed."""
    v = cv2.imread(str(o["file"]))
    for boxes, colour in ((o["rois"], (0, 220, 0)), (o["dets"], (255, 255, 255)),
                          ([o["box"]], (255, 180, 0) if o["cover"] >= FOUND else (0, 0, 255))):
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(v, (int(x1), int(y1)), (int(x2), int(y2)), colour, 1)
    h, w = v.shape[:2]
    v = cv2.resize(v, (480, int(480 * h / w)), interpolation=cv2.INTER_CUBIC)
    cv2.putText(v, f"{o['file'].stem} {100 * o['area']:.1f}%", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return v


def run(scene, det, merge_rois, force_low_light=False, sheet=None):
    base = next((ROOT / "data/public/cdnet2014").glob(f"*/{scene}/{scene}"))
    first, last = (int(v) for v in (base / "temporalROI.txt").read_text().split())
    runner = rec.Runner("REF", 14, LOOP_FPS)
    tracks, live, dark, n, with_obj, fallback = [], [], 0, 0, 0, 0
    files = sorted((base / "input").glob("*.jpg"))
    for j, f in enumerate(files[::STEP]):
        frame = cv2.imread(str(f))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        own = []                                       # filled only when the detector runs

        def detect(_i):
            # live_detect uses the grey image for its mean only: 60 switches the branch on
            new = rf.live_detect(det, frame, np.full_like(gray, 60) if force_low_light else gray)
            own.append([tuple(r["bbox"]) for r in new])
            return new
        runner.step(j, frame, gray, detect, merge_rois)
        k = int(f.stem[2:])
        if not first <= k <= last:
            continue
        gt = cv2.imread(str(base / "groundtruth" / f"gt{k:06d}.png"), 0)
        h, w = gt.shape
        n += 1
        dark += float(gray.mean()) < 80
        rois = [tuple(r["bbox"]) for r in runner.rois]
        dets = own[0] if own else []
        inside, mine = np.zeros((h, w), bool), np.zeros((h, w), bool)
        for boxes, mask in ((rois, inside), (dets, mine)):
            for x1, y1, x2, y2 in boxes:
                mask[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = True
        fallback += bool(runner.rois) and all(r.get("class") == "motion" for r in runner.rois)
        obs = objects(gt, MIN_AREA * h * w)
        with_obj += bool(obs)
        nxt, used = [], set()
        for m, box, cen, area in obs:
            ob = {"j": j, "box": box, "cen": cen, "area": area / (h * w), "cover": float(inside[m].mean()),
                  "own": float(mine[m].mean()) if own else None,
                  "iou": max((iou(box, d) for d in dets), default=0.0),
                  "file": f, "rois": rois, "dets": dets}
            best = max((t for t in live if id(t) not in used), key=lambda t: iou(t[-1]["box"], box), default=None)
            if best is not None and iou(best[-1]["box"], box) >= LINK_IOU:
                used.add(id(best))
                best.append(ob)
                nxt.append(best)
            else:
                t = [ob]
                tracks.append(t)
                nxt.append(t)
        live = nxt
    d = 3                                              # 3 analysed frames = 0.2 s
    by = {b[0]: [] for b in BINS}
    for t in tracks:
        for i, o in enumerate(t):
            a, b = t[max(0, i - 1)], t[min(len(t) - 1, i + d - 1)]
            if b["j"] - a["j"] < d:
                a = t[max(0, i - d)]
            dt = (b["j"] - a["j"]) / LOOP_FPS
            if dt < d / LOOP_FPS:
                continue                               # too short to have a speed
            v = 100 * float(np.hypot(b["cen"][0] - a["cen"][0], b["cen"][1] - a["cen"][1])) / w / dt
            by[next(q for q, lo, hi in BINS if lo <= v < hi)].append(o)
    long = [t for t in tracks if len(t) >= MIN_TRACK_S * LOOP_FPS]
    delay = [next(((o["j"] - t[0]["j"]) / LOOP_FPS for o in t if o["cover"] >= FOUND), None) for t in long]
    got = [x for x in delay if x is not None]
    if sheet is not None:
        sheet += [picture(max(t, key=lambda o: o["area"])) for t in long]
    return {"light": SCENES[scene][0], "objects": SCENES[scene][1], "frames_with_gt": n,
            "frames_with_objects": with_obj, "dark_frames_pct": round(100 * dark / n, 1),
            "motion_fallback_frames_pct": round(100 * fallback / n, 1),
            **summary([o for t in tracks for o in t]), "by_speed": {k: summary(v) for k, v in by.items()},
            "tracks": len(long), "tracks_found": len(got),
            "tracks_detected": sum(any(o["own"] is not None and o["own"] >= FOUND for o in t) for t in long),
            "delay_s": {"median": round(st.median(got), 2), "p90": round(float(np.percentile(got, 90)), 2)} if got else None}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from detector import create_detector
    det = create_detector("yolo", str(ROOT / "models" / "yolov8n.pt"))
    merge_rois, _ = rec._live_fns()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for s in SCENES:
        sheet = []
        res[s] = run(s, det, merge_rois, sheet=sheet)
        if sheet:
            sheet += [np.zeros_like(sheet[0])] * (-len(sheet) % 4)
            cv2.imwrite(str(out / f"{s}.jpg"), np.vstack([np.hstack(sheet[i:i + 4]) for i in range(0, len(sheet), 4)]))
        print(s, json.dumps(res[s]), flush=True)
    res["streetCornerAtNight, low-light branch forced on"] = r = run("streetCornerAtNight", det, merge_rois, force_low_light=True)
    print("night, forced low-light branch:", json.dumps(r))
    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
