#!/usr/bin/env python3
"""
Is the camera really fixed in each ROI-coding scene? (claims C23, C93)

scene_adaptivity.py calls a clip static when the translation between
neighbouring sampled frames is small. A car driving straight ahead passes that
test: the picture expands around its centre, so the mean translation is close
to zero. This check measures what the test cannot see. For the DEV and TEST
segment of every scene it

  * samples a frame every 0.5 s, masks the persons and vehicles YOLOv8n finds
    (so that a person filling the frame cannot pass for the background) and
    matches the SIFT features of the rest;
  * fits a similarity transform (shift + rotation + scale) with RANSAC;
  * splits the segment into shots where neighbouring samples share no
    transform at all (a cut to another view);
  * "drift": the transform from the shot's first frame to each of its samples,
    as the largest displacement of a frame corner, in % of the frame width. A
    fixed camera stays near 0 for the whole shot;
  * "zoom": the median scale change per second between neighbouring samples
    (forward or backward motion of the camera, or a zoom).

A segment is fixed when, in every shot, at least 95 % of the samples match the
shot's first frame and 95 % of those drift by less than 1 % of the width.

With --c23 it checks the 14 clips on which the static-camera test was scored
(w2_static_detect_eval.py, first 600 frames as there), whose labels were set by
hand.

With --ucf it screens the UCF-Crime shots that the same test kept for the risk
calibration (C73). Their videos are not on disk, but their cached features hold
the mean optical-flow vector of the whole picture: a shot is suspect when its
median reaches that of the drifting clip day_person. Dense traffic in front of
a fixed camera can reach it too, so this is an upper bound for such motion.

Usage:
  python3 evaluation/camera_motion_check.py --out experiments/camera_motion_20261216
  python3 evaluation/camera_motion_check.py --out experiments/camera_motion_20261216 --c23
  python3 evaluation/risk_features.py video --videos data/thesis_clips/day_person.mp4 \\
      --out experiments/camera_motion_20261216/ref_features
  python3 evaluation/camera_motion_check.py --out experiments/camera_motion_20261216 --ucf
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OLD = ROOT / "experiments" / "g1_calibration_20261117" / "segments"
NEW = ROOT / "experiments" / "new_scenes_20261211" / "run" / "segments"
STEP_S = 0.5            # seconds between sampled frames
MIN_INLIERS = 12        # a transform with fewer supporting features is "no match"
MASK = {0, 1, 2, 3, 5, 7}   # COCO person, bicycle, car, motorcycle, bus, truck
MASK_PAD = 0.10         # masked boxes are enlarged by this share on each side
MATCH_SHARE = 0.95      # share of samples that must match the first frame
DRIFT_PCT = 1.0         # corner displacement limit, % of the frame width
MAX_SIDE = 1280         # larger frames are scaled down (the 4K prototype clips)


def samples(path, yolo, max_frames=None):
    """(grey frame, background mask) every STEP_S seconds, decoded in order."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    every = max(1, round(fps * STEP_S))
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok or i == max_frames:
            break
        if i % every == 0:
            s = MAX_SIDE / max(frame.shape[:2])
            if s < 1:
                frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mask = np.full(grey.shape, 255, np.uint8)
            res = yolo(frame, conf=0.20, verbose=False)[0].boxes
            for (x1, y1, x2, y2), c in zip(res.xyxy.tolist(), res.cls.tolist()):
                if int(c) in MASK:
                    px, py = MASK_PAD * (x2 - x1), MASK_PAD * (y2 - y1)
                    mask[max(0, int(y1 - py)):int(y2 + py) + 1,
                         max(0, int(x1 - px)):int(x2 + px) + 1] = 0
            out.append((grey, mask))
        i += 1
    cap.release()
    return out, fps, i, every / fps


def features(sift, grey, mask):
    # Night scenes: stretch the contrast, so that dark structure gives features.
    return sift.detectAndCompute(cv2.createCLAHE(3.0, (8, 8)).apply(grey), mask)


def transform(a, b):
    """Similarity transform a -> b: (matrix, inliers), or None without support."""
    (ka, da), (kb, db) = a, b
    if da is None or db is None or len(ka) < 2 or len(kb) < 2:
        return None
    good = [m[0] for m in cv2.BFMatcher().knnMatch(da, db, k=2)
            if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < MIN_INLIERS:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(0)
    M, ok = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC,
                                        ransacReprojThreshold=3.0, maxIters=5000)
    if M is None or int(ok.sum()) < MIN_INLIERS:
        return None
    return M, int(ok.sum()), len(good)


def corner_shift_pct(M, w, h):
    c = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    moved = c @ M[:, :2].T + M[:, 2]
    return float(np.linalg.norm(moved - c, axis=1).max() / w * 100)


def check(path, yolo, max_frames=None):
    frames, fps, n, dt = samples(path, yolo, max_frames)
    h, w = frames[0][0].shape
    sift = cv2.SIFT_create(nfeatures=3000)
    f = [features(sift, g, m) for g, m in frames]
    step = [transform(f[k - 1], f[k]) for k in range(1, len(f))]
    starts = [0] + [k for k, t in enumerate(step, 1) if t is None]
    shots = []
    for s, e in zip(starts, starts[1:] + [len(f)]):
        if e - s < 2:           # a single sample says nothing about motion
            shots.append({"samples": [s, e], "fixed": None})
            continue
        ts = [transform(f[s], f[k]) for k in range(s + 1, e)]
        drift = [corner_shift_pct(t[0], w, h) for t in ts if t]
        share = len(drift) / len(ts)
        p95 = float(np.percentile(drift, 95)) if drift else None
        shots.append({"samples": [s, e], "start_s": rnd(s * dt), "matched_share": rnd(share),
                      "drift_pct_median": rnd(np.median(drift)) if drift else None,
                      "drift_pct_p95": rnd(p95),
                      "drift_pct_max": rnd(max(drift)) if drift else None,
                      "fixed": bool(share >= MATCH_SHARE and p95 is not None
                                    and p95 < DRIFT_PCT)})
    zoom = [(float(np.hypot(t[0][0, 0], t[0][1, 0])) ** (1 / dt) - 1) * 100
            for t in step if t]
    judged = [s for s in shots if s["fixed"] is not None]
    return {"frames": n, "fps": round(fps, 3), "size": [w, h], "samples": len(f),
            "cuts": len(shots) - 1, "shots": shots,
            "zoom_pct_per_s_median": rnd(np.median(zoom)) if zoom else None,
            "fixed": bool(judged) and all(s["fixed"] for s in judged)}


def rnd(x):
    return None if x is None else round(float(x), 3)


def static_test_clips(yolo, out):
    """The static-camera test's verdict against the measured camera motion (C23)."""
    import csv
    from w2_static_detect_eval import CLIPS
    said = {r["clip"]: r["predicted"] for r in csv.DictReader(
        open(ROOT / "experiments" / "phase2_w2w3_20261116" / "static_detection.csv"))}
    rows = []
    for rel, label in CLIPS:
        name = Path(rel).name
        r = check(ROOT / rel, yolo, max_frames=600)
        worst = max((s["drift_pct_p95"] for s in r["shots"]
                     if s.get("drift_pct_p95") is not None), default=None)
        truth = "static" if r["fixed"] else "moving"
        rows.append({"clip": name, "hand_label": label, "test_verdict": said[name],
                     "measured": truth, "test_correct": said[name] == truth,
                     "cuts": r["cuts"], "worst_shot_drift_pct_p95": worst,
                     "zoom_pct_per_s": r["zoom_pct_per_s_median"], "detail": r})
        print(f"{name:34s} label {label:7s} test {said[name]:7s} measured {truth:7s} "
              f"drift p95 {worst} %  zoom {r['zoom_pct_per_s_median']} %/s  cuts {r['cuts']}", flush=True)
    n = sum(r["test_correct"] for r in rows)
    (out / "static_test_clips.json").write_text(json.dumps(
        {"test_correct": n, "n": len(rows), "clips": rows}, indent=1))
    print(f"static-camera test correct on {n}/{len(rows)}")


def ucf_screen(out):
    """UCF-Crime shots kept as static whose whole picture moves like day_person."""
    import sys
    sys.path.insert(0, str(ROOT / "edge-node"))
    import risk_calibration as rc

    def vector(df, meta, a, b):       # median |mean flow vector|, 320-px picture, px/s
        d = df.iloc[a + 1:b]
        return float(np.median(d.fmean * d.fcoh)) * meta["src_fps"] / meta["step"]

    meta, df, _, _ = rc.load(out / "ref_features" / "day_person.json.gz")
    limit = vector(df, meta, 0, len(df))
    n = total = 0
    suspect = []
    for path in sorted((ROOT / "experiments" / "risk_calibration_20261206" / "features").glob("*.json.gz")):
        meta, df, _, shifts = rc.load(path)
        for s in rc.shots(meta, df, shifts):
            if s["keep"]:
                n, total = n + 1, total + s["dur"]
                v = vector(df, meta, s["a"], s["b"])
                if v >= limit:
                    suspect.append({"video": meta["name"], "start_s": rnd(s["t0"]),
                                    "dur_s": rnd(s["dur"]), "flow_vector_px_per_s": rnd(v)})
    sec = sum(s["dur_s"] for s in suspect)
    res = {"limit_px_per_s": rnd(limit), "static_shots": n, "hours": round(total / 3600, 2),
           "suspect_shots": len(suspect), "suspect_s": rnd(sec),
           "suspect_share_of_time_pct": round(100 * sec / total, 2), "suspect": suspect}
    (out / "ucf_static_shots.json").write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != "suspect"}, [s["video"] for s in suspect])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--c23", action="store_true",
                   help="check the 14 clips of the static-camera test instead of the ROI scenes")
    p.add_argument("--ucf", action="store_true",
                   help="screen the UCF-Crime shots kept for the risk calibration (cached features)")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.ucf:
        ucf_screen(out)
        return
    from ultralytics import YOLO
    yolo = YOLO(str(ROOT / "models" / "yolov8n.pt"))
    if a.c23:
        static_test_clips(yolo, out)
        return
    res = {}
    for group, d in (("original", OLD), ("new", NEW)):
        for path in sorted(d.glob("*.mp4")):
            scene, split = path.stem.split("__")
            r = check(path, yolo)
            res.setdefault(scene, {"group": group})[split] = r
            worst = max((s["drift_pct_p95"] for s in r["shots"]
                         if s.get("drift_pct_p95") is not None), default=None)
            print(f"{scene:13s} {split:4s} {'fixed ' if r['fixed'] else 'MOVING'} "
                  f"cuts {r['cuts']}  worst shot drift p95 {worst} %  "
                  f"zoom {r['zoom_pct_per_s_median']} %/s", flush=True)
    doc = {"step_s": STEP_S, "min_inliers": MIN_INLIERS, "masked_coco_classes": sorted(MASK),
           "rule": f"fixed: in every shot >= {MATCH_SHARE:.0%} of the samples match the "
                   f"shot's first frame and the 95th percentile of the drift is "
                   f"< {DRIFT_PCT} % of the width", "scenes": res}
    (out / "results.json").write_text(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
