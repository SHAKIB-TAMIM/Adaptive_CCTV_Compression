#!/usr/bin/env python3
"""
G1 (tasks 5.6 subset + 2.16): calibrate the NORMAL-state native-ROI offsets
on >=5 static scenes, with a held-out test segment per scene, and evaluate
the RateAllocator-driven offsets as their own method.

Scenes (all classified static by scene_adaptivity, but day_person and night are
filmed by moving cameras, found 2026-12-16: claims C93 / C94; all contain objects):
  CDnet highway / pedestrians / streetCornerAtNight, UCF-Crime Fighting002 /
  Normal_015 / Normal_050, thesis day_person / night (portrait 4K -> 720 px
  wide). Each scene is split into a DEV segment (calibration) and a disjoint
  later TEST segment (reporting), both lossless.

Arms (x265 medium, CRF ladder, GOP 300 / scenecut off for all non-uniform
arms; ROI via native_roi_encoder --mode graph, 15-frame ROI windows):
  A0-uniform                       GOP 60, default scenecut (phase4 A)
  S3[qh,qbg]                       fixed offsets, q_med = q_high / 2,
                                   background offset on all windows
  S5-allocator[qbg]                per-region offsets from RateAllocator
                                   (evaluation/rate_allocator.py) per window
  S4-composite                     task 2.10: cached temporal-median
                                   background (10 s refresh) + live ROI
                                   pixels, encoded GOP 300 (no offsets);
                                   scored against the ORIGINAL frames
  S1-longgop                       uniform with the ROI arms' GOP 300 /
                                   scenecut off (separates the GOP effect)
Baselines (tasks 3.6 / 3.7; same encoder settings and ROI mechanism as S3,
only the ROI decision differs):
  B-det[q]                         naive detector ROI: every detected box
                                   (any class) gets offset q, no background
                                   offset
  C-zone[qh,qbg]                   fixed activity zone instead of detections:
                                   16 px cells covered by a DEV-segment box
                                   in >= 2 % of DEV frames, as <= 8
                                   rectangles, every frame; S3 offsets
  C-center[qh,qbg]                 fixed centre rectangle (middle half of
                                   width and height); S3 offsets
Smart-codec emulation (weakness review, 2026-12-08; protocol in
experiments/smartcodec_20261208/PREREGISTRATION.md):
  M-motion[v,qh,qbg]               camera-side motion ROI instead of
                                   detections: per-frame foreground boxes of
                                   a MOG2 background model with variance
                                   threshold v (motion_boxes); S3's offset
                                   scheme, GOP 300 and ROI mechanism.
                                   Smart codecs (Zipstream, H.265+) pair a
                                   long GOP with motion-driven ROI.
Protected motion (2026-12-17):
  P-protect[qh,qbg]                S3, and every moving area (the node's
                                   motion_regions.MotionRegions) keeps normal
                                   quality, so that an object the detector
                                   misses does not get the background offset
Tighter regions (2026-12-17):
  T-tight[qh,qbg,w,m,g]            S3 with the regions drawn closer around the
                                   objects: w frames per region update (S3: 15),
                                   regions at least m px wide and high (S3: 64,
                                   padding m/8 instead of 8, up to 24 regions
                                   instead of 8), x265 quantisation groups of
                                   g px (S3: x265's default, 32)
  TP-tight[...]                    the same with the protected motion of P
Still areas held (2026-12-17):
  H-hold[qh,qbg,g]                 the node's still_hold before the encoder: what
                                   is not new is not sent again (detected boxes,
                                   the moving areas and every visible change are
                                   live), GOP g frames, S3's offsets; qh0,qbg0 =
                                   one quality everywhere, as the node records
  L-gop[g]                         uniform with GOP g, scenecut off
ROI-PSNR always uses the real detection boxes, whatever the arm encoded.

Stage dev:   grid over S3 offsets on DEV segments -> ROI/global BD-rates.
Stage test:  A0 + chosen S3 + S5-allocator (+ S1 long-GOP) on TEST segments.
BD: validate_bd.bd_rate_independent (>=4 points inside >=1 dB overlap).

Usage:
  python3 evaluation/g1_calibration.py --stage dev  --out experiments/g1_calibration_20261117
  python3 evaluation/g1_calibration.py --stage test --out ... --qh -0.10 --qbg 0.05
  python3 evaluation/g1_calibration.py --stage dev --out ... --arms "A0-uniform;B-det[q-0.05]"
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ROOT / "edge-node"))

W2 = ROOT / "experiments" / "phase2_w2w3_20261116" / "sources"
UCF = ROOT / "data" / "public" / "ucf_crime"
TC = ROOT / "data" / "thesis_clips"
# name: (source, scale filter or None, dev frames [a,b), test frames [a,b))
SCENES = {
    "highway":      (W2 / "cdnet_highway.mp4", None, (0, 450), (600, 1500)),
    "pedestrians":  (W2 / "cdnet_pedestrians.mp4", None, (0, 450), (450, 1099)),
    "streetCorner": (W2 / "cdnet_streetCornerAtNight.mp4", None, (900, 1350), (2400, 3300)),
    "ucf_fight":    (UCF / "Abnormal/Fighting002_x264.mp4", None, (0, 450), (1200, 2100)),
    "ucf_normal15": (UCF / "Normal/Normal_Videos_015_x264.mp4", None, (0, 200), (200, 480)),
    "ucf_normal50": (UCF / "Normal/Normal_Videos_050_x264.mp4", None, (0, 450), (2000, 2900)),
    "day_person":   (TC / "day_person.mp4", "scale=720:-2:flags=area", (0, 150), (480, 974)),
    "night":        (TC / "night.mp4", "scale=720:-2:flags=area", (0, 150), (300, 607)),
}
# --scenes new: the scenes added on 2026-12-11 (tasks 3.1 / 3.2, the coverage
# rule's test; experiments/new_scenes_20261211/PROTOCOL.md). Same recipe,
# fixed before any of them was encoded: DEV [0, 450), TEST [600, min(n, 1500)).
# MEVA 1080p is scaled to 720 lines, the resolution of the existing 1080p-sourced
# scenes (day_person / night).
NEW = ROOT / "experiments" / "new_scenes_20261211" / "sources"
MEVA720 = "scale=-2:720:flags=area"
SCENE_SETS = {
    "g1": SCENES,
    "new": {
        "pets2006":     (NEW / "cdnet_PETS2006.mp4", None, (0, 450), (600, 1200)),
        "winterStreet": (NEW / "cdnet_winterStreet.mp4", None, (0, 450), (600, 1500)),
        "meva_G328":    (NEW / "meva_G328.mp4", MEVA720, (0, 450), (600, 1500)),
        "meva_G339":    (NEW / "meva_G339.mp4", MEVA720, (0, 450), (600, 1500)),
        "meva_G424":    (NEW / "meva_G424.mp4", MEVA720, (0, 450), (600, 1500)),
        "meva_G436":    (NEW / "meva_G436.mp4", MEVA720, (0, 450), (600, 1500)),
    },
}
CRFS = [20, 24, 28, 32, 36, 40]
CODEC = "libx265"        # --codec: libx265 (G1 / baselines) or libx264 (codec matrix, 3.8)
PRESET = "medium"        # --preset of the arms' encodes (every result up to C107; the node uses veryfast)
MAP_FRAMES = 20          # --map-frames: frames per segment for the Faster R-CNN mAP (4.1: 100)
GRID_QH = [-0.05, -0.10, -0.20]
GRID_QBG = [0.0, 0.05, 0.15]
COLOR = ["-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-color_range", "tv"]


def seg_path(out, scene, split):
    return out / "segments" / f"{scene}__{split}.mp4"


def make_segment(out, scene, split):
    src, scale, dev, test = SCENES[scene]
    a, b = dev if split == "dev" else test
    dst = seg_path(out, scene, split)
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = f"trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS"
    if scale:
        vf += "," + scale
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
                    "-vf", vf, "-an", "-c:v", "libx264", "-qp", "0", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", str(dst)], check=True)
    return dst


def ensure_cache(out, scene, split):
    from phase4_sota import build_box_cache, MODEL_PATH
    from detector import create_detector
    cp = out / "caches" / f"{scene}__{split}.json"
    cp.parent.mkdir(parents=True, exist_ok=True)
    if not cp.exists():
        build_box_cache(seg_path(out, scene, split), cp, create_detector("yolo", str(MODEL_PATH)))
    return cp


# ── baselines B / C: the boxes an arm encodes with (tasks 3.6 / 3.7) ─────
ZONE_CELL = 16          # px
ZONE_MIN_FRAC = 0.02    # cell active in >= 2 % of DEV frames


def activity_zone(dev_cache, w, h, cell=ZONE_CELL, min_frac=ZONE_MIN_FRAC):
    """Fixed zone learnt once from the DEV segment's detections (what an
    installer would draw over walkways / roads): cells covered by a box in
    >= min_frac of DEV frames, as the bounding boxes of their connected
    regions, merged to <= 8 rectangles. Returns (rects, area fraction)."""
    import cv2
    import numpy as np
    import native_roi_encoder as nre
    frames = json.loads(Path(dev_cache).read_text())
    ny, nx = -(-h // cell), -(-w // cell)
    occ = np.zeros((ny, nx))
    for f in frames:
        m = np.zeros((ny, nx), bool)
        for b in f["boxes"]:
            x1, y1, x2, y2 = b["bbox"]
            x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
            y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
            if x2 > x1 and y2 > y1:
                m[y1 // cell:-(-y2 // cell), x1 // cell:-(-x2 // cell)] = True
        occ += m
    mask = (occ / max(1, len(frames)) >= min_frac).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = [{"bbox": [int(x * cell), int(y * cell), int(min(w, (x + bw) * cell)),
                       int(min(h, (y + bh) * cell))], "priority": "high"}
             for x, y, bw, bh, _ in stats[1:n]]
    if not comps:
        return [], 0.0
    rects = nre.merge_boxes(comps, 8, 0, w, h, 64)
    cover = np.zeros((h, w), bool)
    for x1, y1, x2, y2, _ in rects:
        cover[y1:y2, x1:x2] = True
    return [r[:4] for r in rects], round(float(cover.mean()), 4)


def derived_cache(cache, kind):
    """Cache file an arm encodes with: 'det' = the detections, every class
    weighted equally (priority high); 'zone' / 'center' = the same fixed
    rectangles on every frame. Written next to the run (atomic, shared by
    parallel workers); the scored ROI stays the original detections."""
    import native_roi_encoder as nre
    cache = Path(cache)
    out = cache.parent.parent                   # <out>/caches/<scene>__<split>.json
    scene, split = cache.stem.rsplit("__", 1)
    dst = out / "derived_caches" / f"{scene}__{split}__{kind}.json"
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    frames = json.loads(cache.read_text())
    if kind.startswith("motion"):               # motion<var>: camera-side motion ROI
        w, h, _, _ = nre.probe(str(seg_path(out, scene, split)))
        data, st = motion_boxes(scene, split, seg_path(out, scene, split), w, h, int(kind[6:]))
        assert len(data) == len(frames), (scene, split, len(data), len(frames))
        sp = out / "derived_caches" / f"{scene}__{split}__{kind}.stats.json"
        sp.write_text(json.dumps(st))
    elif kind == "protect":                     # detections + the node's moving areas
        moving = node_motion(scene, split, seg_path(out, scene, split))
        assert len(moving) == len(frames), (scene, split, len(moving), len(frames))
        data = [{"frame_idx": f["frame_idx"],
                 "boxes": f["boxes"] + [{"bbox": b, "priority": "protect", "class": -1} for b in m]}
                for f, m in zip(frames, moving)]
    elif kind == "det":
        data = [{"frame_idx": f["frame_idx"],
                 "boxes": [dict(b, priority="high") for b in f["boxes"]]} for f in frames]
    else:
        w, h, _, _ = nre.probe(str(seg_path(out, scene, split)))
        if kind == "center":
            rects, frac = [[w // 4, h // 4, w - w // 4, h - h // 4]], 0.25
        else:
            rects, frac = activity_zone(out / "caches" / f"{scene}__dev.json", w, h)
            if not rects:                       # no DEV activity: fall back to the centre
                rects, frac = [[w // 4, h // 4, w - w // 4, h - h // 4]], 0.25
        zb = [{"bbox": list(r), "priority": "high", "class": -1} for r in rects]
        data = [{"frame_idx": f["frame_idx"], "boxes": zb} for f in frames]
        zp = out / "derived_caches" / f"{scene}__{split}__{kind}.zone.json"
        zp.write_text(json.dumps({"rects": rects, "area_frac": frac, "size": [w, h],
                                  "cell": ZONE_CELL, "min_frac": ZONE_MIN_FRAC}))
    tmp = dst.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, dst)
    return dst


# ── smart-codec emulation: camera-side motion ROI (weakness review) ──────
MOTION_W = 320            # px, analysis width (the node's motion measure works at 320 px)
MOTION_WARM = 150         # source frames before the segment that warm the model up
MOTION_MIN_FRAC = 0.001   # foreground component >= 0.1 % of the analysed frame


def motion_boxes(scene, split, seg, w, h, var=16):
    """Per-frame motion ROI as a camera's encoder would find it, without a
    detector: OpenCV MOG2 background model (history 500, the default; variance
    threshold var, default 16; shadows off) on the frame resized to <= 320 px wide, warmed
    up on the MOTION_WARM source frames before the segment (the segment's own
    first frames when it starts at frame 0); foreground mask opened 3 x 3 and
    dilated 3 x 3 twice; connected components >= MOTION_MIN_FRAC of the frame
    become boxes, scaled to the segment size. Causal after the warm-up.
    Returns (cache entries, stats)."""
    import math
    import cv2
    import numpy as np
    src, scale, dev, test = SCENES[scene]
    a = (dev if split == "dev" else test)[0]
    sw = min(MOTION_W, w)
    sh = max(1, int(round(h * sw / w)))
    small = (lambda f: f) if sw == w else \
        (lambda f: cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA))
    mog = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=var, detectShadows=False)
    if a > 0:                                   # the camera was running before the clip
        vf = (f"trim=start_frame={max(0, a - MOTION_WARM)}:end_frame={a},"
              f"setpts=PTS-STARTPTS" + (f",{scale}" if scale else ""))
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-vf", vf, "-an",
                              "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                             stdout=subprocess.PIPE)
        while True:
            buf = p.stdout.read(w * h * 3)
            if len(buf) < w * h * 3:
                break
            mog.apply(small(np.frombuffer(buf, np.uint8).reshape(h, w, 3)))
        p.stdout.close()
        p.wait()
    else:
        cap = cv2.VideoCapture(str(seg))
        for _ in range(MOTION_WARM):
            ok, f = cap.read()
            if not ok:
                break
            mog.apply(small(f))
        cap.release()
    k3 = np.ones((3, 3), np.uint8)
    min_area = MOTION_MIN_FRAC * sw * sh
    cap = cv2.VideoCapture(str(seg))
    data, cover, any_box, i = [], [], 0, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fg = mog.apply(small(f))
        fg = cv2.dilate(cv2.morphologyEx(fg, cv2.MORPH_OPEN, k3), k3, iterations=2)
        n, _, st, _ = cv2.connectedComponentsWithStats((fg > 0).astype(np.uint8), connectivity=8)
        boxes, m = [], np.zeros((sh, sw), bool)
        for x, y, bw, bh, area in st[1:n]:
            if area < min_area:
                continue
            m[y:y + bh, x:x + bw] = True
            boxes.append({"bbox": [int(x * w / sw), int(y * h / sh),
                                   min(w, math.ceil((x + bw) * w / sw)),
                                   min(h, math.ceil((y + bh) * h / sh))],
                          "priority": "high", "class": -1})
        data.append({"frame_idx": i, "boxes": boxes})
        cover.append(float(m.mean()))
        any_box += bool(boxes)
        i += 1
    cap.release()
    return data, {"frames": i, "frames_with_motion": any_box,
                  "mean_box_cover": round(float(np.mean(cover)) if cover else 0.0, 4),
                  "analysis_size": [sw, sh], "warm_frames": MOTION_WARM, "warm_from_source": a > 0,
                  "min_frac": MOTION_MIN_FRAC, "var_threshold": var}


def warm_motion(scene, split, seg, w, h, fps, hold=None):
    """(MotionRegions, step): the node's motion analysis at its 15 fps loop
    (every step-th source frame), its background model warmed up on the source
    before the segment (on the segment's own start when it begins at frame 0);
    `hold` (StillHold) sees the same frames, without detections."""
    from motion_regions import MotionRegions
    src, scale, dev, test = SCENES[scene]
    a = (dev if split == "dev" else test)[0]
    step = max(1, int(round(fps / 15)))
    m = MotionRegions(fps / step)
    warm = raw_frames(seg, w, h, "yuv420p", n=MOTION_WARM) if a == 0 else raw_frames(
        src, w, h, "yuv420p", f"trim=start_frame={max(0, a - 2 * MOTION_WARM)}:end_frame={a},setpts=PTS-STARTPTS"
        + (f",{scale}" if scale else ""))
    for i, f in enumerate(warm):
        if i % step == 0:
            m.update(f[:h])
        if hold is not None:
            hold.apply(f, m.mask, (), whole=m.whole)
    return m, step


def raw_frames(path, w, h, fmt, vf=None, n=None):
    """Decoded frames as arrays of w columns ("gray": h rows, "yuv420p": h * 3 / 2)."""
    import numpy as np
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)] + (["-vf", vf] if vf else []) + \
          (["-frames:v", str(n)] if n else []) + ["-an", "-f", "rawvideo", "-pix_fmt", fmt, "-"]
    size = w * h if fmt == "gray" else w * h * 3 // 2
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(-1, w)
    p.stdout.close()
    p.wait()


def node_motion(scene, split, seg):
    """Moving areas per frame as the node finds them (frames between two
    analysed ones keep the last result)."""
    import native_roi_encoder as nre
    w, h, fps, _ = nre.probe(str(seg))
    m, step = warm_motion(scene, split, seg, w, h, fps)
    out, last = [], []
    for i, g in enumerate(raw_frames(seg, w, h, "gray")):
        if i % step == 0:
            last = m.update(g)
        out.append(last)
    return out


def held_segment(out, scene, split, gop):
    """The segment as the node hands it to the encoder: still_hold on every
    frame, refreshed whole at each key frame. Lossless file plus statistics,
    made once per segment."""
    import numpy as np
    import native_roi_encoder as nre
    from still_hold import StillHold
    seg = seg_path(out, scene, split)
    dst = out / "held" / f"{scene}__{split}__g{gop}.mp4"
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    w, h, fps, n = nre.probe(str(seg))
    boxes = [[b["bbox"] for b in f["boxes"]]
             for f in json.loads((out / "caches" / f"{scene}__{split}.json").read_text())]
    hold = StillHold(w, h, fps)
    m, step = warm_motion(scene, split, seg, w, h, fps, hold)
    tmp = Path(str(dst) + f".tmp{os.getpid()}.mp4")
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}",
                          "-r", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-qp", "0", "-preset", "veryfast",
                          "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
    live, whole, ms = [], 0, []
    for i, f in enumerate(raw_frames(seg, w, h, "yuv420p")):
        if i % step == 0:
            m.update(f[:h])
        if i % gop == 0:
            hold.reset()
        t = time.perf_counter()
        o = hold.apply(f, m.mask, boxes[i], whole=m.whole)
        ms.append(1000 * (time.perf_counter() - t))
        live.append(hold.live)
        whole += m.whole
        p.stdin.write(o.tobytes())
    p.stdin.close()
    if p.wait() != 0 or len(live) != n:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"held segment failed: {scene} {split}")
    Path(str(dst) + ".json").write_text(json.dumps({
        "live_share": round(float(np.mean(live)), 4), "whole_share": round(whole / n, 4),
        "ms_per_frame": round(float(np.median(ms)), 2), "block": hold.block, "gop": gop}))
    os.replace(tmp, dst)
    return dst


# ── RateAllocator -> per-region qoffsets (task 2.16) ─────────────────────
def allocator_offsets(rects, frame, q_bg, w, h):
    """Map RateAllocator per-region rate shares to libx265 qoffsets.

    Rate-density ratio d_i / d_bg (kbps per pixel, ROI vs background) is
    converted with the standard rate-QP slope (rate halves per +6 QP):
        dQP_i = -6 * log2(d_i / d_bg),  qoffset_i = q_bg + dQP_i / 51,
    clipped to [-0.30, q_bg]. The background keeps the calibrated q_bg.
    """
    import math
    from rate_allocator import RateAllocator, RegionOfInterest
    ra = RateAllocator(total_budget_kbps=1000, resolution=(w, h))
    rois = [RegionOfInterest(bbox=[r[0], r[1], r[2], r[3]], priority=r[4]) for r in rects]
    alloc = ra.allocate(rois, frame, "normal")
    bg_area = max(1, w * h - sum((r[2] - r[0]) * (r[3] - r[1]) for r in rects))
    d_bg = max(alloc["bg_target_kbps"], 1e-3) / bg_area
    # allocate() sorts ROIs by priority; match them back by bbox
    by_box = {tuple(x["bbox"]): x for x in alloc["rois"]}
    qs = []
    for r in rects:
        x = by_box.get((r[0], r[1], r[2], r[3]))
        area = max(1, (r[2] - r[0]) * (r[3] - r[1]))
        d = max(x["target_kbps"], 1e-3) / area if x else d_bg
        q = q_bg - 6.0 * math.log2(d / d_bg) / 51.0
        qs.append(round(max(-0.30, min(q_bg, q)), 4))
    return qs


def encode_allocator(src, cache, dst, crf, q_bg):
    """Graph-mode encode where each window's ROI offsets come from the
    RateAllocator run on that window's middle frame."""
    import math
    import cv2
    import native_roi_encoder as nre
    w, h, fps, n = nre.probe(str(src))
    frames_boxes = nre.load_cache(str(cache), n)
    win = 15
    n_win = math.ceil(n / win)
    cap = cv2.VideoCapture(str(src))
    lines = [f"[0:v]split={n_win}" + "".join(f"[s{i}]" for i in range(n_win))]
    labels, manifest = [], []
    for i in range(n_win):
        a, b = i * win, min((i + 1) * win, n)
        boxes = [bx for f in range(a, b) for bx in frames_boxes[f]]
        rects = nre.merge_boxes(boxes, 8, 8, w, h, 64) if boxes else []
        f = []
        if rects:
            cap.set(cv2.CAP_PROP_POS_FRAMES, (a + b) // 2)
            ok, frame = cap.read()
            qs = allocator_offsets(rects, frame if ok else None, q_bg, w, h) \
                if ok else [q_bg] * len(rects)
            for (x1, y1, x2, y2, _), q in zip(rects, qs):
                f.append(f"addroi=x={x1}:y={y1}:w={x2 - x1}:h={y2 - y1}:qoffset={q}")
            manifest.append({"window": i, "qoffsets": qs})
        f.append(f"addroi=x=0:y=0:w=iw:h=ih:qoffset={q_bg}")
        lines.append(f"[s{i}]trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS,"
                     + ",".join(f) + f"[w{i}]")
        labels.append(f"[w{i}]")
    cap.release()
    lines.append("".join(labels) + f"concat=n={n_win}:v=1:a=0,setpts=N/({fps:.6f}*TB)[out]")
    gfile = Path(str(dst) + ".graph.txt")
    gfile.write_text(";\n".join(lines))
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
           "-filter_complex_script", str(gfile), "-map", "[out]", "-r", f"{fps:.6f}",
           "-frames:v", str(n), "-an", "-c:v", "libx265", "-preset", PRESET,
           "-crf", str(crf), "-g", "300", "-keyint_min", "150", "-pix_fmt", "yuv420p",
           "-x265-params", "scenecut=0:open-gop=0:log-level=error"] + COLOR + [str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"allocator encode rc={r.returncode}: {r.stderr[-500:]}")
    Path(str(dst) + ".alloc.json").write_text(json.dumps(manifest))
    gfile.unlink()


def build_composite(src, cache, dst, refresh_s=10.0, samples=25, pad=8):
    """Task 2.10 (storage-tier option): codec-independent composite.
    Background = per-pixel temporal median of frames sampled from the
    PREVIOUS refresh window (causal; first window uses its first frame),
    refreshed every refresh_s. ROI pixels (YOLO boxes + pad) come from the
    live frame. Written losslessly; the encoder then sees a static background."""
    import cv2
    import numpy as np
    n_src = probe_n(src)[0]
    # Parallel workers share one composite per segment: only a COMPLETE file
    # counts (it is written to a private temp name and renamed atomically;
    # a half-written file seen by a second worker broke 25 test encodes).
    if Path(dst).exists():
        try:
            if probe_n(dst)[0] == n_src:
                return
        except Exception:
            pass
    tmp = Path(str(dst) + f".tmp{os.getpid()}.mp4")
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    boxes = [f["boxes"] for f in json.loads(Path(cache).read_text())]
    win = max(1, int(round(refresh_s * fps)))
    step = max(1, win // samples)
    p = subprocess.Popen(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", f"{fps:.6f}", "-i", "-", "-an", "-c:v", "libx264",
                          "-qp", "0", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                          str(tmp)], stdin=subprocess.PIPE)
    bg, hist, i = None, [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % win == 0:
            bg = f.copy() if not hist else np.median(np.stack(hist), axis=0).astype(np.uint8)
            hist = []
        if i % step == 0:
            hist.append(f)
        m = np.zeros((h, w), bool)
        for b in (boxes[i] if i < len(boxes) else []):
            x1, y1, x2, y2 = b["bbox"]
            m[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)] = True
        out = np.where(m[..., None], f, bg)
        p.stdin.write(out.tobytes())
        i += 1
    cap.release()
    p.stdin.close()
    if p.wait() != 0 or probe_n(tmp)[0] != n_src:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("composite build failed")
    os.replace(tmp, dst)


def encode(arm, src, cache, dst, crf):
    if arm == "S4-composite":
        comp = Path(dst).parent.parent.parent / "composites" / (Path(src).stem + "__comp.mp4")
        comp.parent.mkdir(parents=True, exist_ok=True)
        build_composite(src, cache, comp)
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(comp),
                        "-an", "-c:v", "libx265", "-preset", PRESET, "-crf", str(crf),
                        "-g", "300", "-keyint_min", "150", "-pix_fmt", "yuv420p",
                        "-x265-params", "scenecut=0:open-gop=0:log-level=error"]
                       + COLOR + [str(dst)], check=True)
        return
    if arm in ("A0-uniform", "S1-longgop") or arm.startswith("L-gop"):
        g = {"A0-uniform": 60, "S1-longgop": 300}.get(arm) or int(arm[arm.index("[") + 2:-1])
        if CODEC == "libx265":
            x265 = "log-level=error" + ("" if arm == "A0-uniform" else ":scenecut=0:open-gop=0")
            extra = ["-x265-params", x265]
        else:                                   # libx264: scene-cut off for the long GOP
            extra = [] if arm == "A0-uniform" else ["-sc_threshold", "0"]
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
                        "-an", "-c:v", CODEC, "-preset", PRESET, "-crf", str(crf),
                        "-g", str(g), "-keyint_min", str(g // 2), "-pix_fmt", "yuv420p"]
                       + extra + COLOR + [str(dst)], check=True)
        return
    if arm.startswith("S5-allocator"):
        q_bg = float(arm.split("qbg")[1].rstrip("]"))
        encode_allocator(src, cache, dst, crf, q_bg)
        return
    body = arm[arm.index("[") + 1:-1]
    if arm.startswith("B-det"):                 # B-det[q<v>]: one offset, no background offset
        qh = qm = float(body[1:])
        qbg = 0.0
        cache = derived_cache(cache, "det")
    elif arm.startswith("M-motion"):            # M-motion[v<var>,qh<v>,qbg<v>]
        v, qh_s, qbg_s = body.split(",")
        qh, qbg = float(qh_s[2:]), float(qbg_s[3:])
        qm = round(qh / 2, 4)
        cache = derived_cache(cache, f"motion{int(v[1:])}")
    else:                                       # S3 / C-zone / C-center [qh<v>,qbg<v>]
        qh = float(body.split(",")[0][2:])
        qm = round(qh / 2, 4)
        qbg = float(body.split(",")[1][3:])
        if arm.startswith("C-zone"):
            cache = derived_cache(cache, "zone")
        elif arm.startswith("C-center"):
            cache = derived_cache(cache, "center")
        elif arm.startswith(("P-protect", "TP-tight")):
            cache = derived_cache(cache, "protect")
    shape, gop = dict(roi_window=15, max_regions=8, pad=8, min_size=64), 300
    if arm.startswith("H-hold"):
        gop = int(body.split(",")[2][1:])
        out = Path(dst).parent.parent.parent
        src = held_segment(out, *Path(src).stem.rsplit("__", 1), gop)
    if arm.startswith(("T-tight", "TP-tight")):
        w, m, g = (int(x[1:]) for x in body.split(",")[2:5])
        shape = dict(roi_window=w, max_regions=24, pad=m // 8, min_size=m, x265_extra=f"qg-size={g}")
    import native_roi_encoder as nre
    ns = Namespace(source=str(src), cache=str(cache), output=str(dst), codec=CODEC,
                   bitrate=0, crf=crf, preset=PRESET, gop=gop, mode="graph",
                   bg_when_empty=True, **shape,
                   order="roi_first", auto_static=False, workdir=None, keep_chunks=False,
                   q_high=qh, q_med=qm, q_bg=qbg)
    if nre.encode(ns) != 0:
        raise RuntimeError(f"invalid encode {dst}")


def probe_n(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v",
                          "-show_entries", "stream=nb_read_packets,r_frame_rate",
                          "-of", "json", str(path)], capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    n, d = s["r_frame_rate"].split("/")
    return int(s["nb_read_packets"]), float(n) / float(d)


def job(args):
    scene, split, arm, crf, out = args
    from phase4_sota import eval_pair
    out = Path(out)
    src = seg_path(out, scene, split)
    cache = out / "caches" / f"{scene}__{split}.json"
    safe = arm.replace("[", "_").replace("]", "").replace(",", "_")
    dst = out / "encodes" / split / f"{scene}__{safe}__crf{crf}.mp4"
    dst.parent.mkdir(parents=True, exist_ok=True)
    n_src, fps = probe_n(src)
    err = None
    for attempt in range(2):
        try:
            if dst.exists() and probe_n(dst)[0] == n_src:
                break
            encode(arm, src, cache, dst, crf)
        except Exception as e:
            err = str(e)
            if dst.exists():
                dst.unlink()
    if not dst.exists() or probe_n(dst)[0] != n_src:
        return {"scene": scene, "split": split, "arm": arm, "crf": crf, "error": err}
    kbps = dst.stat().st_size * 8 / (n_src / fps) / 1000
    c = [{"bbox_list": [b["bbox"] for b in f["boxes"]]} for f in json.loads(cache.read_text())]
    m = eval_pair(src, dst, c)
    return {"scene": scene, "split": split, "arm": arm, "crf": crf,
            "kbps": round(kbps, 3), **m}


def run_jobs(out, jobs, workers, rows_path):
    done = {}
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                done[(r["scene"], r["split"], r["arm"], r["crf"])] = r
    todo = [j for j in jobs if tuple(j[:4]) not in done]
    print(f"[g1] {len(jobs)} jobs, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(workers) as ex, open(rows_path, "a") as fh:
        for r in ex.map(job, todo):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if "error" in r:
                print(f"[g1] FAILED {r}", flush=True)
            else:
                done[(r["scene"], r["split"], r["arm"], r["crf"])] = r
                print(f"[g1] {r['split']} {r['scene']} {r['arm']} crf{r['crf']}: "
                      f"{r['kbps']} kbps roi={r['roi_psnr']} psnr={r['psnr']}", flush=True)
    return [done[tuple(j[:4])] for j in jobs if tuple(j[:4]) in done]


def bd_table(rows, split, anchor="A0-uniform"):
    from validate_bd import bd_rate_independent
    out = []
    scenes = sorted({r["scene"] for r in rows})
    arms = sorted({r["arm"] for r in rows if r["arm"] not in ("A0-uniform", anchor)})
    for sc in scenes:
        def curve(arm, m):
            p = sorted((r["kbps"], r[m]) for r in rows if r["scene"] == sc and
                       r["arm"] == arm and r[m] != "")
            return [x[1] for x in p], [x[0] for x in p]
        for arm in arms:
            for m in ("roi_psnr", "psnr", "bg_psnr"):
                qa, ra = curve(anchor, m)
                qt, rt = curve(arm, m)
                v, info = bd_rate_independent(qa, ra, qt, rt)
                out.append({"split": split, "scene": sc, "arm": arm, "metric": m,
                            "bd_rate_pct": v if info.get("ok") else "",
                            "valid": bool(info.get("ok")),
                            "reason": info.get("reason", "pass"),
                            "overlap_db": round(info.get("overlap_db", 0.0), 3)})
    return out


def g1_verdict(out, ref_crf=28):
    """Gate G1 on TEST segments. Per scene, reference = A0-uniform at
    ref_crf. For each method, the matched point is its cheapest ladder
    point whose ROI-PSNR >= the reference ROI-PSNR. G1 per scene: bitrate
    cut >= 40 % AND independent-detector (Faster R-CNN) mAP@0.5 drop <= 1
    point at those two points. Gate needs >= 5 passing scenes."""
    import numpy as np
    import independent_map as im
    rows = [json.loads(l) for l in (out / "rows_test.jsonl").read_text().splitlines()]
    rows = [r for r in rows if "error" not in r]
    res = []
    for sc in SCENES:
        ref = [r for r in rows if r["scene"] == sc and r["arm"] == "A0-uniform"
               and r["crf"] == ref_crf]
        if not ref or ref[0]["roi_psnr"] == "":
            continue
        ref = ref[0]
        src = seg_path(out, sc, "test")
        n = ref["frames"]
        enc = lambda r: out / "encodes" / "test" / (
            f"{sc}__{r['arm'].replace('[', '_').replace(']', '').replace(',', '_')}"
            f"__crf{r['crf']}.mp4")
        m_ref = im.evaluate(src, enc(ref), out / "frcnn", n, k=MAP_FRAMES)
        for arm in sorted({r["arm"] for r in rows if r["scene"] == sc} - {"A0-uniform"}):
            cand = [r for r in rows if r["scene"] == sc and r["arm"] == arm
                    and r["roi_psnr"] != "" and r["roi_psnr"] >= ref["roi_psnr"]]
            if not cand:
                res.append({"scene": sc, "arm": arm, "matched": False})
                continue
            best = min(cand, key=lambda r: r["kbps"])
            m = im.evaluate(src, enc(best), out / "frcnn", n, k=MAP_FRAMES)
            cut = 100 * (1 - best["kbps"] / ref["kbps"])
            # secondary: method rate at EXACTLY the reference ROI-PSNR, by
            # log-rate linear interpolation between bracketing ladder points
            curve = sorted((r["roi_psnr"], r["kbps"]) for r in rows
                           if r["scene"] == sc and r["arm"] == arm and r["roi_psnr"] != "")
            cut_i = None
            for (q0, r0), (q1, r1) in zip(curve, curve[1:]):
                if q0 <= ref["roi_psnr"] <= q1 and q1 > q0:
                    lr = np.log(r0) + (ref["roi_psnr"] - q0) / (q1 - q0) * (np.log(r1) - np.log(r0))
                    cut_i = round(100 * (1 - float(np.exp(lr)) / ref["kbps"]), 2)
                    break
            drop = None if m_ref["map50"] is None or m["map50"] is None else \
                round(100 * (m_ref["map50"] - m["map50"]), 2)
            res.append({"scene": sc, "arm": arm, "matched": True,
                        "ref_crf": ref_crf, "ref_kbps": ref["kbps"],
                        "ref_roi_psnr": ref["roi_psnr"], "ref_map50": m_ref["map50"],
                        "crf": best["crf"], "kbps": best["kbps"],
                        "roi_psnr": best["roi_psnr"], "psnr": best["psnr"],
                        "map50": m["map50"], "ap50": m["ap50"],
                        "ref_objects": m_ref["ref_objects"],
                        "bitrate_cut_pct": round(cut, 2),
                        "bitrate_cut_interp_pct": cut_i, "map_drop_pts": drop,
                        "g1_scene_pass": bool(cut >= 40 and drop is not None and drop <= 1.0)})
            print(f"[g1-map] {sc} {arm}: cut {cut:.1f}% mAP {m_ref['map50']}->{m['map50']} "
                  f"pass={res[-1]['g1_scene_pass']}", flush=True)
    with open(out / "g1_verdict.csv", "w", newline="") as fh:
        keys = sorted({k for r in res for k in r})
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(res)
    summ = {}
    for arm in sorted({r["arm"] for r in res}):
        rr = [r for r in res if r["arm"] == arm and r.get("matched")]
        summ[arm] = {"scenes_matched": len(rr),
                     "scenes_pass": sum(r["g1_scene_pass"] for r in rr),
                     "mean_cut_pct": round(sum(r["bitrate_cut_pct"] for r in rr) / len(rr), 2)
                     if rr else None,
                     "mean_cut_interp_pct": round(sum(r["bitrate_cut_interp_pct"] for r in rr
                                                      if r["bitrate_cut_interp_pct"] is not None)
                                                  / max(1, sum(r["bitrate_cut_interp_pct"] is not None
                                                               for r in rr)), 2) if rr else None,
                     "scenes_cut_ge40_interp": sum(1 for r in rr if r["bitrate_cut_interp_pct"]
                                                   is not None and r["bitrate_cut_interp_pct"] >= 40),
                     "max_map_drop_pts": max((r["map_drop_pts"] for r in rr
                                              if r["map_drop_pts"] is not None), default=None),
                     "G1_pass": sum(r["g1_scene_pass"] for r in rr) >= 5}
    (out / "g1_verdict.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["dev", "test", "map"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--qh", type=float, default=None)
    p.add_argument("--qbg", type=float, default=None)
    p.add_argument("--codec", default="libx265", choices=["libx265", "libx264"])
    p.add_argument("--map-frames", type=int, default=20)
    p.add_argument("--preset", default="medium", help="encoder preset of the arms (the node: veryfast)")
    p.add_argument("--arms", default=None,
                   help="';'-separated arm list overriding the stage's default")
    p.add_argument("--crfs", default="", help="comma list instead of the full CRF ladder (exploration)")
    p.add_argument("--scenes", default="g1", choices=sorted(SCENE_SETS),
                   help="scene set: g1 (the 8 G1 scenes) or new (added 2026-12-11)")
    a = p.parse_args()
    global CODEC, MAP_FRAMES, SCENES, CRFS, PRESET
    CODEC, MAP_FRAMES, PRESET = a.codec, a.map_frames, a.preset
    CRFS = [int(c) for c in a.crfs.split(",")] if a.crfs else CRFS
    SCENES = SCENE_SETS[a.scenes]           # before the worker pool forks
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "map":
        g1_verdict(out)
        return
    split = a.stage
    for sc in SCENES:
        make_segment(out, sc, split)
        ensure_cache(out, sc, split)
    if a.arms:
        arms = a.arms.split(";")
    elif split == "dev":
        arms = ["A0-uniform"] + [f"S3[qh{qh},qbg{qbg}]" for qh in GRID_QH for qbg in GRID_QBG]
    else:
        arms = ["A0-uniform", "S1-longgop", f"S3[qh{a.qh},qbg{a.qbg}]",
                f"S5-allocator[qbg{a.qbg}]", "S4-composite"]
    for v in sorted({a_[a_.index("[") + 2:a_.index(",")] for a_ in arms
                     if a_.startswith("M-motion")}):     # once per segment, not per worker
        for sc in SCENES:
            derived_cache(out / "caches" / f"{sc}__{split}.json", f"motion{v}")
    if any(a_.startswith(("P-protect", "TP-tight")) for a_ in arms):
        for sc in SCENES:
            derived_cache(out / "caches" / f"{sc}__{split}.json", "protect")
    for g in sorted({int(a_[:-1].split(",")[2][1:]) for a_ in arms if a_.startswith("H-hold")}):
        for sc in SCENES:
            held_segment(out, sc, split, g)
            print(f"[g1] held {sc} {split}: "
                  + (out / "held" / f"{sc}__{split}__g{g}.mp4.json").read_text(), flush=True)
    jobs = [(sc, split, arm, crf, str(out)) for sc in SCENES for arm in arms for crf in CRFS]
    t0 = time.perf_counter()
    rows = run_jobs(out, jobs, a.workers, out / f"rows_{split}.jsonl")
    with open(out / f"runs_{split}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # BD-rates vs uniform; with S1-longgop in the run also vs S1 (same GOP as
    # the ROI arms, so the ROI decision alone is compared)
    for anchor, tag in (("A0-uniform", ""), ("S1-longgop", "_vs_S1")):
        if anchor != "A0-uniform" and not any(r["arm"] == anchor for r in rows):
            continue
        bd = bd_table(rows, split, anchor)
        with open(out / f"bd_{split}{tag}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(bd[0]))
            w.writeheader()
            w.writerows(bd)
        summ_a = {}
        for arm in sorted({b["arm"] for b in bd}):
            s = {}
            for m in ("roi_psnr", "psnr", "bg_psnr"):
                v = [b["bd_rate_pct"] for b in bd if b["arm"] == arm and b["metric"] == m
                     and b["valid"]]
                s[m] = {"n_valid": len(v), "mean": round(sum(v) / len(v), 2) if v else None,
                        "per_scene": {b["scene"]: b["bd_rate_pct"] for b in bd
                                      if b["arm"] == arm and b["metric"] == m}}
            summ_a[arm] = s
        (out / f"summary_{split}{tag}.json").write_text(json.dumps(summ_a, indent=1))
        if not tag:
            summ = summ_a
    (out / f"provenance_{split}.json").write_text(json.dumps({
        "command": " ".join(sys.argv), "wall_s": round(time.perf_counter() - t0, 1),
        "scenes": {k: [str(v[0].relative_to(ROOT)), v[1], v[2], v[3]] for k, v in SCENES.items()},
        "crfs": CRFS, "arms": arms, "preset": PRESET}, indent=1))
    for arm, s in summ.items():
        print(f"{arm:28s} ROI mean {s['roi_psnr']['mean']} (n={s['roi_psnr']['n_valid']})  "
              f"PSNR mean {s['psnr']['mean']} (n={s['psnr']['n_valid']})")


if __name__ == "__main__":
    main()
