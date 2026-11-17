#!/usr/bin/env python3
"""
phase4_sota.py — PHASE 4 ONLY: locked ROI-aware SOTA/baseline comparison.

Scope: reproduce NOTHING beyond 3 lightweight CPU baselines + uniform anchor.
Learned/neural methods stay literature-reported (see literature_comparison.csv).

Fairness lock (all methods, same run):
  same source / resolution / frames / GOP(60) / targets / libx265-medium /
  one shared YOLO pass (boxes cached once from SOURCE, never from outputs) /
  same eval frames / same metrics / actual-bitrate accounting.
ROI masks: cached source boxes, conf 0.30, 8px dilation, union per frame.
Detection recall = detector consistency (same YOLO on both sides), NOT
independent ground truth. No mAP. Old -87.95% is historical/under-review and
is never reused here; BD-rate is reported only with passing diagnostics.

Methods (genuinely distinct frame paths, verified by smoke test):
  A uniform      : direct libx265 encode, no ROI logic.
  B roi_qp       : fixed bg_scale=0.25 background + full ROI restore.
  C fg_bg_split  : FROZEN frame-0 background (0.5x once, cached) + full ROI
                   paste from current frame. INTENTIONAL static-background
                   baseline (see PROTOCOL_AMENDMENT below): on the moving-camera
                   primary clip its background mismatches by ~25dB, so its
                   global/ROI curves cannot overlap the anchor and it is
                   classified BD-rate-ineligible (reported as N/A with reason,
                   never silently redefined or dropped from tables/plots).
  D proposed     : per-frame risk state (frozen risk_score thresholds
                   0.30/0.65, no hysteresis — documented deviation from the
                   live 8-frame-hysteresis system) selects bg_scale among
                   normal 0.35 / alert 0.60 / critical 1.00; ROI full restore.
                   It is the risk-state heuristic, not RateAllocator.
Raw pipe (no intermediate encode): decoded yuv420p planes are reconstructed
directly in YUV and piped via rawvideo stdin; source ROI Y/U/V samples are
pasted back unchanged. All methods encode video only. Control clip day_empty
runs at 2 points (300/1200) to verify no-ROI behavior (D disables degradation).

PROTOCOL_AMENDMENT v2 (2026-10-08, this file):
  v1 used one shared ladder [300,600,1200,2400] for all primary methods and an
  all-or-nothing gate over all 3 comparisons on global PSNR. That ladder is too
  sparse: anchor/global spans 36.5-45.2dB while ROI methods span ~33.5-40.5dB,
  so at most 1-2 anchor points fall inside the shared interval (strict
  >=4-inside fails even for B/D), and frozen-C has zero overlap by design.
  v2 therefore: (a) method-specific target-bitrate ladders chosen from measured
  rate-quality probes to place >=4 points of EACH eligible curve inside the
  shared interval (same codec/preset/GOP/clip/frames/eval, only target bitrates
  differ — explicitly allowed since methods need different rates for the same
  quality); (b) primary distortion = ROI-PSNR (the thesis §7 matched-bitrate
  primary result is ROI-PSNR; global PSNR measures mostly background which ROI
  methods deliberately sacrifice, so it cannot reward ROI preservation);
  global-PSNR BD-rate kept as labelled secondary; (c) per-comparison validity
  (valid BD-rate reported for valid pairs; N/A+reason for invalid) instead of
  suppressing valid pairs because of C; aggregate `reported` covers eligible
  comparisons B+D on the primary metric, with C documented separately.
  Old -87.95%/-83.15% values are never reused (different regime/anchor).

PROTOCOL_AMENDMENT v3 (this file):
  v1/v2 fed bgr24 rawvideo into libx265 without an output pixel format. For
  BGR input libx265 selected gbrp/HEVC Rext 4:4:4 while uniform A was
  yuv420p/Main. v3 decodes to yuv420p, reconstructs background directly in
  Y/U/V planes, pastes the source ROI back, and encodes explicit yuv420p
  Main/BT.709 limited-range video. All methods omit audio. D uses its declared
  fixed risk-state scale; no bitrate-dependent scale adjustment is applied.

PROTOCOL_AMENDMENT v4 (2026-10-24):
  Audit found that v3's ROI chroma paste treated standard planar I420 buffers as
  row-packed U/V data, and the Uniform helper retained source AAC audio while
  reconstructed methods were video-only. v4 indexes contiguous Y, U, and V
  planes correctly, omits audio from every method, validates stream metadata and
  decoded frame counts, and records actual bitrate as video-only MP4 file size
  (container overhead included) divided by source duration. Earlier results
  that reused the v3 chroma path or included audio are not valid RQ3 evidence.

PROTOCOL_AMENDMENT v5 (2026-10-24):
  v4 scored an 8-pixel-dilated ROI mask but restored source samples only inside
  detector boxes. v5 expands the restoration mask by the same clipped 8 pixels
  and reports box-core and guard-ring metrics separately.

Usage:
  python3 evaluation/phase4_sota.py --output experiments/phase4_sota
  python3 evaluation/phase4_sota.py --smoke   # 1-point Proposed-vs-ROI-QP proof
"""

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(PROJECT_DIR / "edge-node"))

from detector import create_detector  # noqa: E402
from capture_stream import risk_score, STATE_NORMAL  # noqa: E402
from sota_comparison import (  # noqa: E402 (reuse, not rewrite)
    encode_ffmpeg, compute_frame_metrics, compute_detection_recall,
    compute_bdry_rate)

MODEL_PATH = PROJECT_DIR / "models" / "yolov8n.pt"
CONF = 0.30
DILATE = 8
GOP = 60
KEYINT_MIN = 30
PRESET = "medium"
CODEC = "libx265"
# v2 method-specific target-bitrate ladders (actuals recorded, never forced).
# Rationale from measured probes (motion_only, libx265-medium):
#   anchor is steep (33.3dB@316kbps .. 45.2dB@2832kbps) so it needs dense LOW
#   points to populate the shared interval; ROI methods are shallow with a
#   pre-blur ceiling, so they need HIGH points (1800/3600) to extend hi.
#   A@150/200/250/450/800 fill anchor gaps; B/D@1800/3600 extend test hi.
#   C keeps its v1 ladder (ineligible baseline; no new encodes needed).
METHOD_TARGETS = {
    "uniform": [150, 200, 250, 300, 450, 600, 800, 1200, 2400],
    "roi_qp": [300, 600, 1200, 1800, 2400, 3600],
    "fg_bg": [300, 600, 1200, 2400],
    "proposed": [300, 600, 1200, 1800, 2400, 3600],
    "native_roi": [300, 600, 1200, 1800, 2400, 3600],
}
TARGETS = [300, 600, 1200, 2400]  # kept for --targets default / backward compat
# BD-rate metrics: primary ROI-PSNR (thesis primary result), secondary global.
BD_PRIMARY = "roi_psnr"
BD_SECONDARY = "psnr"
BD_ELIGIBLE = ["B-roi_qp", "D-proposed", "E-native_roi"]  # C-fg_bg_split ineligible by design
BD_MIN_POINTS = 4          # measured points per curve
BD_MIN_OVERLAP_POINTS = 4  # points of EACH curve inside shared interval
BD_MIN_OVERLAP_DB = 1.0    # shared interval width
BD_MAX_FIT_RMSE = 1.0      # log2-rate cubic RMSE sanity bar (generous)
PRIMARY_CLIP = PROJECT_DIR / "data" / "thesis_clips" / "motion_only.mp4"
CONTROL_CLIP = PROJECT_DIR / "data" / "thesis_clips" / "day_empty.mp4"
CONTROL_TARGETS = [300, 1200]
BG_POLICIES = {"roi_qp": 0.25,
               "proposed_normal": 0.35, "proposed_alert": 0.60, "proposed_critical": 1.00}


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def git_hash():
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                           text=True, timeout=10, cwd=str(PROJECT_DIR))
        return r.stdout.strip() if r.returncode == 0 else "unavailable"
    except Exception:
        return "unavailable"


def ffmpeg_version():
    try:
        return subprocess.run(["ffmpeg", "-version"], capture_output=True,
                              text=True, timeout=30).stdout.splitlines()[0]
    except Exception as e:
        return f"unavailable: {e}"


# ── Shared detection cache (one YOLO pass per source frame) ─────────────────
def build_box_cache(video_path, cache_path, detector):
    """Detect once on full frames; save [{frame_idx, boxes:[{bbox,priority,class}]}]."""
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    cap = cv2.VideoCapture(str(video_path))
    cache = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (640, int(640 * h / w)))
        sx, sy = w / 640.0, h / int(640 * h / w)
        boxes = []
        for r in detector.detect(small, conf=CONF):
            x1, y1, x2, y2 = r["bbox"]
            boxes.append({"bbox": [int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)],
                          "priority": r.get("priority", "medium"),
                          "class": r.get("class", -1)})
        cache.append({"frame_idx": idx, "boxes": boxes})
        idx += 1
    cap.release()
    cache_path.write_text(json.dumps(cache))
    return cache


def clipped_roi_bounds(bbox, w, h, dilate=0):
    """Return clipped source-coordinate ROI bounds, expanded by ``dilate``."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, min(w, x1 - dilate))
    y1 = max(0, min(h, y1 - dilate))
    x2 = max(0, min(w, x2 + dilate))
    y2 = max(0, min(h, y2 + dilate))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def dilated_union_mask(boxes, w, h, dilate=DILATE):
    mask = np.zeros((h, w), dtype=bool)
    for box in boxes:
        bounds = clipped_roi_bounds(box["bbox"], w, h, dilate)
        if bounds is not None:
            x1, y1, x2, y2 = bounds
            mask[y1:y2, x1:x2] = True
    return mask


def roi_metric_masks(boxes, w, h, dilate=DILATE):
    """Return strict box core, evaluated protection region, and its guard ring."""
    core = dilated_union_mask(boxes, w, h, dilate=0)
    protected = dilated_union_mask(boxes, w, h, dilate=dilate)
    return core, protected, protected & ~core


# ── YUV-preserving reconstruction ───────────────────────────────────────────
# v3 fix: the v1/v2 ROI paths decoded to BGR and re-encoded as gbrp/HEVC Rext
# 4:4:4 (ffmpeg auto-selected 4:4:4 for bgr24 input) while uniform stayed
# yuv420p/Main. The paths below decode to yuv420p, reconstruct ONLY the
# background, then paste the ROI back in the source YUV planes.
YUV_PIX_FMT = "yuv420p"
COLOR_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709",
              "-color_trc", "bt709", "-color_range", "tv"]


def yuv420p_frame_size(w, h):
    if w <= 0 or h <= 0 or w % 2 or h % 2:
        raise ValueError(f"yuv420p requires positive even dimensions, got {w}x{h}")
    return w * h * 3 // 2


def yuv420p_planes(buf, w, h):
    """Return standard planar I420 Y, U, and V views from a flat frame buffer."""
    size = yuv420p_frame_size(w, h)
    raw = np.asarray(buf, dtype=np.uint8)
    if raw.size != size:
        raise ValueError(f"expected {size} yuv420p bytes for {w}x{h}, got {raw.size}")
    raw = raw.reshape(-1)
    y_size = w * h
    c_size = y_size // 4
    return (raw[:y_size].reshape(h, w),
            raw[y_size:y_size + c_size].reshape(h // 2, w // 2),
            raw[y_size + c_size:].reshape(h // 2, w // 2))


def yuv420p_to_bgr(buf, w, h):
    yuv420p_frame_size(w, h)
    raw = np.asarray(buf, dtype=np.uint8)
    if raw.size != yuv420p_frame_size(w, h):
        raise ValueError(f"invalid yuv420p buffer shape for {w}x{h}: {raw.shape}")
    return cv2.cvtColor(np.ascontiguousarray(raw.reshape(h * 3 // 2, w)),
                        cv2.COLOR_YUV2BGR_I420)


def paste_roi_yuv(out_yuv, src_yuv, boxes, w, h, dilate=0):
    """Restore source samples; expanded bounds map to covering 2x2 chroma cells."""
    out = np.asarray(out_yuv)
    if out.dtype != np.uint8 or not out.flags.c_contiguous:
        raise ValueError("out_yuv must be a contiguous uint8 I420 buffer")
    if out.size != yuv420p_frame_size(w, h):
        raise ValueError(f"invalid output I420 buffer shape: {out.shape}")
    out = out.reshape(-1)
    src_y, src_u, src_v = yuv420p_planes(src_yuv, w, h)
    out_y, out_u, out_v = yuv420p_planes(out, w, h)
    for b in boxes:
        bounds = clipped_roi_bounds(b["bbox"], w, h, dilate)
        if bounds is None:
            continue
        x1, y1, x2, y2 = bounds
        ux1, uy1 = x1 // 2, y1 // 2
        ux2, uy2 = min(w // 2, (x2 + 1) // 2), min(h // 2, (y2 + 1) // 2)
        out_y[y1:y2, x1:x2] = src_y[y1:y2, x1:x2]
        out_u[uy1:uy2, ux1:ux2] = src_u[uy1:uy2, ux1:ux2]
        out_v[uy1:uy2, ux1:ux2] = src_v[uy1:uy2, ux1:ux2]


def reconstruct_yuv420p_frame(src_yuv, w, h, boxes, scale, roi_dilate=0):
    """Reconstruct the background and restore source samples in expanded ROIs."""
    src_y, src_u, src_v = yuv420p_planes(src_yuv, w, h)
    if not 0.0 < scale <= 1.0:
        raise ValueError(f"background scale must be in (0, 1], got {scale}")
    if scale == 1.0:
        return np.asarray(src_yuv, dtype=np.uint8).reshape(-1).copy()

    out_planes = []
    for plane in (src_y, src_u, src_v):
        ph, pw = plane.shape
        sw, sh = max(1, int(pw * scale)), max(1, int(ph * scale))
        small = cv2.resize(plane, (sw, sh), interpolation=cv2.INTER_AREA)
        out_planes.append(cv2.resize(small, (pw, ph), interpolation=cv2.INTER_LINEAR))

    out = np.empty(yuv420p_frame_size(w, h), dtype=np.uint8)
    y_size = w * h
    c_size = y_size // 4
    out[:y_size] = out_planes[0].reshape(-1)
    out[y_size:y_size + c_size] = out_planes[1].reshape(-1)
    out[y_size + c_size:] = out_planes[2].reshape(-1)
    paste_roi_yuv(out, src_yuv, boxes, w, h, dilate=roi_dilate)
    return out


def proposed_bg_scale(risk, n_boxes):
    """Return the fixed risk-state background scale; no ROI means no degradation."""
    if n_boxes == 0:
        return 1.0
    return (BG_POLICIES["proposed_normal"] if risk < 0.30 else
            BG_POLICIES["proposed_alert"] if risk < 0.65 else
            BG_POLICIES["proposed_critical"])


def probe_video(path):
    """Return validated ffprobe stream/container metadata or raise on probe failure."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,profile,width,height,pix_fmt,color_range,"
         "color_space,color_primaries,color_transfer,r_frame_rate,avg_frame_rate,nb_frames:"
         "format=duration,size,bit_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {r.stderr.strip()}")
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {path}") from exc
    streams = data.get("streams", [])
    if len(streams) != 1 or streams[0].get("codec_type") != "video":
        raise RuntimeError(f"expected one video-only stream in {path}, found {streams}")
    return {**streams[0], **data.get("format", {})}


def validate_video_protocol(meta, w, h, fps, expected_frames, path):
    expected = {
        "codec_name": "hevc", "profile": "Main", "width": str(w), "height": str(h),
        "pix_fmt": YUV_PIX_FMT, "color_range": "tv", "color_space": "bt709",
        "color_primaries": "bt709", "color_transfer": "bt709",
    }
    mismatches = [f"{key}={meta.get(key)!r} (expected {value!r})"
                  for key, value in expected.items() if str(meta.get(key)) != value]
    for key in ("r_frame_rate", "avg_frame_rate"):
        try:
            measured_fps = float(Fraction(meta[key]))
        except (KeyError, ValueError, ZeroDivisionError):
            measured_fps = None
        if measured_fps is None or abs(measured_fps - fps) > 0.02:
            mismatches.append(f"{key}={meta.get(key)!r} (expected {fps:.6f} fps)")
    if str(meta.get("nb_frames", "")) not in ("", "N/A", str(expected_frames)):
        mismatches.append(
            f"nb_frames={meta.get('nb_frames')!r} (expected {expected_frames})")
    if mismatches:
        raise RuntimeError(f"invalid encoded protocol for {path}: " + "; ".join(mismatches))


def roi_cache_stats(cache, w, h, dilate=DILATE):
    """Summarize box counts and union coverage without treating presence as area."""
    if not cache:
        return {"frames": 0, "roi_frames": 0, "mean_boxes_per_frame": 0.0,
                "mean_union_fraction": 0.0, "median_union_fraction": 0.0,
                "p95_union_fraction": 0.0, "max_union_fraction": 0.0,
                "mean_dilated_union_fraction": 0.0}
    coverage, dilated_coverage, counts = [], [], []
    for frame in cache:
        boxes = frame["boxes"]
        counts.append(len(boxes))
        mask = np.zeros((h, w), dtype=bool)
        dilated_mask = np.zeros((h, w), dtype=bool)
        for box in boxes:
            x1, y1, x2, y2 = map(int, box["bbox"])
            x1 = max(0, min(w, x1)); x2 = max(0, min(w, x2))
            y1 = max(0, min(h, y1)); y2 = max(0, min(h, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            mask[y1:y2, x1:x2] = True
            dx1 = max(0, x1 - dilate); dx2 = min(w, x2 + dilate)
            dy1 = max(0, y1 - dilate); dy2 = min(h, y2 + dilate)
            dilated_mask[dy1:dy2, dx1:dx2] = True
        coverage.append(float(mask.mean()))
        dilated_coverage.append(float(dilated_mask.mean()))
    values = np.asarray(coverage)
    return {
        "frames": len(cache),
        "roi_frames": int(np.count_nonzero(values)),
        "mean_boxes_per_frame": round(float(np.mean(counts)), 4),
        "mean_union_fraction": round(float(values.mean()), 6),
        "median_union_fraction": round(float(np.median(values)), 6),
        "p95_union_fraction": round(float(np.percentile(values, 95)), 6),
        "max_union_fraction": round(float(values.max()), 6),
        "mean_dilated_union_fraction": round(float(np.mean(dilated_coverage)), 6),
    }


def sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ── Encoders ─────────────────────────────────────────────────────────────────
def ffmpeg_base_args(codec=CODEC, preset=PRESET, bitrate=600):
    return ["-an", "-c:v", codec, "-preset", preset, "-profile:v", "main",
            "-b:v", f"{bitrate}k",
            "-maxrate", f"{int(bitrate * 1.5)}k", "-bufsize", f"{bitrate * 2}k",
            "-g", str(GOP), "-keyint_min", str(KEYINT_MIN),
            "-pix_fmt", YUV_PIX_FMT] + COLOR_TAGS


def encode_uniform(src, dst, bitrate):
    """Method A: direct libx265 encode (existing helper, GOP added via extra_flags)."""
    return encode_ffmpeg(str(src), str(dst), CODEC, bitrate, PRESET,
                         extra_flags=["-an", "-profile:v", "main",
                                      "-g", str(GOP), "-keyint_min", str(KEYINT_MIN),
                                      "-pix_fmt", YUV_PIX_FMT] + COLOR_TAGS)


def encode_native_roi(src, dst, bitrate, cache_path):
    """Method E: encoder-native ROI via ffmpeg `addroi` side data (single
    encode pass; no pixel-domain background reconstruction). Dynamic ROI is
    approximated with GOP-aligned chunks; see evaluation/native_roi_encoder.py.
    Offsets: HIGH -0.30, MED -0.15, background +0.25 (W1 defaults, to be
    calibrated in the sensitivity phase)."""
    import native_roi_encoder as nre
    t0 = time.perf_counter()
    ns = argparse.Namespace(
        source=str(src), cache=str(cache_path), output=str(dst),
        codec=CODEC, bitrate=int(bitrate), gop=GOP,
        max_regions=8, pad=DILATE, min_size=64,
        q_high=-0.30, q_med=-0.15, q_bg=0.25,
        order="roi_first", workdir=None, keep_chunks=False)
    try:
        rc = nre.encode(ns)
    except Exception as e:
        print(f"[phase4] native_roi encode error: {e}")
        return None, time.perf_counter() - t0
    dt = time.perf_counter() - t0
    if rc != 0 or not os.path.exists(dst):
        return None, dt
    return str(dst), dt


def encode_roi_path(src, dst, bitrate, cache, mode):
    """Methods B/C/D: decode to yuv420p, reconstruct background, paste ROI in
    YUV, pipe raw yuv420p into libx265 with an explicit Main-profile output.

    This replaces the v1/v2 bgr24 pipe that silently produced gbrp/4:4:4.
    """
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fsz = yuv420p_frame_size(w, h)
    cmd = (["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", YUV_PIX_FMT, "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "-"] + ffmpeg_base_args(bitrate=bitrate) + [str(dst)])
    dec = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", str(src),
         "-f", "rawvideo", "-pix_fmt", YUV_PIX_FMT, "-"],
        stdout=subprocess.PIPE)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frozen_bg = None
    prev_gray = None
    idx = 0
    try:
        while True:
            raw = dec.stdout.read(fsz)
            if len(raw) < fsz:
                break
            boxes = cache[idx]["boxes"] if idx < len(cache) else []
            if mode == "roi_qp":
                out_yuv = reconstruct_yuv420p_frame(
                    np.frombuffer(raw, np.uint8), w, h, boxes,
                    BG_POLICIES["roi_qp"], roi_dilate=DILATE)
            elif mode == "fg_bg":
                if frozen_bg is None:  # frame-0 background, built once
                    frozen_bg = reconstruct_yuv420p_frame(
                        np.frombuffer(raw, np.uint8), w, h, [], 0.5)
                out_yuv = frozen_bg.copy()
                paste_roi_yuv(out_yuv, np.frombuffer(raw, np.uint8), boxes,
                              w, h, dilate=DILATE)
            elif mode == "proposed":
                bgr = yuv420p_to_bgr(np.frombuffer(raw, np.uint8), w, h)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                sc = float(np.mean(cv2.absdiff(gray, prev_gray))) / 128.0 \
                    if prev_gray is not None else 0.0
                prev_gray = gray
                area = sum(max(0, b["bbox"][2] - b["bbox"][0]) *
                           max(0, b["bbox"][3] - b["bbox"][1]) for b in boxes)
                r = risk_score([{"priority": b.get("priority", "medium")} for b in boxes],
                               area / (w * h), 14, sc)
                scale = proposed_bg_scale(r, len(boxes))
                out_yuv = reconstruct_yuv420p_frame(
                    np.frombuffer(raw, np.uint8), w, h, boxes, scale,
                    roi_dilate=DILATE)
            else:
                raise ValueError(f"unknown mode {mode}")
            proc.stdin.write(out_yuv.tobytes())
            idx += 1
    finally:
        cap.release()
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        rc = proc.wait()
        dec.stdout.close()
        dec.wait()
    dt = time.perf_counter() - t0
    if rc != 0 or not os.path.exists(dst):
        return None, dt
    return dst, dt


# ── Metrics (reuse existing implementations) ─────────────────────────────────
def full_metrics(orig_frame, recon_frame):
    from skimage.metrics import (peak_signal_noise_ratio as psnr,
                                 structural_similarity as ssim)
    p = float(psnr(orig_frame, recon_frame, data_range=255))
    g_o = cv2.cvtColor(orig_frame, cv2.COLOR_BGR2GRAY)
    g_r = cv2.cvtColor(recon_frame, cv2.COLOR_BGR2GRAY)
    s, ssim_map = ssim(g_o, g_r, data_range=255, gaussian_weights=True,
                       use_sample_covariance=False, full=True)
    return p, float(s), ssim_map


def masked_metrics(orig_frame, recon_frame, mask, ssim_map):
    """Compute pixel-weighted PSNR and SSIM over one union mask."""
    if mask.shape != orig_frame.shape[:2]:
        raise ValueError(f"mask shape {mask.shape} does not match frame {orig_frame.shape[:2]}")
    if not np.any(mask):
        return None, None
    a = orig_frame[mask].astype(np.float32)
    b = recon_frame[mask].astype(np.float32)
    mse = float(np.mean((a - b) ** 2))
    p = float("inf") if mse == 0 else 10.0 * np.log10((255.0 ** 2) / mse)
    return p, float(np.mean(ssim_map[mask]))


def eval_pair(orig_path, recon_path, cache, max_frames=10 ** 9):
    """Whole + ROI + background PSNR/SSIM over identical frames."""
    cap_a = cv2.VideoCapture(str(orig_path))
    cap_b = cv2.VideoCapture(str(recon_path))
    P, S, RP, RS, RCP, RCS, RGP, RGS, BP, BS = [], [], [], [], [], [], [], [], [], []
    n_roi_frames = 0
    n_core_frames = 0
    n_guard_frames = 0
    idx = n = 0
    while n < max_frames:
        ok_a, fa = cap_a.read()
        ok_b, fb = cap_b.read()
        if not ok_a or not ok_b:
            break
        if fa.shape != fb.shape:
            fb = cv2.resize(fb, (fa.shape[1], fa.shape[0]))
        p, s, ssim_map = full_metrics(fa, fb)
        P.append(p); S.append(s)
        boxes = cache[idx]["bbox_list"] if idx < len(cache) else []
        # ROI metric mask: cached source boxes + DILATE px, union (protocol §6).
        H, W = fa.shape[:2]
        core_mask, roi_mask, guard_mask = roi_metric_masks(
            [{"bbox": bbox} for bbox in boxes], W, H, DILATE)
        if np.any(roi_mask):
            n_roi_frames += 1
            pr, sr = masked_metrics(fa, fb, roi_mask, ssim_map)
            RP.append(pr); RS.append(sr)
        if np.any(core_mask):
            n_core_frames += 1
            pr, sr = masked_metrics(fa, fb, core_mask, ssim_map)
            RCP.append(pr); RCS.append(sr)
        if np.any(guard_mask):
            n_guard_frames += 1
            pr, sr = masked_metrics(fa, fb, guard_mask, ssim_map)
            RGP.append(pr); RGS.append(sr)
        bp, bs = masked_metrics(fa, fb, ~roi_mask, ssim_map)
        if bp is not None and np.isfinite(bp):
            BP.append(bp)
        if bs is not None:
            BS.append(bs)
        idx += 1
        n += 1
    cap_a.release()
    cap_b.release()
    m = lambda v: round(float(np.mean(v)), 4) if v else ""
    return {"psnr": m(P), "ssim": m(S), "roi_psnr": m(RP), "roi_ssim": m(RS),
            "roi_core_psnr": m(RCP), "roi_core_ssim": m(RCS),
            "roi_guard_psnr": m(RGP), "roi_guard_ssim": m(RGS),
            "bg_psnr": m(BP), "bg_ssim": m(BS), "frames": n,
            "roi_frames": n_roi_frames, "roi_core_frames": n_core_frames,
            "roi_guard_frames": n_guard_frames}


def main():
    ap = argparse.ArgumentParser(description="Phase-4 locked SOTA comparison")
    ap.add_argument("--output", default=str(PROJECT_DIR / "experiments" / "phase4_sota"))
    ap.add_argument("--smoke", action="store_true",
                    help="1-point Proposed-vs-ROI-QP difference proof only")
    ap.add_argument("--targets", default=",".join(map(str, TARGETS)))
    ap.add_argument("--methods", default="uniform,roi_qp,fg_bg,proposed",
                    help="comma list to subset methods (keys or display names)")
    ap.add_argument("--clips", default="primary,control",
                    help="comma list: primary,control")
    ap.add_argument("--skip-det", action="store_true",
                    help="skip per-encode YOLO detection-consistency pass (slow)")
    ap.add_argument("--resume", action="store_true",
                    help="skip encodes whose output file already exists (metrics still recomputed)")
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    cmd = " ".join(sys.argv)
    targets = [int(x) for x in args.targets.split(",") if x.strip()]

    detector = create_detector("yolo", str(MODEL_PATH))
    stats = {"encode_failures": 0, "validation_failures": 0,
             "metric_failures": 0, "detection_failures": 0}
    failures = []
    cache_stats = {}

    def record_failure(method, clip, bitrate, phase, reason):
        failures.append({"method": method, "clip": clip, "target_kbps": bitrate,
                         "phase": phase, "reason": str(reason)})

    def get_cache(clip):
        cp = out / f"cache_{clip.stem}.json"
        return build_box_cache(clip, cp, detector)

    # ── Smoke test ──
    if args.smoke:
        cache = get_cache(PRIMARY_CLIP)
        cap = cv2.VideoCapture(str(PRIMARY_CLIP))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open smoke-test source: {PRIMARY_CLIP}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        sm = {}
        for mode, name in [("roi_qp", "smoke_roiqp"), ("proposed", "smoke_proposed")]:
            dst = out / f"{name}_300kbps.mp4"
            res, dt = encode_roi_path(PRIMARY_CLIP, dst, 300, cache, mode)
            assert res, f"smoke encode failed: {mode}"
            meta = probe_video(dst)
            validate_video_protocol(meta, w, h, fps, nframes, dst)
            sample_frames = min(10, nframes)
            qm = eval_pair(PRIMARY_CLIP, dst, [
                {"bbox_list": [b["bbox"] for b in fr["boxes"]]} for fr in cache],
                max_frames=sample_frames)
            if qm["frames"] != sample_frames:
                raise RuntimeError(
                    f"smoke output {dst} metric sample decoded {qm['frames']} frames; "
                    f"expected {sample_frames}")
            sm[mode] = {
                "sha16": sha256_file(dst)[:16], "bytes": dst.stat().st_size,
                "seconds": round(dt, 1), "metadata": meta,
                "metadata_frames": int(meta["nb_frames"]),
                "metric_sample_frames": qm["frames"], "psnr": qm["psnr"],
                "roi_psnr": qm["roi_psnr"],
            }
        print(json.dumps(sm, indent=2))
        assert sm["roi_qp"]["sha16"] != sm["proposed"]["sha16"], "methods identical — flaw NOT fixed"
        print("[smoke] PASS: distinct reconstructed outputs; protocol and frame count verified")
        return

    # ── Full locked run ──
    methods = [("uniform", "A-uniform"), ("roi_qp", "B-roi_qp"),
               ("fg_bg", "C-fg_bg_split"), ("proposed", "D-proposed"),
               ("native_roi", "E-native_roi")]
    keep_methods = {m.strip() for m in args.methods.split(",") if m.strip()}
    methods = [(k, n) for k, n in methods if k in keep_methods or n in keep_methods]
    # v2: method-specific primary ladders; --targets override applies to all
    # methods only when explicitly given (default run uses METHOD_TARGETS).
    use_default_ladder = (args.targets == ",".join(map(str, TARGETS)))
    clips = [(PRIMARY_CLIP, None, "primary"),  # None = per-method ladder
             (CONTROL_CLIP, CONTROL_TARGETS, "control-noROI")]
    keep_clips = {c.strip() for c in args.clips.split(",") if c.strip()}
    clips = [(c, t, r) for c, t, r in clips
             if (r == "primary" and "primary" in keep_clips) or
                (r != "primary" and "control" in keep_clips)]
    yolo_shared = None
    if not args.skip_det:
        try:
            from ultralytics import YOLO
            yolo_shared = YOLO(str(MODEL_PATH)) if MODEL_PATH.exists() else None
        except Exception as e:
            print(f"[phase4] YOLO unavailable for recount: {e}")
    runs, roi_rows = [], []
    for clip, targs, role in clips:
        cap = cv2.VideoCapture(str(clip))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open evaluation source: {clip}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if nframes <= 0:
            cap.release()
            raise RuntimeError(f"invalid frame count for evaluation source: {clip}")
        dur = nframes / fps
        cap.release()
        cache_raw = get_cache(clip)
        if len(cache_raw) != nframes:
            raise RuntimeError(
                f"ROI cache has {len(cache_raw)} frames for {clip}; expected {nframes}")
        cache_stats[clip.stem] = roi_cache_stats(cache_raw, w, h)
        # metric cache form: bbox lists only
        cache = [{"bbox_list": [b["bbox"] for b in fr["boxes"]]} for fr in cache_raw]
        for mkey, mname in methods:
            if targs is None:  # primary clip: method-specific ladder (v2)
                if use_default_ladder:
                    targs_m = METHOD_TARGETS[mkey]
                else:
                    targs_m = targets
            else:
                targs_m = targs
            for br in targs_m:
                dst = out / f"{clip.stem}_{mname}_{br}kbps.mp4"
                t0 = time.perf_counter()
                if args.resume and dst.exists() and dst.stat().st_size > 0:
                    print(f"[phase4] {mname} {clip.stem} @{br}: reusing existing file")
                    res, enc_t = str(dst), 0.0
                elif mkey == "uniform":
                    res, enc_t = encode_uniform(clip, dst, br)
                elif mkey == "native_roi":
                    res, enc_t = encode_native_roi(
                        clip, dst, br, out / f"cache_{clip.stem}.json")
                else:
                    res, enc_t = encode_roi_path(clip, dst, br, cache_raw, mkey)
                if res is None:
                    stats["encode_failures"] += 1
                    print(f"[phase4] FAILED {mname} {clip.stem} @{br}")
                    record_failure(mname, clip.stem, br, "encode",
                                   "encoder failed or produced no usable output")
                    continue
                try:
                    meta = probe_video(dst)
                    validate_video_protocol(meta, w, h, fps, nframes, dst)
                except Exception as e:
                    stats["validation_failures"] += 1
                    print(f"[phase4] INVALID {mname} {clip.stem} @{br}: {e}")
                    record_failure(mname, clip.stem, br, "validation_or_metrics", e)
                    continue
                try:
                    qm = eval_pair(clip, dst, cache)
                    if qm["frames"] != nframes:
                        raise RuntimeError(
                            f"decoded {qm['frames']} frames; expected {nframes}")
                except Exception as e:
                    stats["metric_failures"] += 1
                    print(f"[phase4] METRIC-FAIL {mname} {clip.stem} @{br}: {e}")
                    record_failure(mname, clip.stem, br, "metrics", e)
                    continue
                fsize = dst.stat().st_size
                actual = (fsize * 8 / 1000) / dur
                bpp = (fsize * 8) / (w * h * nframes)
                if args.skip_det:
                    det_recall = ""
                else:
                    try:
                        det_recall = compute_detection_recall(
                            str(clip), str(dst), yolo_shared)
                    except Exception as e:
                        stats["detection_failures"] += 1
                        record_failure(mname, clip.stem, br, "detection_consistency", e)
                        print(f"[phase4] DETECTION-FAIL {mname} {clip.stem} @{br}: {e}")
                        det_recall = ""
                row = {"method": mname, "clip": clip.stem, "role": role,
                       "target_kbps": br, "actual_kbps": round(actual, 1),
                       "bpp": round(bpp, 5), "encode_time_s": round(enc_t, 1),
                       "codec": meta.get("codec_name", ""),
                       "width": meta.get("width", ""), "height": meta.get("height", ""),
                       "pix_fmt": meta.get("pix_fmt", ""),
                       "profile": meta.get("profile", ""),
                       "color_range": meta.get("color_range", ""),
                       "color_space": meta.get("color_space", ""),
                       "color_transfer": meta.get("color_transfer", ""),
                       "color_primaries": meta.get("color_primaries", ""),
                       "r_frame_rate": meta.get("r_frame_rate", ""),
                       "avg_frame_rate": meta.get("avg_frame_rate", ""),
                       "frames": qm["frames"], "roi_frames": qm["roi_frames"],
                       "roi_core_frames": qm["roi_core_frames"],
                       "roi_guard_frames": qm["roi_guard_frames"],
                       **{k: qm[k] for k in
                          ("psnr", "ssim", "roi_psnr", "roi_ssim",
                           "roi_core_psnr", "roi_core_ssim",
                           "roi_guard_psnr", "roi_guard_ssim",
                           "bg_psnr", "bg_ssim")},
                       "det_consistency": round(det_recall, 4) if det_recall != "" and det_recall is not None else ""}
                runs.append(row)
                roi_rows.append(row)
                print(f"[phase4] {mname} {clip.stem} @{br}: actual={actual:.0f} "
                      f"PSNR={qm['psnr']} ROI={qm['roi_psnr']} BG={qm['bg_psnr']} det={row['det_consistency']}")

    def write_csv(path, rows, fields):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fields})

    fields = ["method", "clip", "role", "target_kbps", "actual_kbps", "bpp",
              "psnr", "ssim", "roi_psnr", "roi_ssim", "bg_psnr", "bg_ssim",
              "roi_core_psnr", "roi_core_ssim", "roi_guard_psnr", "roi_guard_ssim",
              "codec", "width", "height", "pix_fmt", "profile", "color_range",
              "color_space", "color_transfer", "color_primaries",
              "r_frame_rate", "avg_frame_rate", "det_consistency", "encode_time_s",
              "frames", "roi_frames", "roi_core_frames", "roi_guard_frames"]
    write_csv(out / "runs.csv", runs, fields)
    write_csv(out / "roi_metrics.csv", roi_rows, fields)
    write_csv(out / "failures.csv", failures,
              ["method", "clip", "target_kbps", "phase", "reason"])
    (out / "roi_cache_stats.json").write_text(json.dumps(cache_stats, indent=2))

    # Matched-bitrate table (same target rows side-by-side; actuals reported, never forced)
    with open(out / "matched_bitrate.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(runs, key=lambda x: (x["clip"], x["target_kbps"], x["method"])):
            w.writerow({k: r.get(k, "") for k in fields})

    # ── BD-rate v2 with robust diagnostics ──
    # Anchor: Uniform (method A) on primary clip. Two distortion metrics:
    # primary ROI-PSNR, secondary global PSNR. Per-comparison validity; C is
    # classified ineligible-by-design (frozen static background, zero overlap).
    def bd_pair(q_a, r_a, q_t, r_t):
        """Strict Bjontegaard pair diagnostic. Returns dict; never extrapolates.

        q_* = distortion list (dB), r_* = actual bitrate list. Fit: log2(rate)
        cubic in quality (JVET-style). Integration interval = shared interval
        (interpolation only). Validity: >=BD_MIN_POINTS measured per curve,
        >=BD_MIN_OVERLAP_POINTS of EACH curve inside shared, width>=1dB,
        finite cubic fits with RMSE<=BD_MAX_FIT_RMSE on both curves.
        """
        import numpy as _np
        d = {"n_anchor": len(q_a), "n_test": len(q_t),
             "fit_type": "log2(rate) cubic in quality (np.polyfit deg=3)",
             "integration": "shared quality interval (interpolation only)",
             "extrapolation": False, "valid": False}
        try:
            qa = _np.array(q_a, float); ra = _np.array(r_a, float)
            qt = _np.array(q_t, float); rt = _np.array(r_t, float)
            lo = float(max(qa.min(), qt.min())); hi = float(min(qa.max(), qt.max()))
            d["shared_interval"] = [round(lo, 3), round(hi, 3)]
            d["overlap_db"] = round(hi - lo, 3)
            d["n_overlap_anchor"] = int(_np.sum((qa >= lo) & (qa <= hi)))
            d["n_overlap_test"] = int(_np.sum((qt >= lo) & (qt <= hi)))
            if len(qa) < BD_MIN_POINTS or len(qt) < BD_MIN_POINTS:
                d["reason"] = (f"need >={BD_MIN_POINTS} measured points per curve "
                               f"(anchor={len(qa)}, test={len(qt)})")
                return d
            if hi - lo < BD_MIN_OVERLAP_DB:
                d["reason"] = (f"shared interval {hi - lo:.3f}dB < {BD_MIN_OVERLAP_DB}dB "
                               f"(no common quality support)")
                return d
            if d["n_overlap_anchor"] < BD_MIN_OVERLAP_POINTS or \
               d["n_overlap_test"] < BD_MIN_OVERLAP_POINTS:
                d["reason"] = (f"need >={BD_MIN_OVERLAP_POINTS} points of EACH curve "
                               f"inside shared interval (anchor={d['n_overlap_anchor']}, "
                               f"test={d['n_overlap_test']})")
                return d
            la = _np.log2(ra); lt = _np.log2(rt)
            pa = _np.polyfit(qa, la, 3); pt = _np.polyfit(qt, lt, 3)
            if not (_np.all(_np.isfinite(pa)) and _np.all(_np.isfinite(pt))):
                d["reason"] = "non-finite polynomial fit"
                return d
            rmse_a = float(_np.sqrt(_np.mean((_np.polyval(pa, qa) - la) ** 2)))
            rmse_t = float(_np.sqrt(_np.mean((_np.polyval(pt, qt) - lt) ** 2)))
            d["anchor_fit_rmse"] = round(rmse_a, 4)
            d["test_fit_rmse"] = round(rmse_t, 4)
            if not (_np.isfinite(rmse_a) and _np.isfinite(rmse_t)):
                d["reason"] = "non-finite fit RMSE"
                return d
            if rmse_a > BD_MAX_FIT_RMSE or rmse_t > BD_MAX_FIT_RMSE:
                d["reason"] = (f"unclean fit (RMSE anchor={rmse_a:.3f}, "
                               f"test={rmse_t:.3f} > {BD_MAX_FIT_RMSE})")
                return d
            grid = _np.linspace(lo, hi, 400)
            int_a = float(_np.mean(_np.polyval(pa, grid)))
            int_t = float(_np.mean(_np.polyval(pt, grid)))
            val = (2 ** int_t / 2 ** int_a - 1) * 100
            d["bd_rate_pct"] = round(float(val), 2)
            d["valid"] = True
            d["reason"] = "pass"
            return d
        except Exception as e:
            d["reason"] = f"error: {e}"
            return d

    bd = {    "protocol": "v5 (see module docstring PROTOCOL_AMENDMENT)",
          "anchor": "A-uniform", "clip": PRIMARY_CLIP.stem,
          "primary_metric": BD_PRIMARY, "secondary_metric": BD_SECONDARY,
          "eligible": BD_ELIGIBLE,
          "ineligible": {"C-fg_bg_split": "intentional frozen-frame-0 static-background "
                          "baseline; background mismatches moving-camera content "
                          "(~11.6dB frozen-vs-current); curves cannot overlap anchor; "
                          "kept in tables/plots as negative result, excluded from "
                          "BD-rate aggregation (not silently dropped)"},
          "metrics": {}, "reported": False, "reason": ""}
    prim_all = [r for r in runs if r["clip"] == PRIMARY_CLIP.stem]
    for metric in [BD_PRIMARY, BD_SECONDARY]:
        prim = [r for r in prim_all if r.get(metric, "") != ""]
        anch = sorted([r for r in prim if r["method"] == "A-uniform"],
                      key=lambda x: x["actual_kbps"])
        mdiag = {"comparisons": {}}
        if len(anch) < BD_MIN_POINTS:
            mdiag["reason"] = f"anchor has {len(anch)} points (<{BD_MIN_POINTS})"
            bd["metrics"][metric] = mdiag
            continue
        for m in ["B-roi_qp", "C-fg_bg_split", "D-proposed"]:
            t = sorted([r for r in prim if r["method"] == m and r.get(metric, "") != ""],
                       key=lambda x: x["actual_kbps"])
            if m == "C-fg_bg_split":
                c = bd_pair([x[metric] for x in anch], [x["actual_kbps"] for x in anch],
                            [x[metric] for x in t], [x["actual_kbps"] for x in t]) \
                    if len(t) >= 2 else {"valid": False, "reason": "insufficient points",
                                         "n_anchor": len(anch), "n_test": len(t)}
                c["eligible"] = False
                c["bd_rate_pct"] = None  # never report a number for ineligible C
                mdiag["comparisons"][m] = c
                continue
            c = bd_pair([x[metric] for x in anch], [x["actual_kbps"] for x in anch],
                        [x[metric] for x in t], [x["actual_kbps"] for x in t])
            c["eligible"] = True
            if not c.get("valid"):
                c["bd_rate_pct"] = None
            mdiag["comparisons"][m] = c
        ok_elig = [m for m in BD_ELIGIBLE
                   if mdiag["comparisons"].get(m, {}).get("valid")]
        mdiag["n_valid_eligible"] = len(ok_elig)
        mdiag["reported_metric"] = (len(ok_elig) == len(BD_ELIGIBLE))
        bd["metrics"][metric] = mdiag
    if bd["metrics"].get(BD_PRIMARY, {}).get("reported_metric"):
        bd["reported"] = True
        bd["reason"] = (f"primary ({BD_PRIMARY}) BD-rate valid for all eligible "
                        f"comparisons {BD_ELIGIBLE}; C-fg_bg_split N/A by design")
    else:
        bd["reason"] = ("primary BD-rate withheld: " +
                        json.dumps({m: bd["metrics"].get(BD_PRIMARY, {}).get("comparisons", {}).get(m, {})
                                    for m in ["B-roi_qp", "D-proposed"]}))
    # Backward-compat top-level comparisons (primary metric, eligible only)
    bd["comparisons"] = {m: bd["metrics"][BD_PRIMARY]["comparisons"][m]
                         for m in ["B-roi_qp", "D-proposed"]
                         if m in bd["metrics"].get(BD_PRIMARY, {}).get("comparisons", {})}
    with open(out / "bd_diagnostics.json", "w") as f:
        json.dump(bd, f, indent=2)

    # Plots (only useful ones; BD overlap plot only if reported)
    plots = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for y, fn in [("psnr", "rd_psnr.png"), ("roi_psnr", "rd_roi.png"), ("bg_psnr", "rd_bg.png")]:
            fig, ax = plt.subplots(figsize=(6, 4))
            for m in ["A-uniform", "B-roi_qp", "C-fg_bg_split", "D-proposed"]:
                pts = sorted([r for r in prim if r["method"] == m and r[y] != ""],
                             key=lambda x: x["actual_kbps"])
                if pts:
                    ax.plot([p["actual_kbps"] for p in pts], [p[y] for p in pts],
                            "o-", label=m)
            ax.set_xlabel("actual kbps")
            ax.set_ylabel(y)
            ax.set_title(f"{PRIMARY_CLIP.stem}: {y} (locked protocol)")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out / fn)
            plt.close(fig)
            plots.append(fn)
    except Exception as e:
        plots = [f"plot-failed: {e}"]

    provenance = {
        "phase": "phase4_sota", "timestamp_utc": utcnow(), "command": cmd,
        "git_commit": git_hash(), "ffmpeg": ffmpeg_version(),
        "python": platform.python_version(),
        "cpu": {"model": open("/proc/cpuinfo").read().split("model name")[1].split(":")[1].split("\n")[0].strip()
                if os.path.exists("/proc/cpuinfo") else platform.processor(),
                "logical_cpus": os.cpu_count(), "gpu": "none (CPU-only)"},
        "fairness_lock": {
            "source": str(PRIMARY_CLIP), "control": str(CONTROL_CLIP),
            "resolution": "native per clip (motion 1280x720, empty 1920x1080)",
            "gop": GOP, "keyint_min": KEYINT_MIN, "codec": CODEC, "preset": PRESET,
            "targets_primary_v2_method_specific": METHOD_TARGETS,
            "targets_primary_used": {
                display: (METHOD_TARGETS[key] if use_default_ladder else targets)
                for key, display in methods
            },
            "targets_primary_v1": TARGETS,
            "targets_control": CONTROL_TARGETS,
            "pixel_format": YUV_PIX_FMT,
            "roi_reconstruction": "direct planar yuv420p background resize; source Y/U/V "
                                  "samples restored within source boxes dilated by 8px; "
                                  "no RGB conversion in encode path",
            "proposed_scale_policy": "fixed risk bins 0.35/0.60/1.00; no ROI => 1.0",
            "ladder_rationale": "anchor steep so dense LOW points; ROI methods shallow "
                                "with pre-blur ceiling so HIGH points extend hi; same "
                                "codec/preset/GOP/clip/frames/eval; method-specific "
                                "target rates; one-pass x265 ABR with maxrate 1.5x target",
            "profile": "Main", "color_range": "tv",
            "color_space": "bt709", "color_primaries": "bt709",
            "color_transfer": "bt709", "audio": "disabled for all methods",
            "bitrate_measurement": "MP4 file size including container overhead * 8 / "
                                   "(source frame count / source fps); video only",
            "roi_metric": "per-frame pixel-weighted PSNR and SSIM-map mean over the "
                          "union of source boxes dilated by 8px; frame means aggregated; "
                          "box core and guard ring reported separately",
            "roi_qp_label_note": "ROI-QP is the historical method label; implementation "
                                 "is background downscale + ROI restore before uniform "
                                 "x265, not per-region encoder QP control",
            "bd_primary_metric": BD_PRIMARY, "bd_secondary_metric": BD_SECONDARY,
            "bd_eligible": BD_ELIGIBLE,
            "bd_gate": (f">={BD_MIN_POINTS} measured/curve, >={BD_MIN_OVERLAP_POINTS} "
                        f"of EACH curve inside shared, >={BD_MIN_OVERLAP_DB}dB shared, "
                        f"finite cubic fits RMSE<={BD_MAX_FIT_RMSE}, interpolation only"),
            "detections": "one shared YOLOv8n pass per source frame, conf 0.30, cached JSON",
            "roi_mask": "source boxes + 8px dilation, union per frame; same clipped "
                        "source-coordinate bounds restored before encoding; never from "
                        "outputs",
            "hour_fixed": 14, "risk_thresholds": [0.30, 0.65],
            "bg_scales": BG_POLICIES,
            "detection_metric": "detector consistency (same YOLO both sides), NOT independent accuracy",
            "old_bd_rate_-87.95": "historical/under-review; never reused; see bd_diagnostics.json",
            "excluded": "crowd/night/4K-day_person (resource/scope); learned methods literature-only"},
        "protocol_changes": [
            "pre-results fix: eval_pair list-aliasing bug (P=S=... shared one list) found via smoke values; fixed before any final CSV written",
            "pre-results fix: added DILATE-px union to ROI metric mask per protocol section 6 (encoding path unchanged)",
            "added --resume to reuse existing encodes after interruption; metrics always recomputed",
            "pre-results fix: single shared YOLO instance for all recounts (per-run reloads leaked memory); recount semantics unchanged",
            "v2 amendment: method-specific target-bitrate ladders + ROI-PSNR primary + per-comparison validity; C-fg_bg_split classified ineligible-by-design (frozen static bg, zero overlap), kept in tables/plots, excluded from aggregate",
            "v3 amendment: corrected prior bgr24 path that selected gbrp/HEVC Rext 4:4:4 while uniform used yuv420p/Main",
            "v4 correction: standard planar I420 Y/U/V offsets; video-only outputs across all methods; strict metadata and decoded-frame validation; fixed Proposed risk scales without bitrate relaxation; ROI cache union-area statistics recorded",
            "v5 correction: align clipped 8px ROI restoration with the dilated ROI metric and report box-core/guard-ring quality separately"],
        "inputs": {
            "primary_sha256": sha256_file(PRIMARY_CLIP),
            "control_sha256": sha256_file(CONTROL_CLIP),
            "detector_model_sha256": sha256_file(MODEL_PATH) if MODEL_PATH.exists() else None,
            "roi_cache_stats_file": "roi_cache_stats.json",
        },
        "counts": {"encode_failures": stats["encode_failures"],
                   "validation_failures": stats["validation_failures"],
                   "metric_failures": stats["metric_failures"],
                   "detection_failures": stats["detection_failures"],
                   "valid_runs": len(runs)},
        "runtime_s": round(time.perf_counter() - t_start, 1),
    }
    with open(out / "provenance.json", "w") as f:
        json.dump(provenance, f, indent=2)
    with open(out / "SUMMARY.md", "w") as f:
        f.write(f"# Phase-4 locked SOTA comparison\n\nCommand: `{cmd}`\n\n")
        f.write("## Encoding and bitrate note\n")
        f.write("All methods output video-only HEVC Main/yuv420p, BT.709 limited-range. "
                "Spatial reconstruction uses planar Y/U/V directly; background resizing "
                "is lossy, and x265 encoding is lossy. Actual bitrate is video-only MP4 "
                "file size (including container overhead) divided by source duration. "
                "The Uniform path is one encoder pass; ROI methods reconstruct one raw "
                "frame before one encoder pass. ROI restoration covers the same "
                "8-pixel-dilated source-box union used by the dilated ROI metric; "
                "box core and guard ring are reported separately.\n\n")
        f.write("## Matched-bitrate (primary clip)\n")
        for r in sorted([x for x in runs if x["clip"] == PRIMARY_CLIP.stem],
                        key=lambda x: (x["target_kbps"], x["method"])):
            f.write(f"- {r['method']} @{r['target_kbps']}: actual={r['actual_kbps']} "
                    f"PSNR={r['psnr']} ROI={r['roi_psnr']} "
                    f"core={r['roi_core_psnr']} guard={r['roi_guard_psnr']} "
                    f"BG={r['bg_psnr']} det={r['det_consistency']}\n")
        f.write(f"\n## BD-rate (v4: primary={BD_PRIMARY}, secondary={BD_SECONDARY})\nReported={bd['reported']}; {bd.get('reason', '')}\n")
        for metric in [BD_PRIMARY, BD_SECONDARY]:
            md = bd["metrics"].get(metric, {})
            for m, c in md.get("comparisons", {}).items():
                f.write(f"- {metric} {m}: valid={c.get('valid')} "
                        f"bd_rate={c.get('bd_rate_pct')} overlap={c.get('overlap_db')}dB "
                        f"shared={c.get('shared_interval')} "
                        f"nA/nT={c.get('n_anchor')}/{c.get('n_test')} "
                        f"inA/inT={c.get('n_overlap_anchor')}/{c.get('n_overlap_test')} "
                        f"rmseA/rmseT={c.get('anchor_fit_rmse')}/{c.get('test_fit_rmse')} "
                        f"reason={c.get('reason')}\n")
    print(f"[phase4] done in {provenance['runtime_s']}s -> {out}")
    print(f"[phase4] BD-rate reported={bd['reported']} {bd.get('reason', '')}")
    if failures:
        print(f"[phase4] {len(failures)} failures; see {out / 'failures.csv'}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
