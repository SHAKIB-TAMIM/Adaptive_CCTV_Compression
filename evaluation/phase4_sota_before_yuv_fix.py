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
Raw pipe (no lossy mp4v intermediate): BGR frames piped via rawvideo stdin.
Control clip day_empty runs at 2 points (300/1200) to verify no-ROI behavior.

PROTOCOL_AMENDMENT v2 (2026-10-08, this file):
  v1 used one shared ladder [300,600,1200,2400] for all primary methods and an
  all-or-nothing gate over all 3 comparisons on global PSNR. That ladder is too
  sparse: anchor/global spans 36.5-45.2dB while ROI methods span ~33.5-40.5dB,
  so at most 1-2 anchor points fall inside the shared interval (strict
  >=4-inside fails even for B/D), and frozen-C has zero overlap by design.
  v2 therefore: (a) method-specific CBR ladders chosen from measured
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
from evaluate import per_roi_metrics, mask_background_metrics  # noqa: E402

MODEL_PATH = PROJECT_DIR / "models" / "yolov8n.pt"
CONF = 0.30
DILATE = 8
GOP = 60
KEYINT_MIN = 30
PRESET = "medium"
CODEC = "libx265"
# v2 method-specific CBR ladders (targets in kbps; actuals recorded, never forced).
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
}
TARGETS = [300, 600, 1200, 2400]  # kept for --targets default / backward compat
# BD-rate metrics: primary ROI-PSNR (thesis primary result), secondary global.
BD_PRIMARY = "roi_psnr"
BD_SECONDARY = "psnr"
BD_ELIGIBLE = ["B-roi_qp", "D-proposed"]  # C-fg_bg_split ineligible by design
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


def dilated_union_mask(boxes, w, h, dilate=DILATE):
    mask = np.zeros((h, w), dtype=bool)
    for b in boxes:
        x1, y1, x2, y2 = [int(v) for v in b["bbox"]]
        x1 = max(0, x1 - dilate); y1 = max(0, y1 - dilate)
        x2 = min(w, x2 + dilate); y2 = min(h, y2 + dilate)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
    return mask


def bg_reconstruct(frame, scale):
    h, w = frame.shape[:2]
    bw, bh = max(1, int(w * scale)), max(1, int(h * scale))
    small = cv2.resize(frame, (bw, bh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# ── Encoders ─────────────────────────────────────────────────────────────────
def ffmpeg_base_args(codec=CODEC, preset=PRESET, bitrate=600):
    return ["-c:v", codec, "-preset", preset, "-b:v", f"{bitrate}k",
            "-maxrate", f"{int(bitrate * 1.5)}k", "-bufsize", f"{bitrate * 2}k",
            "-g", str(GOP), "-keyint_min", str(KEYINT_MIN)]


def encode_uniform(src, dst, bitrate):
    """Method A: direct libx265 encode (existing helper, GOP added via extra_flags)."""
    return encode_ffmpeg(str(src), str(dst), CODEC, bitrate, PRESET,
                         extra_flags=["-g", str(GOP), "-keyint_min", str(KEYINT_MIN)])


def encode_roi_path(src, dst, bitrate, cache, mode):
    """Methods B/C/D: frame-path reconstruction piped LOSSLESSLY via rawvideo
    stdin (no mp4v intermediate — double-compression confound removed)."""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cmd = (["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"] +
           ffmpeg_base_args(bitrate=bitrate) + [str(dst)])
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frozen_bg = None
    prev_gray = None
    idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            boxes = cache[idx]["boxes"] if idx < len(cache) else []
            if mode == "roi_qp":
                recon = bg_reconstruct(frame, BG_POLICIES["roi_qp"])
                for b in boxes:
                    x1, y1, x2, y2 = [max(0, min(int(v), w if i % 2 == 0 else h))
                                      for i, v in enumerate(b["bbox"])]
                    if x2 > x1 and y2 > y1:
                        recon[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
            elif mode == "fg_bg":
                if frozen_bg is None:  # frame-0 background, built once
                    frozen_bg = bg_reconstruct(frame, 0.5)
                recon = frozen_bg.copy()
                for b in boxes:
                    x1, y1, x2, y2 = [max(0, min(int(v), w if i % 2 == 0 else h))
                                      for i, v in enumerate(b["bbox"])]
                    if x2 > x1 and y2 > y1:
                        recon[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
            elif mode == "proposed":
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                sc = float(np.mean(cv2.absdiff(gray, prev_gray))) / 128.0 \
                    if prev_gray is not None else 0.0
                prev_gray = gray
                area = sum(max(0, b["bbox"][2] - b["bbox"][0]) *
                           max(0, b["bbox"][3] - b["bbox"][1]) for b in boxes)
                r = risk_score([{"priority": b.get("priority", "medium")} for b in boxes],
                               area / (w * h), 14, sc)
                scale = (BG_POLICIES["proposed_normal"] if r < 0.30 else
                         BG_POLICIES["proposed_alert"] if r < 0.65 else
                         BG_POLICIES["proposed_critical"])
                recon = frame.copy() if scale >= 1.0 else bg_reconstruct(frame, scale)
                for b in boxes:
                    x1, y1, x2, y2 = [max(0, min(int(v), w if i % 2 == 0 else h))
                                      for i, v in enumerate(b["bbox"])]
                    if x2 > x1 and y2 > y1:
                        recon[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
            else:
                raise ValueError(f"unknown mode {mode}")
            proc.stdin.write(recon.tobytes())
            idx += 1
    finally:
        cap.release()
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        rc = proc.wait()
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
    return p, float(ssim(g_o, g_r, data_range=255))


def eval_pair(orig_path, recon_path, cache, max_frames=10 ** 9):
    """Whole + ROI + background PSNR/SSIM over identical frames."""
    cap_a = cv2.VideoCapture(str(orig_path))
    cap_b = cv2.VideoCapture(str(recon_path))
    P, S, RP, RS, BP, BS = [], [], [], [], [], []
    n_roi_frames = 0
    idx = n = 0
    while n < max_frames:
        ok_a, fa = cap_a.read()
        ok_b, fb = cap_b.read()
        if not ok_a or not ok_b:
            break
        if fa.shape != fb.shape:
            fb = cv2.resize(fb, (fa.shape[1], fa.shape[0]))
        p, s = full_metrics(fa, fb)
        P.append(p); S.append(s)
        boxes = cache[idx]["bbox_list"] if idx < len(cache) else []
        # ROI metric mask: cached source boxes + DILATE px, union (protocol §6).
        # Encoding behavior is unchanged; only the measurement mask dilates.
        H, W = fa.shape[:2]
        mboxes = []
        for x1, y1, x2, y2 in boxes:
            mboxes.append([max(0, x1 - DILATE), max(0, y1 - DILATE),
                           min(W, x2 + DILATE), min(H, y2 + DILATE)])
        boxes = [b for b in mboxes if b[2] > b[0] and b[3] > b[1]]
        if boxes:
            n_roi_frames += 1
            pr = per_roi_metrics(fa, fb, boxes)
            vals_p = [r["psnr"] for r in pr if r.get("psnr") is not None]
            vals_s = [r["ssim"] for r in pr if r.get("ssim") is not None]
            if vals_p:
                RP.append(float(np.mean(vals_p)))
            if vals_s:
                RS.append(float(np.mean(vals_s)))
        b = mask_background_metrics(fa, fb, boxes)
        if b[0] is not None and np.isfinite(b[0]):
            BP.append(b[0])
        if b[1] is not None:
            BS.append(b[1])
        idx += 1
        n += 1
    cap_a.release()
    cap_b.release()
    m = lambda v: round(float(np.mean(v)), 4) if v else ""
    return {"psnr": m(P), "ssim": m(S), "roi_psnr": m(RP), "roi_ssim": m(RS),
            "bg_psnr": m(BP), "bg_ssim": m(BS), "frames": n, "roi_frames": n_roi_frames}


def main():
    ap = argparse.ArgumentParser(description="Phase-4 locked SOTA comparison")
    ap.add_argument("--output", default=str(PROJECT_DIR / "experiments" / "phase4_sota"))
    ap.add_argument("--smoke", action="store_true",
                    help="1-point Proposed-vs-ROI-QP difference proof only")
    ap.add_argument("--targets", default=",".join(map(str, TARGETS)))
    ap.add_argument("--resume", action="store_true",
                    help="skip encodes whose output file already exists (metrics still recomputed)")
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    cmd = " ".join(sys.argv)
    targets = [int(x) for x in args.targets.split(",") if x.strip()]

    detector = create_detector("yolo", str(MODEL_PATH))
    stats = {"encode_failures": 0, "metric_failures": 0}

    def get_cache(clip):
        cp = out / f"cache_{clip.stem}.json"
        return build_box_cache(clip, cp, detector)

    # ── Smoke test ──
    if args.smoke:
        cache = get_cache(PRIMARY_CLIP)
        sm = {}
        for mode, name in [("roi_qp", "smoke_roiqp"), ("proposed", "smoke_proposed")]:
            dst = out / f"{name}_300kbps.mp4"
            res, dt = encode_roi_path(PRIMARY_CLIP, dst, 300, cache, mode)
            assert res, f"smoke encode failed: {mode}"
            import hashlib
            h = hashlib.sha256(dst.read_bytes()).hexdigest()[:16]
            sm[mode] = {"sha16": h, "bytes": dst.stat().st_size, "seconds": round(dt, 1)}
        print(json.dumps(sm, indent=2))
        assert sm["roi_qp"]["sha16"] != sm["proposed"]["sha16"], "methods identical — flaw NOT fixed"
        print("[smoke] PASS: Proposed and ROI-QP produce different outputs")
        return

    # ── Full locked run ──
    methods = [("uniform", "A-uniform"), ("roi_qp", "B-roi_qp"),
               ("fg_bg", "C-fg_bg_split"), ("proposed", "D-proposed")]
    # v2: method-specific primary ladders; --targets override applies to all
    # methods only when explicitly given (default run uses METHOD_TARGETS).
    use_default_ladder = (args.targets == ",".join(map(str, TARGETS)))
    clips = [(PRIMARY_CLIP, None, "primary"),  # None = per-method ladder
             (CONTROL_CLIP, CONTROL_TARGETS, "control-noROI")]
    # One shared YOLO instance for all recounts (per-run reloads leaked memory
    # and got the run OOM-killed; fixed pre-results, documented here).
    try:
        from ultralytics import YOLO
        yolo_shared = YOLO(str(MODEL_PATH)) if MODEL_PATH.exists() else None
    except Exception as e:
        print(f"[phase4] YOLO unavailable for recount: {e}")
        yolo_shared = None
    runs, roi_rows = [], []
    for clip, targs, role in clips:
        cap = cv2.VideoCapture(str(clip))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur = nframes / fps
        cap.release()
        cache_raw = get_cache(clip)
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
                else:
                    res, enc_t = encode_roi_path(clip, dst, br, cache_raw, mkey)
                if res is None:
                    stats["encode_failures"] += 1
                    print(f"[phase4] FAILED {mname} {clip.stem} @{br}")
                    continue
                try:
                    qm = eval_pair(clip, dst, cache)
                except Exception as e:
                    stats["metric_failures"] += 1
                    print(f"[phase4] METRIC-FAIL {mname} {clip.stem} @{br}: {e}")
                    continue
                fsize = dst.stat().st_size
                actual = (fsize * 8 / 1000) / dur
                bpp = (fsize * 8) / (w * h * nframes)
                try:
                    det_recall = compute_detection_recall(
                        str(clip), str(dst), yolo_shared)
                except Exception:
                    det_recall = ""
                row = {"method": mname, "clip": clip.stem, "role": role,
                       "target_kbps": br, "actual_kbps": round(actual, 1),
                       "bpp": round(bpp, 5), "encode_time_s": round(enc_t, 1),
                       "frames": qm["frames"], "roi_frames": qm["roi_frames"],
                       **{k: qm[k] for k in
                          ("psnr", "ssim", "roi_psnr", "roi_ssim", "bg_psnr", "bg_ssim")},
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
              "det_consistency", "encode_time_s", "frames", "roi_frames"]
    write_csv(out / "runs.csv", runs, fields)
    write_csv(out / "roi_metrics.csv", roi_rows, fields)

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

    bd = {"protocol": "v2 (see module docstring PROTOCOL_AMENDMENT)",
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
            "targets_primary_v1": TARGETS,
            "targets_control": CONTROL_TARGETS,
            "ladder_rationale": "anchor steep so dense LOW points; ROI methods shallow "
                                "with pre-blur ceiling so HIGH points extend hi; same "
                                "codec/preset/GOP/clip/frames/eval, only CBR targets differ",
            "bd_primary_metric": BD_PRIMARY, "bd_secondary_metric": BD_SECONDARY,
            "bd_eligible": BD_ELIGIBLE,
            "bd_gate": (f">={BD_MIN_POINTS} measured/curve, >={BD_MIN_OVERLAP_POINTS} "
                        f"of EACH curve inside shared, >={BD_MIN_OVERLAP_DB}dB shared, "
                        f"finite cubic fits RMSE<={BD_MAX_FIT_RMSE}, interpolation only"),
            "detections": "one shared YOLOv8n pass per source frame, conf 0.30, cached JSON",
            "roi_mask": "source boxes + 8px dilation, union per frame; never from outputs",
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
            "v2 amendment: method-specific CBR ladders + ROI-PSNR primary + per-comparison validity; C-fg_bg_split classified ineligible-by-design (frozen static bg, zero overlap), kept in tables/plots, excluded from aggregate; documented in module docstring, not silent"],
        "counts": {"encode_failures": stats["encode_failures"],
                   "metric_failures": stats["metric_failures"]},
        "runtime_s": round(time.perf_counter() - t_start, 1),
    }
    with open(out / "provenance.json", "w") as f:
        json.dump(provenance, f, indent=2)
    with open(out / "SUMMARY.md", "w") as f:
        f.write(f"# Phase-4 locked SOTA comparison\n\nCommand: `{cmd}`\n\n")
        f.write("## Double-compression note\nRaw pipe used (no mp4v intermediate); "
                "uniform path is single-encode by construction.\n\n")
        f.write("## Matched-bitrate (primary clip)\n")
        for r in sorted([x for x in runs if x["clip"] == PRIMARY_CLIP.stem],
                        key=lambda x: (x["target_kbps"], x["method"])):
            f.write(f"- {r['method']} @{r['target_kbps']}: actual={r['actual_kbps']} "
                    f"PSNR={r['psnr']} ROI={r['roi_psnr']} BG={r['bg_psnr']} det={r['det_consistency']}\n")
        f.write(f"\n## BD-rate (v2: primary={BD_PRIMARY}, secondary={BD_SECONDARY})\nReported={bd['reported']}; {bd.get('reason', '')}\n")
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
    print(f"[phase4] done in {provenance['runtime_s']}s → {out}")
    print(f"[phase4] BD-rate reported={bd['reported']} {bd.get('reason', '')}")


if __name__ == "__main__":
    main()
