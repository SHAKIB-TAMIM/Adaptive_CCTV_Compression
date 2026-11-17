#!/usr/bin/env python3
"""
phase1_public_eval.py — PHASE 1 ONLY: sampled public-dataset evaluation.

Evaluates the frozen thesis pipeline (YOLOv8n detector + heuristic risk_score)
on verified public data with CPU-only sampled frames. No calibration, no
forensics, no SOTA baselines (Phases 2-4 are separate and not started).

Datasets (verified on disk, never modified):
  CDnet-2014: baseline/highway, baseline/pedestrians,
              baseline/streetCornerAtNight (frame JPGs + GT masks + temporalROI)
  UCF-Crime:  Normal_015, Normal_050 (normal=0, annotation-verified),
              Fighting002 (clip-level abnormal=1; absent from the supplied
              temporal-annotation pack because it is a training-split video)

Method per sampled frame (every Nth, default 30):
  1. YOLOv8n detect on 640px-wide downscale, conf 0.30 (existing interface).
  2. risk_score(rois, motion_area_frac, hour=14, scene_change) — hour fixed to
     14 for comparability across day/night scenes (documented limitation).
  3. CDnet: GT motion fraction = pixels==255 / total (CDnet labels), plus
     in-temporal-ROI flag; agreement = (n_rois>0) == (gt_motion>0.0005).
  4. UCF: clip-level label only (no frame annotations fabricated).

Outputs (new files under experiments/phase1_public/, nothing overwritten):
  provenance.json, cdnet_scene_results.csv, cdnet_samples.csv,
  ucf_video_results.csv, ucf_samples.csv, annotation_check.json, SUMMARY.md

Usage:
  python3 evaluation/phase1_public_eval.py [--sample-every 30] [--output experiments/phase1_public]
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

from dataset_loader import CDnetLoader  # noqa: E402
from detector import create_detector  # noqa: E402
from capture_stream import risk_score  # noqa: E402 (proven import pattern)

# ── Frozen Phase-1 configuration ────────────────────────────────────────────
CDNET_ROOT = PROJECT_DIR / "data" / "public" / "cdnet2014"
CDNET_SCENES = [
    ("baseline/highway/highway", "cdnet-highway"),
    ("baseline/pedestrians/pedestrians", "cdnet-pedestrians"),
    ("baseline/streetCornerAtNight/streetCornerAtNight", "cdnet-streetCornerAtNight"),
]
UCF_ROOT = PROJECT_DIR / "data" / "public" / "ucf_crime"
UCF_VIDEOS = [
    ("Normal/Normal_Videos_015_x264.mp4", "ucf-Normal_015", 0, "normal"),
    ("Normal/Normal_Videos_050_x264.mp4", "ucf-Normal_050", 0, "normal"),
    ("Abnormal/Fighting002_x264.mp4", "ucf-Fighting002", 1, "abnormal-fighting"),
]
UCF_ANNOTATION_FILE = (UCF_ROOT / "annotations" /
                       "Temporal_Anomaly_Annotation_For_Testing_Videos" /
                       "Txt_formate" / "Temporal_Anomaly_Annotation.txt")
MODEL_PATH = PROJECT_DIR / "models" / "yolov8n.pt"

SAMPLE_EVERY = 30
DETECT_WIDTH = 640
CONF = 0.30
HOUR_FIXED = 14
GT_MOTION_THRESHOLD = 0.0005  # GT motion fraction above which motion is "present"


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def git_hash():
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                           text=True, timeout=10, cwd=str(PROJECT_DIR))
        return r.stdout.strip() if r.returncode == 0 else "unavailable"
    except Exception:
        return "unavailable"


def cpu_info():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
            else:
                model = platform.processor() or "unknown"
    except Exception:
        model = platform.processor() or "unknown"
    try:
        mem_kb = int(subprocess.run(
            ["awk", "/MemTotal/{print $2}", "/proc/meminfo"],
            capture_output=True, text=True, timeout=10).stdout.strip())
        mem_gb = round(mem_kb / 1024 / 1024, 1)
    except Exception:
        mem_gb = "unknown"
    try:
        gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                             text=True, timeout=10).stdout.strip() or "none"
    except Exception:
        gpu = "none (CPU-only run)"
    return {"model": model, "logical_cpus": os.cpu_count(), "mem_gb": mem_gb, "gpu": gpu}


def downscale(frame, width=DETECT_WIDTH):
    h, w = frame.shape[:2]
    return cv2.resize(frame, (width, int(width * h / w)))


def frame_gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


# ── UCF annotation-pack check ───────────────────────────────────────────────
def check_ucf_annotations():
    """Parse the supplied txt pack; report presence/absence per video (no fabrication)."""
    result = {"pack_found": UCF_ANNOTATION_FILE.exists(),
              "pack_path": str(UCF_ANNOTATION_FILE), "entries": {}}
    entries = {}
    if result["pack_found"]:
        try:
            for line in UCF_ANNOTATION_FILE.read_text(errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    entries[parts[0]] = " ".join(parts[1:])
        except Exception as e:
            result["parse_error"] = str(e)
    for rel, _name, _label, _kind in UCF_VIDEOS:
        fname = os.path.basename(rel)
        result["entries"][fname] = entries.get(fname, "ABSENT (training-split video; clip-level label used)")
    result["normals_verified"] = all(
        "Normal" in str(result["entries"].get(os.path.basename(r), ""))
        for r, _, _, _ in UCF_VIDEOS[:2])
    return result


# ── CDnet scene evaluation ──────────────────────────────────────────────────
def eval_cdnet_scene(loader, scene_id, display, detector, sample_every, stats):
    paths = loader.get_paths(scene_id)
    frame_files = sorted(paths["input_dir"].glob("*.jpg"))
    gt_files = sorted(paths["gt_dir"].glob("*.png"))
    pairing_ok = (len(frame_files) == len(gt_files) and len(frame_files) > 0)
    roi = CDnetLoader._read_temporal_roi(paths["input_dir"].parent)
    info, _ = loader.load_scene(scene_id)
    rows = []
    prev_gray = None
    n_in_roi = 0
    agree = tp = tn = fp = fn = 0
    risks = []
    t0 = time.perf_counter()
    for idx in range(0, len(frame_files), sample_every):
        fpath, gpath = frame_files[idx], gt_files[idx] if idx < len(gt_files) else None
        frame = cv2.imread(str(fpath))
        if frame is None:
            stats["skipped_frames"] += 1
            continue
        gt = cv2.imread(str(gpath), cv2.IMREAD_GRAYSCALE) if gpath else None
        if gt is None:
            stats["skipped_frames"] += 1
            continue
        in_roi = True
        if roi:
            in_roi = roi[0] <= (idx + 1) <= roi[1]
        n_in_roi += 1 if in_roi else 0
        small = downscale(frame)
        gray = frame_gray(small)
        sc = float(np.mean(cv2.absdiff(gray, prev_gray))) / 128.0 if prev_gray is not None else 0.0
        prev_gray = gray
        try:
            rois = detector.detect(small, conf=CONF)
            stats["inferences"] += 1
        except Exception:
            stats["failed_frames"] += 1
            continue
        area = sum(max(0, r["bbox"][2] - r["bbox"][0]) *
                   max(0, r["bbox"][3] - r["bbox"][1]) for r in rois)
        area_frac = area / (small.shape[0] * small.shape[1])
        risk = risk_score(rois, area_frac, HOUR_FIXED, sc)
        risks.append(risk)
        gt_motion = float(np.mean(gt == 255))
        det = len(rois) > 0
        gt_pos = gt_motion > GT_MOTION_THRESHOLD
        if in_roi:
            agree += (det == gt_pos)
            tp += (det and gt_pos); tn += ((not det) and (not gt_pos))
            fp += (det and (not gt_pos)); fn += ((not det) and gt_pos)
        rows.append({"scene": display, "frame_idx": idx, "in_temporal_roi": int(in_roi),
                     "risk": round(float(risk), 4), "n_rois": len(rois),
                     "gt_motion_frac": round(gt_motion, 6)})
    dt = time.perf_counter() - t0
    r = np.array(risks)
    n_roi_samples = sum(1 for x in rows if x["in_temporal_roi"])
    return rows, {
        "scene": display, "scene_id": scene_id,
        "total_frames": len(frame_files), "gt_frames": len(gt_files),
        "pairing_ok": pairing_ok, "temporal_roi": list(roi) if roi else [],
        "sample_every": sample_every, "sampled_frames": len(rows),
        "in_roi_samples": n_roi_samples,
        "risk_mean": round(float(r.mean()), 4) if len(r) else "",
        "risk_std": round(float(r.std()), 4) if len(r) else "",
        "detection_rate": round(sum(1 for x in rows if x["n_rois"] > 0) / max(len(rows), 1), 4),
        "agreement_in_roi": round(agree / max(n_roi_samples, 1), 4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "seconds": round(dt, 1),
    }


# ── UCF video evaluation ────────────────────────────────────────────────────
def eval_ucf_video(rel, display, clip_label, detector, sample_every, stats):
    vpath = UCF_ROOT / rel
    cap = cv2.VideoCapture(str(vpath))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rows = []
    risks = []
    prev_gray = None
    idx = sampled = 0
    dets = 0
    t0 = time.perf_counter()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % sample_every == 0:
            small = downscale(frame)
            gray = frame_gray(small)
            sc = float(np.mean(cv2.absdiff(gray, prev_gray))) / 128.0 if prev_gray is not None else 0.0
            prev_gray = gray
            try:
                rois = detector.detect(small, conf=CONF)
                stats["inferences"] += 1
            except Exception:
                stats["failed_frames"] += 1
                idx += 1
                continue
            area = sum(max(0, r["bbox"][2] - r["bbox"][0]) *
                       max(0, r["bbox"][3] - r["bbox"][1]) for r in rois)
            area_frac = area / (small.shape[0] * small.shape[1])
            risk = risk_score(rois, area_frac, HOUR_FIXED, sc)
            risks.append(risk)
            dets += (len(rois) > 0)
            sampled += 1
            rows.append({"video": display, "frame_idx": idx, "risk": round(float(risk), 4),
                         "n_rois": len(rois), "clip_label": clip_label})
        else:
            # still advance prev_gray sparsely? No: keep sampled-only chain (documented).
            pass
        idx += 1
    cap.release()
    dt = time.perf_counter() - t0
    r = np.array(risks)
    if idx != total:
        stats["skipped_frames"] += abs(total - idx)
    return rows, {
        "video": display, "path": str(vpath), "clip_label": clip_label,
        "width": w, "height": h, "fps": round(float(fps), 2),
        "total_frames": idx, "container_frames": total,
        "sample_every": sample_every, "sampled_frames": sampled,
        "risk_mean": round(float(r.mean()), 4) if len(r) else "",
        "risk_std": round(float(r.std()), 4) if len(r) else "",
        "detection_rate": round(dets / max(sampled, 1), 4),
        "seconds": round(dt, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Phase-1 sampled public-dataset evaluation")
    ap.add_argument("--sample-every", type=int, default=SAMPLE_EVERY)
    ap.add_argument("--output", default=str(PROJECT_DIR / "experiments" / "phase1_public"))
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    cmd = " ".join(sys.argv)

    stats = {"inferences": 0, "skipped_frames": 0, "failed_frames": 0}
    print(f"[phase1] detector: YOLOv8n {MODEL_PATH} conf={CONF}, sample_every={args.sample_every}")
    detector = create_detector("yolo", str(MODEL_PATH))

    # CDnet
    loader = CDnetLoader(str(CDNET_ROOT))
    available = {s["id"] for s in loader.list_scenes()}
    cd_rows, cd_scenes, cd_samples = [], [], []
    for scene_id, display in CDNET_SCENES:
        if scene_id not in available:
            print(f"[phase1][WARN] CDnet scene missing on disk: {scene_id} — recorded, not substituted")
            cd_scenes.append({"scene": display, "scene_id": scene_id, "missing": True})
            continue
        rows, agg = eval_cdnet_scene(loader, scene_id, display, detector, args.sample_every, stats)
        cd_rows.extend(rows); cd_scenes.append(agg)
        print(f"[phase1] {display}: {agg['sampled_frames']}/{agg['total_frames']} "
              f"risk={agg['risk_mean']} agree={agg['agreement_in_roi']}")

    # UCF annotation verification (read-only)
    ann = check_ucf_annotations()
    print(f"[phase1] annotation pack found={ann['pack_found']}, "
          f"normals_verified={ann['normals_verified']}")

    # UCF videos
    ucf_rows, ucf_videos = [], []
    for rel, display, label, kind in UCF_VIDEOS:
        if not (UCF_ROOT / rel).exists():
            print(f"[phase1][WARN] UCF video missing: {rel} — recorded, not substituted")
            ucf_videos.append({"video": display, "path": str(UCF_ROOT / rel), "missing": True})
            continue
        rows, agg = eval_ucf_video(rel, display, label, detector, args.sample_every, stats)
        agg["kind"] = kind
        agg["annotation_status"] = ann["entries"].get(os.path.basename(rel), "UNKNOWN")
        ucf_rows.extend(rows); ucf_videos.append(agg)
        print(f"[phase1] {display}: {agg['sampled_frames']}/{agg['total_frames']} "
              f"risk={agg['risk_mean']} label={label}")

    # Write outputs (new files only)
    def write_csv(path, rows, fields):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fields})

    if cd_rows:
        write_csv(out / "cdnet_samples.csv", cd_rows,
                  ["scene", "frame_idx", "in_temporal_roi", "risk", "n_rois", "gt_motion_frac"])
    if cd_scenes:
        write_csv(out / "cdnet_scene_results.csv", cd_scenes,
                  ["scene", "scene_id", "total_frames", "gt_frames", "pairing_ok",
                   "temporal_roi", "sample_every", "sampled_frames", "in_roi_samples",
                   "risk_mean", "risk_std", "detection_rate", "agreement_in_roi",
                   "tp", "tn", "fp", "fn", "seconds"])
    if ucf_rows:
        write_csv(out / "ucf_samples.csv", ucf_rows,
                  ["video", "frame_idx", "risk", "n_rois", "clip_label"])
    if ucf_videos:
        write_csv(out / "ucf_video_results.csv", ucf_videos,
                  ["video", "path", "clip_label", "kind", "width", "height", "fps",
                   "total_frames", "container_frames", "sample_every", "sampled_frames",
                   "risk_mean", "risk_std", "detection_rate", "annotation_status", "seconds"])
    with open(out / "annotation_check.json", "w") as f:
        json.dump(ann, f, indent=2)

    provenance = {
        "phase": "phase1_public_eval", "timestamp_utc": utcnow(), "command": cmd,
        "git_commit": git_hash(), "cpu": cpu_info(),
        "config": {"sample_every": args.sample_every, "detect_width": DETECT_WIDTH,
                   "conf": CONF, "hour_fixed": HOUR_FIXED,
                   "gt_motion_threshold": GT_MOTION_THRESHOLD,
                   "detector": f"yolo yolov8n ({MODEL_PATH})",
                   "risk": "edge-node/capture_stream.py::risk_score (frozen)"},
        "datasets": {
            "cdnet_root": str(CDNET_ROOT), "cdnet_scenes": [s for s, _ in CDNET_SCENES],
            "ucf_root": str(UCF_ROOT),
            "ucf_videos": [r for r, _, _, _ in UCF_VIDEOS],
            "ucf_excluded": "Burglary/Burglary001_x264.mp4 (canonical file unverifiable in isolation; documented, not substituted)",
        },
        "counts": {"inferences": stats["inferences"], "skipped_frames": stats["skipped_frames"],
                   "failed_frames": stats["failed_frames"],
                   "cdnet_samples": len(cd_rows), "ucf_samples": len(ucf_rows)},
        "runtime_s": round(time.perf_counter() - t_start, 1),
        "notes": [
            "Hour fixed to 14 for all scenes for comparability (night-scene limitation documented).",
            "Scene change computed between consecutive SAMPLED frames (~30-frame gap).",
            "Fighting002 scored clip-level abnormal=1; absent from supplied annotation pack (training split).",
            "No calibration, forensics, or SOTA baselines in this phase.",
        ],
    }
    with open(out / "provenance.json", "w") as f:
        json.dump(provenance, f, indent=2)
    with open(out / "SUMMARY.md", "w") as f:
        f.write(f"# Phase-1 public evaluation\n\nCommand: `{cmd}`\n\n")
        f.write(f"Inferences: {stats['inferences']}, skipped: {stats['skipped_frames']}, "
                f"failed: {stats['failed_frames']}, runtime: {provenance['runtime_s']}s\n\n")
        for s in cd_scenes:
            f.write(f"- CDnet {s.get('scene')}: {s}\n")
        for v in ucf_videos:
            f.write(f"- UCF {v.get('video')}: {v}\n")
    print(f"[phase1] done in {provenance['runtime_s']}s → {out}")
    print(f"[phase1] inferences={stats['inferences']} skipped={stats['skipped_frames']} "
          f"failed={stats['failed_frames']}")


if __name__ == "__main__":
    main()
