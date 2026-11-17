#!/usr/bin/env python3
"""Frame-based thesis figures from REAL evidence (no fabricated boxes).

- fig_roi_overlay.png: frame 100 of data/thesis_clips/motion_only.mp4 with the
  actual YOLOv8n boxes from experiments/phase4_sota/cache_motion_only.json
  (8-px dilation, priority colours), i.e. the exact ROI geometry of Phase 4.
- fig_compression_compare.png: the same source frame as encoded by method A
  (uniform) and method D (proposed) at the 600-kbps target, with actual
  bitrate/PSNR/ROI-PSNR labels from experiments/phase4_sota/roi_metrics.csv.
- fig_tamper_example.png: evidence_original vs evidence_tampered ev_00050.jpg
  from experiments/phase3_forensics (blackout box (500,200,200,200)).
Run from repo root: python3 .../diagrams/generate_frame_figures.py
"""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import cv2

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Nimbus Roman"],
    "font.size": 11, "axes.titlesize": 12,
})

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "FINAL_THESIS_BOOK_ADAPTIVE_CCTV_ROI", "figures")

SRC = os.path.join(ROOT, "data", "thesis_clips", "motion_only.mp4")
CACHE = os.path.join(ROOT, "experiments", "phase4_sota", "cache_motion_only.json")

def grab(path, idx):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    cap.release()
    assert ok, path
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)

FRAME = 100
DIL = 8
PCOL = {"high": "#e74c3c", "medium": "#e69500", "low": "#2e86c1"}

# ---------- ROI overlay ----------
frame = grab(SRC, FRAME)
cache = json.load(open(CACHE))
entry = next(e for e in cache if e["frame_idx"] == FRAME)
H, W = frame.shape[:2]
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2))
axes[0].imshow(frame); axes[0].set_title("(a) Source frame #100", fontsize=10)
axes[0].axis("off")
axes[1].imshow(frame)
for b in entry["boxes"]:
    x1, y1, x2, y2 = b["bbox"]
    dx1, dy1 = max(x1 - DIL, 0), max(y1 - DIL, 0)
    dx2, dy2 = min(x2 + DIL, W - 1), min(y2 + DIL, H - 1)
    pr = b.get("priority", "medium")
    axes[1].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fc="none",
                                ec=PCOL[pr], lw=1.5))
    axes[1].add_patch(Rectangle((dx1, dy1), dx2 - dx1, dy2 - dy1, fc="none",
                                ec=PCOL[pr], lw=1.0, ls="--"))
    axes[1].text(x1, max(y1 - 6, 8), f'{pr} (cls {b.get("class")})',
                 color="white", fontsize=8,
                 bbox=dict(fc=PCOL[pr], ec="none", pad=1.5))
axes[1].set_title("(b) YOLOv8n box + 8-px dilation", fontsize=10)
axes[1].axis("off")
fig.suptitle("ROI construction from live detector output (real cache boxes, not illustration)",
             fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_roi_overlay.png")); plt.close(fig)
print("ROI overlay: frame 100 boxes:", entry["boxes"])

# ---------- Compression comparison ----------
runs = list(csv.DictReader(open(os.path.join(
    ROOT, "experiments/phase4_sota/roi_metrics.csv"))))
sel = {r["method"]: r for r in runs
       if r["clip"] == "motion_only" and r["target_kbps"] == "600"}
A = grab(os.path.join(ROOT, "experiments/phase4_sota",
                      "motion_only_A-uniform_600kbps.mp4"), FRAME)
D = grab(os.path.join(ROOT, "experiments/phase4_sota",
                      "motion_only_D-proposed_600kbps.mp4"), FRAME)
ra, rd = sel["A-uniform"], sel["D-proposed"]
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4))
axes[0].imshow(A); axes[0].axis("off")
axes[0].set_title(f"(a) A-uniform\n{float(ra['actual_kbps']):.1f} kbps, "
                  f"PSNR {float(ra['psnr']):.2f}, ROI {float(ra['roi_psnr']):.2f} dB",
                  fontsize=9)
axes[1].imshow(D); axes[1].axis("off")
axes[1].set_title(f"(b) D-proposed\n{float(rd['actual_kbps']):.1f} kbps, "
                  f"PSNR {float(rd['psnr']):.2f}, ROI {float(rd['roi_psnr']):.2f} dB",
                  fontsize=9)
fig.suptitle("Matched-bitrate comparison, frame 100 (600-kbps target, libx265)",
             fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_compression_compare.png")); plt.close(fig)

# ---------- Tamper example ----------
orig = cv2.cvtColor(cv2.imread(os.path.join(
    ROOT, "experiments/phase3_forensics/evidence_original/ev_00050.jpg")),
    cv2.COLOR_BGR2RGB)
tamp = cv2.cvtColor(cv2.imread(os.path.join(
    ROOT, "experiments/phase3_forensics/evidence_tampered/ev_00050.jpg")),
    cv2.COLOR_BGR2RGB)
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2))
axes[0].imshow(orig); axes[0].axis("off"); axes[0].set_title("(a) Pristine ev_00050.jpg")
axes[1].imshow(tamp); axes[1].axis("off")
axes[1].set_title("(b) Tampered: blackout box (500,200,200,200)")
axes[1].add_patch(Rectangle((500, 200), 200, 200, fc="none", ec="#e74c3c", lw=2))
fig.suptitle("Phase 3 tamper operation (real evidence frames)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_tamper_example.png")); plt.close(fig)
print("Frame figures written.")
