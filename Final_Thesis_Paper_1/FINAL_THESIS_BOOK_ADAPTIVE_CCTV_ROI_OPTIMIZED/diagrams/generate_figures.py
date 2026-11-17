#!/usr/bin/env python3
"""Regenerate thesis figures from FINAL experiment evidence with serif typography.

Every figure is computed from the CSV/JSON/MP4 evidence in experiments/ and
data/. No value is hand-entered. Run from the repo root:
    python3 FINAL_THESIS_BOOK_ADAPTIVE_CCTV_ROI/diagrams/generate_figures.py
Outputs go to FINAL_THESIS_BOOK_ADAPTIVE_CCTV_ROI/figures/.
"""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Nimbus Roman"],
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.path.join(ROOT, "experiments")
FIG = os.path.join(ROOT, "FINAL_THESIS_BOOK_ADAPTIVE_CCTV_ROI", "figures")

def read_csv(path):
    with open(os.path.join(ROOT, path)) as f:
        return list(csv.DictReader(f))

# ---------- Phase 1 overview ----------
cdnet = read_csv("experiments/phase1_public/cdnet_scene_results.csv")
ucf = read_csv("experiments/phase1_public/ucf_video_results.csv")
fig, ax = plt.subplots(figsize=(6.5, 3.6))
labels, means, stds, agr = [], [], [], []
for r in cdnet:
    labels.append(r["scene"].replace("cdnet-", ""))
    means.append(float(r["risk_mean"])); stds.append(float(r["risk_std"]))
    agr.append(float(r["agreement_in_roi"]))
for r in ucf:
    tag = r["video"].replace("ucf-", "") + ("*" if "Fighting" in r["video"] else "")
    labels.append(tag)
    means.append(float(r["risk_mean"])); stds.append(float(r["risk_std"]))
    agr.append(np.nan)
x = np.arange(len(labels))
from matplotlib.lines import Line2D
bars = ax.bar(x, means, yerr=stds, capsize=4, color="#40628c", edgecolor="black")
for i, a in enumerate(agr):
    if not np.isnan(a):
        ax.plot(i, a, marker="D", color="#c0392b", markersize=8)
        ax.text(i, min(a + 0.06, 1.02), f"{a:.3f}", ha="center", fontsize=9, color="#c0392b")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
ax.set_ylim(0, 1.18); ax.set_ylabel("Risk score / agreement")
ax.set_title("Phase 1: heuristic risk (bars, mean $\\pm$ std) vs. motion agreement\n"
             "(diamonds, CDnet) and clip labels (UCF; * = training-split, clip label only)",
             fontsize=10)
ax.legend([bars, Line2D([0], [0], marker="D", color="#c0392b", markersize=8,
          linestyle="None")],
          ["Risk mean ± std", "Agreement (CDnet)"], loc="upper right", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_phase1_overview.png")); plt.close(fig)

# ---------- Phase 2 ROC + PR (recomputed from FULL_descriptive predictions) ----------
preds = read_csv("experiments/phase2_calibration/predictions.csv")
full = [r for r in preds if r["fold"] == "FULL_descriptive" and r["model"] == "logistic"]
y = np.array([int(r["label"]) for r in full], dtype=float)
s = np.array([float(r["p_hat"]) for r in full], dtype=float)
thr = np.unique(np.concatenate([[0.0], s, [1.0]]))
tpr, fpr, prec = [], [], []
for t in sorted(thr, reverse=True):
    p = (s >= t).astype(float)
    tp = np.sum((p == 1) & (y == 1)); fp = np.sum((p == 1) & (y == 0))
    fn = np.sum((p == 0) & (y == 1)); tn = np.sum((p == 0) & (y == 0))
    tpr.append(tp / max(tp + fn, 1)); fpr.append(fp / max(fp + tn, 1))
    prec.append(tp / max(tp + fp, 1))
tpr, fpr, prec = map(np.array, (tpr, fpr, prec))
order = np.argsort(fpr, kind="stable")
try:
    from sklearn.metrics import roc_auc_score, average_precision_score
    auc = float(roc_auc_score(y, s))
    prauc = float(average_precision_score(y, s))
    prname = "AP"
except Exception:
    auc = float(np.trapezoid(tpr[order], fpr[order]))
    mask = tpr > 0
    order_r = np.argsort(tpr[mask], kind="stable")
    prauc = float(np.trapezoid(prec[mask][order_r], tpr[mask][order_r]))
    prname = "trapezoid AUC"
mask = tpr > 0
order_r = np.argsort(tpr[mask], kind="stable")
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1))
axes[0].plot(fpr[order], tpr[order], color="#1f4e79", lw=2)
axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
axes[0].set_title(f"ROC, FULL apparent (AUC={auc:.4f})"); axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1.02)
axes[1].plot(tpr[order_r], prec[mask][order_r], color="#1f4e79", lw=2)
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
axes[1].set_title(f"PR curve, FULL apparent ({prname}={prauc:.4f})")
axes[1].set_xlim(0, 1); axes[1].set_ylim(0, 1.02)
fig.suptitle("Phase 2: full-set apparent curves (in-sample, n=64; not generalization evidence)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_phase2_roc_pr.png")); plt.close(fig)
print(f"recomputed AUC={auc:.4f} (evidence: 0.9962)  PR-AUC={prauc:.4f} (evidence: 0.9903)")

# ---------- Phase 2 reliability ----------
cal = read_csv("experiments/phase2_calibration/calibration_table.csv")
mp = np.array([float(r["mean_pred"]) for r in cal])
ob = np.array([float(r["observed_rate"]) for r in cal])
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(mp, ob, "o-", color="#1f4e79", lw=2, markersize=7, label="Observed rate")
ax.plot([0, 1], [0, 1], "--", color="#c0392b", lw=1.5, label="Ideal calibration")
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed positive rate")
ax.set_title("Phase 2: reliability diagram, FULL descriptive fit (n=64)")
ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1.05); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_phase2_reliability.png")); plt.close(fig)

# ---------- Phase 4 RD curves ----------
runs = read_csv("experiments/phase4_sota/roi_metrics.csv")
prim = [r for r in runs if r["clip"] == "motion_only"]
methods = [("A-uniform", "Uniform", "#1f4e79", "o"),
           ("B-roi_qp", "ROI-QP", "#5b8c3e", "s"),
           ("C-fg_bg_split", "FG/BG split", "#c0392b", "^"),
           ("D-proposed", "Proposed ROI", "#7d4f9d", "D")]
for metric, fname, title in [("psnr", "fig_phase4_rd_psnr.png", "Global PSNR"),
                             ("roi_psnr", "fig_phase4_rd_roi.png", "ROI-PSNR"),
                             ("bg_psnr", "fig_phase4_rd_bg.png", "Background PSNR")]:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for key, name, col, mk in methods:
        pts = sorted([r for r in prim if r["method"] == key], key=lambda r: float(r["actual_kbps"]))
        x = [float(r["actual_kbps"]) for r in pts]
        yy = [float(r[metric]) for r in pts if r[metric]]
        xx = [float(r["actual_kbps"]) for r in pts if r[metric]]
        ax.plot(xx, yy, marker=mk, color=col, lw=2, label=name)
        for xi, yi in zip(xx, yy):
            ax.text(xi, yi + 0.35, f"{yi:.1f}", ha="center", fontsize=8, color=col)
    ax.set_xlabel("Actual bitrate (kbps)"); ax.set_ylabel(f"{title} (dB)")
    ax.set_title(f"Phase 4: {title} vs. bitrate\n(motion_only, 720p, 235 frames, libx265)",
                 fontsize=10)
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname)); plt.close(fig)

# ---------- Phase 4 matched-bitrate comparison (600-kbps target rows) ----------
runs600 = [r for r in runs if r["clip"] == "motion_only" and r["target_kbps"] == "600"]
order = ["A-uniform", "B-roi_qp", "C-fg_bg_split", "D-proposed"]
match = sorted(runs600, key=lambda r: order.index(r["method"]))
fig, ax = plt.subplots(figsize=(6.5, 3.4))
names = [r["method"] for r in match]
roi = [float(r["roi_psnr"]) for r in match]
kbps = [float(r["actual_kbps"]) for r in match]
bars = ax.bar(names, roi, color=["#1f4e79", "#5b8c3e", "#8e44ad", "#7d4f9d"],
              edgecolor="black")
for b, v, k in zip(bars, roi, kbps):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f} dB\n({k:.0f} kbps)",
            ha="center", fontsize=9)
ax.set_ylabel("ROI-PSNR (dB)")
ax.set_title("Phase 4: matched-bitrate ROI quality (600-kbps target rows)")
ax.set_ylim(0, max(roi) * 1.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_phase4_matched.png")); plt.close(fig)

print("CSV-based figures written.")
