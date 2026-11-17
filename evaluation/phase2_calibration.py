#!/usr/bin/env python3
"""
phase2_calibration.py — PHASE 2 ONLY: interpretable logistic calibration.

Calibrates the FROZEN heuristic risk_score to manually verified second-level
person-presence labels (evaluation/labels/*.csv). Does not modify labels,
does not touch forensics/SOTA code, does not use YOLO outputs as ground truth.

Pre-specified design (fixed before results):
  Model: univariate logistic regression P(y=1) = sigmoid(a + b*risk),
         single predictor = frozen per-second mean risk. No extra predictors
         (n=64, 17 positives: anything larger would overfit).
  Splits (group-aware; positives live only in day_person):
    F1 test=day_empty  (train day_person+night: 17pos/21neg) — specificity only on test
    F2 test=night      (train day_person+day_empty: 17pos/26neg) — specificity only on test
    F3 test=day_person (train day_empty+night: 0pos/47neg) — DEGENERATE, no fit possible
    FULL descriptive fit on all 64 (apparent metrics only, not generalization)
  Threshold grid (predefined): 0.05..0.95 step 0.05; selected by max F1 on the
  TRAIN portion of each evaluable fold (never on the test fold).
  Baseline: frozen risk >= 0.30 (existing NORMAL/ALERT boundary).

Metrics reported only where mathematically valid; degenerate folds are
reported as degenerate, never filled with invented AUCs.

Usage:
  python3 evaluation/phase2_calibration.py [--output experiments/phase2_calibration]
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

from labels_util import load_labels  # noqa: E402
from detector import create_detector  # noqa: E402
from capture_stream import risk_score  # noqa: E402 (frozen pipeline)

LABEL_FILES = {
    "day_person": ("data/thesis_clips/day_person.mp4", "evaluation/labels/day_person.csv"),
    "day_empty": ("data/thesis_clips/day_empty.mp4", "evaluation/labels/day_empty.csv"),
    "night": ("data/thesis_clips/night.mp4", "evaluation/labels/night.csv"),
}
SAMPLE_EVERY_NTH = 5
DETECT_WIDTH = 640
CONF = 0.30
HOUR_FIXED = 14
THRESHOLD_GRID = [round(x, 2) for x in np.arange(0.05, 1.0, 0.05)]
BASELINE_THRESHOLD = 0.30
MODEL_PATH = PROJECT_DIR / "models" / "yolov8n.pt"


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def git_hash():
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                           text=True, timeout=10, cwd=str(PROJECT_DIR))
        return r.stdout.strip() if r.returncode == 0 else "unavailable"
    except Exception:
        return "unavailable"


def downscale(frame, width=DETECT_WIDTH):
    h, w = frame.shape[:2]
    return cv2.resize(frame, (width, int(width * h / w)))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def fit_logistic_1d(x, y):
    """Univariate logistic regression via sklearn (deterministic lbfgs)."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(solver="lbfgs", random_state=0)
    m.fit(np.asarray(x).reshape(-1, 1), np.asarray(y))
    return float(m.intercept_[0]), float(m.coef_[0][0]), {"solver": "lbfgs", "random_state": 0,
                                                          "sklearn": __import__("sklearn").__version__}


def pr_at_threshold(y_true, y_score, thr):
    y_true = np.asarray(y_true, int)
    pred = (np.asarray(y_score) >= thr).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "specificity": spec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def auc_safe(y_true, y_score):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y_true = np.asarray(y_true, int)
    if len(np.unique(y_true)) < 2:
        return None, None
    return (float(roc_auc_score(y_true, y_score)),
            float(average_precision_score(y_true, y_score)))


def brier(y_true, y_score):
    y_true = np.asarray(y_true, float)
    return float(np.mean((np.asarray(y_score, float) - y_true) ** 2))


def calibration_table(y_true, y_score, n_bins=5):
    y_true = np.asarray(y_true, float)
    y_score = np.asarray(y_score, float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = (y_score >= edges[i]) & (y_score < edges[i + 1] if i < n_bins - 1 else y_score <= 1.0)
        if m.sum():
            rows.append({"bin": f"[{edges[i]:.2f},{edges[i+1]:.2f}]",
                         "n": int(m.sum()), "mean_pred": round(float(y_score[m].mean()), 4),
                         "observed_rate": round(float(y_true[m].mean()), 4)})
    return rows


def extract_second_features(video_path, fps, n_seconds, detector, stats):
    """Frozen-pipeline per-second mean risk. Returns {second: {risk, n_rois, frames}}."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    per_frame = {}
    prev_gray = None
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % SAMPLE_EVERY_NTH == 0:
            small = downscale(frame)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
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
            frac = area / (small.shape[0] * small.shape[1])
            per_frame[idx] = (risk_score(rois, frac, HOUR_FIXED, sc), len(rois))
        idx += 1
    cap.release()
    if idx != total:
        stats["skipped_frames"] += abs(total - idx)
    out = {}
    for s in range(n_seconds):
        vals = [v for i, v in per_frame.items() if int(i // round(fps)) == s]
        if vals:
            out[s] = {"risk": float(np.mean([v[0] for v in vals])),
                      "n_rois": float(np.mean([v[1] for v in vals])),
                      "frames": len(vals)}
        else:
            stats["skipped_frames"] += 1
            out[s] = {"risk": 0.0, "n_rois": 0.0, "frames": 0}
    return out


def main():
    ap = argparse.ArgumentParser(description="Phase-2 logistic calibration (descriptive + group-aware)")
    ap.add_argument("--output", default=str(PROJECT_DIR / "experiments" / "phase2_calibration"))
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cmd = " ".join(sys.argv)
    stats = {"inferences": 0, "skipped_frames": 0, "failed_frames": 0}

    # 1. Audit labels (read-only)
    label_sets = {}
    for clip in LABEL_FILES:
        labels, errors = load_labels(str(BASE_DIR / "labels" / f"{clip}.csv"))
        assert not errors, f"label errors in {clip}: {errors}"
        label_sets[clip] = labels
    n_pos = sum(sum(v.values()) for v in label_sets.values())
    assert sum(len(v) for v in label_sets.values()) == 64 and n_pos == 17, "label drift!"

    # 2. Features (frozen pipeline)
    detector = create_detector("yolo", str(MODEL_PATH))
    fps_map = {"day_person": 60.0, "day_empty": 29.97, "night": 30.0}
    rows = []  # one row per labeled second
    for clip, (rel, _) in LABEL_FILES.items():
        feats = extract_second_features(PROJECT_DIR / rel, fps_map[clip],
                                        len(label_sets[clip]), detector, stats)
        for s, y in sorted(label_sets[clip].items()):
            rows.append({"clip": clip, "second": s, "label": y,
                         "risk": round(feats[s]["risk"], 4),
                         "n_rois": round(feats[s]["n_rois"], 2),
                         "frames": feats[s]["frames"]})

    # 3. Folds (pre-specified)
    folds = [
        {"id": "F1_test-day_empty", "train": ["day_person", "night"], "test": ["day_empty"],
         "note": "train 17pos/21neg; test all-negative: specificity/FPR only, no AUC/ROC"},
        {"id": "F2_test-night", "train": ["day_person", "day_empty"], "test": ["night"],
         "note": "train 17pos/26neg; test all-negative: specificity/FPR only, no AUC/ROC"},
        {"id": "F3_test-day_person", "train": ["day_empty", "night"], "test": ["day_person"],
         "note": "DEGENERATE: train has 0 positives; no fit possible; test all-positive: recall only"},
        {"id": "FULL_descriptive", "train": ["day_person", "day_empty", "night"],
         "test": ["day_person", "day_empty", "night"],
         "note": "apparent (in-sample) metrics only; NOT generalization evidence"},
    ]

    coef_rows, metric_rows, pred_rows, grid_rows, fold_table = [], [], [], [], []
    for f in folds:
        tr = [r for r in rows if r["clip"] in f["train"]]
        te = [r for r in rows if r["clip"] in f["test"]]
        ytr = [r["label"] for r in tr]
        npos = sum(ytr)
        entry = {"fold": f["id"], "train_clips": "+".join(f["train"]),
                 "test_clips": "+".join(f["test"]),
                 "n_train": len(tr), "train_pos": npos, "train_neg": len(tr) - npos,
                 "n_test": len(te), "test_pos": sum(r["label"] for r in te),
                 "test_neg": len(te) - sum(r["label"] for r in te), "note": f["note"]}
        if npos == 0 or npos == len(tr):
            entry.update({"status": "DEGENERATE — no fit (single-class train)",
                          "a": "", "b": "", "threshold": ""})
            # baseline still reportable on test
            yte = [r["label"] for r in te]
            ste = [r["risk"] for r in te]
            m = pr_at_threshold(yte, ste, BASELINE_THRESHOLD)
            m.update({"fold": f["id"], "model": "baseline-frozen-risk@0.30",
                      "auc": "", "pr_auc": "", "brier": round(brier(yte, ste), 4)})
            metric_rows.append(m)
            for r in te:
                pred_rows.append({"fold": f["id"], "model": "baseline", "clip": r["clip"],
                                  "second": r["second"], "label": r["label"],
                                  "risk": r["risk"], "p_hat": "", "pred": int(r["risk"] >= BASELINE_THRESHOLD)})
        else:
            a, b, cfg = fit_logistic_1d([r["risk"] for r in tr], ytr)
            coef_rows.append({"fold": f["id"], "a_intercept": round(a, 4), "b_risk": round(b, 4),
                              "n_train": len(tr), "train_pos": npos, **{f"solver": cfg["solver"]}})
            # threshold grid on TRAIN only (predefined grid)
            yte = [r["label"] for r in te]
            ste = [r["risk"] for r in te]
            ptr = sigmoid(a + b * np.array([r["risk"] for r in tr]))
            best_thr, best_f1 = BASELINE_THRESHOLD, -1.0
            for thr in THRESHOLD_GRID:
                m = pr_at_threshold(ytr, ptr, thr)
                grid_rows.append({"fold": f["id"], "threshold": thr, "train_f1": round(m["f1"], 4),
                                  "train_precision": round(m["precision"], 4),
                                  "train_recall": round(m["recall"], 4)})
                if m["f1"] > best_f1:
                    best_f1, best_thr = m["f1"], thr
            entry.update({"status": "fitted", "a": round(a, 4), "b": round(b, 4),
                          "threshold": best_thr, "threshold_rule": "max train F1 over predefined grid"})
            pte = sigmoid(a + b * np.array(ste))
            for name, scores, thr in [("logistic", pte, best_thr), ("baseline-frozen-risk@0.30", ste, BASELINE_THRESHOLD)]:
                m = pr_at_threshold(yte, scores, thr)
                au, prauc = auc_safe(yte, scores)
                m.update({"fold": f["id"], "model": name,
                          "auc": round(au, 4) if au is not None else "N/A-single-class-test",
                          "pr_auc": round(prauc, 4) if prauc is not None else "N/A-single-class-test",
                          "brier": round(brier(yte, scores), 4)})
                metric_rows.append(m)
            for r, p in zip(te, pte):
                pred_rows.append({"fold": f["id"], "model": "logistic", "clip": r["clip"],
                                  "second": r["second"], "label": r["label"], "risk": r["risk"],
                                  "p_hat": round(float(p), 4), "pred": int(p >= best_thr)})
            for r in te:
                pred_rows.append({"fold": f["id"], "model": "baseline", "clip": r["clip"],
                                  "second": r["second"], "label": r["label"], "risk": r["risk"],
                                  "p_hat": "", "pred": int(r["risk"] >= BASELINE_THRESHOLD)})
        entry["seconds_evaluated"] = f["id"]
        fold_table.append({
            "fold": entry["fold"], "train_clips": entry["train_clips"],
            "test_clips": entry["test_clips"], "n_train": entry["n_train"],
            "train_pos": entry["train_pos"], "train_neg": entry["train_neg"],
            "n_test": entry["n_test"], "test_pos": entry["test_pos"],
            "test_neg": entry["test_neg"], "status": entry["status"],
            "a": entry.get("a", ""), "b": entry.get("b", ""),
            "threshold": entry.get("threshold", ""), "note": entry["note"]})

    # Calibration table + plots on FULL descriptive fit only
    full_rows = [r for r in rows]
    yf = [r["label"] for r in full_rows]
    # refit full for diagnostics (same as FULL fold)
    a_all, b_all, _ = fit_logistic_1d([r["risk"] for r in full_rows], yf)
    pf = sigmoid(a_all + b_all * np.array([r["risk"] for r in full_rows]))
    cal_table = calibration_table(yf, pf)
    with open(out / "calibration_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bin", "n", "mean_pred", "observed_rate"])
        w.writeheader(); w.writerows(cal_table)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # ROC + PR (FULL descriptive only, labeled as apparent)
        from sklearn.metrics import roc_curve, precision_recall_curve
        fpr, tpr, _ = roc_curve(yf, pf)
        prec, rec, _ = precision_recall_curve(yf, pf)
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(fpr, tpr); ax[0].plot([0, 1], [0, 1], "--")
        ax[0].set_title("ROC (FULL descriptive/apparent only)")
        ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
        ax[1].plot(rec, prec)
        ax[1].set_title("PR (FULL descriptive/apparent only)")
        ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
        fig.tight_layout(); fig.savefig(out / "roc_pr_full_apparent.png"); plt.close(fig)
        # reliability
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot([r["mean_pred"] for r in cal_table], [r["observed_rate"] for r in cal_table], "o-")
        ax.plot([0, 1], [0, 1], "--")
        ax.set_title("Reliability (FULL descriptive, 5 bins, n=64)")
        ax.set_xlabel("mean predicted"); ax.set_ylabel("observed rate")
        fig.tight_layout(); fig.savefig(out / "reliability_full.png"); plt.close(fig)
        plots = ["roc_pr_full_apparent.png", "reliability_full.png"]
    except Exception as e:
        plots = [f"plot-failed: {e}"]

    def write_csv(path, rows, fields):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fields})

    write_csv(out / "predictions.csv", pred_rows,
              ["fold", "model", "clip", "second", "label", "risk", "p_hat", "pred"])
    write_csv(out / "coefficients.csv", [c for c in coef_rows if "a_intercept" in c],
              ["fold", "a_intercept", "b_risk", "n_train", "train_pos", "solver"])
    write_csv(out / "calibration_metrics.csv", metric_rows,
              ["fold", "model", "auc", "pr_auc", "precision", "recall", "specificity",
               "f1", "tp", "fp", "fn", "tn", "brier"])
    write_csv(out / "threshold_grid.csv", grid_rows,
              ["fold", "threshold", "train_f1", "train_precision", "train_recall"])

    results = {
        "phase": "phase2_calibration", "timestamp_utc": utcnow(), "command": " ".join(sys.argv),
        "git_commit": git_hash(),
        "inputs": {"labels": {c: f"evaluation/labels/{c}.csv" for c in LABEL_FILES},
                   "label_counts": {"n_seconds": 64, "positives": 17, "negatives": 47,
                                    "note": "all positives from day_person; groups must not be randomly split"},
                   "videos": {c: str(PROJECT_DIR / rel) for c, (rel, _) in LABEL_FILES.items()}},
        "model": {"form": "P(y=1)=sigmoid(a+b*risk)", "predictor": "frozen per-second mean risk only",
                  "preprocessing": "risk clipped to [0,1] by risk_score; no scaling; deterministic lbfgs"},
        "folds": fold_table,
        "counts": {"inferences": stats["inferences"], "skipped_frames": stats["skipped_frames"],
                   "failed_frames": stats["failed_frames"]},
        "runtime_s": round(time.perf_counter() - t0, 1),
        "plots": plots,
        "limitations": [
            "n=64 seconds, 17 positives from a single video: independent generalization cannot be established.",
            "F1/F2 test folds are single-class: AUC/ROC undefined by construction; only specificity/FPR reported.",
            "F3 train is single-class: no fit possible; reported degenerate.",
            "FULL metrics are apparent (in-sample), not generalization evidence.",
            "Person-presence calibration is not anomaly-detection validation.",
        ],
    }
    with open(out / "calibration_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(out / "SUMMARY.md", "w") as f:
        f.write(f"# Phase-2 calibration\n\nCommand: `{' '.join(sys.argv)}`\n\n")
        f.write(f"Inferences: {stats['inferences']}, skipped: {stats['skipped_frames']}, "
                f"failed: {stats['failed_frames']}, runtime: {results['runtime_s']}s\n\n")
        for m in metric_rows:
            f.write(f"- {m['fold']} {m['model']}: P={m['precision']:.3f} R={m['recall']:.3f} "
                    f"F1={m['f1']:.3f} AUC={m['auc']} Brier={m['brier']}\n")
    print(f"[phase2] done in {results['runtime_s']}s → {out}")
    for m in metric_rows:
        print(f"[phase2] {m['fold']} {m['model']}: P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} AUC={m['auc']} Brier={m['brier']}")


if __name__ == "__main__":
    main()
