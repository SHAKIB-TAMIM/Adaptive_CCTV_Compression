#!/usr/bin/env python3
"""
Risk-model calibration (tasks 3.5 / 5.6): CRITICAL = anomalous incident.

Inputs are the per-frame caches written by risk_features.py:
  UCF-Crime test videos  positives = annotated incident windows, negatives =
                         normal test videos; used for fitting (CAL half) and
                         a held-out TEST half
  MEVA G423 / G299       routine school footage (annotations: doors, phones,
                         entering/leaving); never used for fitting, reported
                         as out-of-domain CRITICAL rate and storage estimate

Protocol (fixed before any result was seen):
  1. Equivalence. Replaying the cached ROIs / scene change through the live
     risk_score + RiskStateMachine must reproduce the cached live state on
     every frame (a few rounding flips are reported, more is an error).
  2. Static-camera streams only. UCF videos are split at hard cuts
     (histogram correlation < CUT_HCORR between consecutive analysed
     frames); a shot is kept if it lasts >= MIN_SHOT_S and passes
     scene_adaptivity's static test on its own phase-correlation shifts
     (median < 0.75 px, p90 < 2.0 px). Each kept shot is an independent
     stream (state machine reset). An incident is evaluated if >= 50 % of
     its window lies in kept shots.
  3. Split. Anomaly videos stratified by category, and normal videos,
     50/50 with seed 0 -> CAL / TEST. MEVA is TEST-only.
  4. Models. All share one state machine: ALERT = original risk >= 0.30
     (activity present; original 8-frame hysteresis after CRITICAL);
     CRITICAL entered when the model score >= tau for `debounce` frames,
     held `hold` s after the score was last >= tau.
       original  the shipped model and RiskStateMachine, unchanged
       orig-tau  the original risk score, tau / hold / debounce tuned
       learned   L2 logistic regression on causal 2 s window features
                 (object counts, ROI area, scene change, moving pixels,
                 optical flow, motion inside person boxes, person speed
                 and proximity, brightness change)
  5. Operating point, chosen on CAL only: maximise incident recall at
     CRITICAL subject to CRITICAL occupancy <= OCC_BUDGET on CAL normal
     videos (ties: lower occupancy).
  6. Reported on TEST and MEVA: recall at CRITICAL, full-rate coverage
     (CRITICAL episodes plus the 15 s pre / 10 s post event archives),
     >= ALERT coverage, false CRITICAL occupancy and onsets per hour, and
     for MEVA a storage-cut estimate from the per-state rates measured in
     the MEVA long run (an estimate: re-encoding is the confirmation).

Implementation (2026-12-07, before any calibration result): window features,
the learned score and all three state machines are the live node's code
(edge-node/risk_model.py), so each stream is processed exactly as the node
would process it from a cold start: feature history and state machine both
start empty at the stream's first frame. The chosen orig-tau and learned
settings are written as risk_model_<name>[_interim].json, which the node
and w3_meva_longrun.py load with --risk-model.

Usage:
  python3 evaluation/risk_calibration.py --ucf experiments/risk_calibration_20261206/features \
      --meva experiments/risk_calibration_20261206/features_meva \
      --out experiments/risk_calibration_20261206
"""

import argparse
import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(BASE))

from risk_model import (FEATURES, WIN_S, FeatureState, Logistic,  # noqa: E402
                        make_settings, replay, replay_original as replay_risk)
from scene_adaptivity import STATIC_MEDIAN_PX, STATIC_P90_PX  # noqa: E402
from temporal_policy import RISK_NORMAL_THRESHOLD, RiskStateMachine  # noqa: E402

PRE_S, POST_S = 15.0, 10.0          # live PRE/POST_EVENT_SECONDS
CUT_HCORR = 0.5
MIN_SHOT_S = 15.0
GUARD_S = 3.0                       # training negatives skip +-3 s around incidents
OCC_BUDGET = 0.05
SEED = 0
N, A, C = 0, 1, 2
PRIO = {2: "high", 1: "medium", 0: "low"}
STATE = {"normal": N, "alert": A, "critical": C}
MEVA_SUMMARY = ROOT / "experiments/phase2_meva_longrun_20261117/summary.json"


# ── loading ──────────────────────────────────────────────────────────────
def load(path):
    o = json.load(gzip.open(path, "rt"))
    df = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in o["cols"].items()})
    df["state"] = df["state"].astype(int)
    return o["meta"], df, o["rois"], o["shifts"]


def equivalence(meta, df, rois, risk_score):
    """Live risk + state machine replayed from the cache: count mismatches."""
    sm, bad, area, scene, st = RiskStateMachine(), 0, df.area.values, df.scene.values, df.state.values
    for j, rr in enumerate(rois):
        r = risk_score([{"bbox": b[:4], "priority": PRIO[b[4]]} for b in rr],
                       area[j], meta["hour_ref"], scene[j])
        s, _ = sm.step(r)
        bad += STATE[s] != st[j]
    return bad


# ── shots ────────────────────────────────────────────────────────────────
def shots(meta, df, shifts, split_cuts=True):
    n = len(df)
    fps = meta["src_fps"] / meta["step"]
    cuts = [j for j in np.where(df.hcorr.values < CUT_HCORR)[0] if j > 0] if split_cuts else []
    bounds = [0] + cuts + [n]
    sh = np.asarray(shifts, dtype=float).reshape(-1, 2)
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 2:
            continue
        t0, t1 = df.t.values[a], df.t.values[b - 1]
        s = sh[(sh[:, 0] > t0 + 0.5) & (sh[:, 0] <= t1), 1]
        static = bool(len(s) >= 5 and np.median(s) < STATIC_MEDIAN_PX
                      and np.percentile(s, 90) < STATIC_P90_PX)
        dur = t1 - t0 + 1.0 / fps
        out.append({"a": int(a), "b": int(b), "t0": float(t0), "t1": float(t1) + 1.0 / fps,
                    "dur": float(dur), "static": static,
                    "keep": static and dur >= MIN_SHOT_S})
    return out


# ── features ─────────────────────────────────────────────────────────────
MOTION_COLS = ("bright", "mot", "fmean", "fp95", "fcoh", "fper", "fper_rel", "mper")


def stream_features(df, rois, fps, a, b):
    """Window features of frames a..b-1 as one camera stream, computed by the
    live node's own code (risk_model.FeatureState, history empty at a)."""
    fs = FeatureState(fps)
    area, scene = df.area.values, df.scene.values
    mc = {k: df[k].values for k in MOTION_COLS}
    X = np.empty((b - a, len(FEATURES)))
    for j in range(a, b):
        X[j - a] = fs.update(rois[j], area[j], scene[j], {k: v[j] for k, v in mc.items()})
    return X


# ── streams ──────────────────────────────────────────────────────────────
class Stream:
    """One kept shot (UCF) or one clip (MEVA): an independent camera stream."""

    def __init__(self, vid, meta, df, rois, a, b):
        self.vid, self.meta = vid, meta
        self.fps = meta["src_fps"] / meta["step"]
        self.t = df.t.values[a:b]
        self.risk = df.risk.values[a:b]
        self.live_state = df.state.values[a:b]
        self.alert = self.risk >= RISK_NORMAL_THRESHOLD
        self.X = stream_features(df, rois, self.fps, a, b)
        self.score = None


def build_ucf(paths, risk_score, split_cuts=True):
    vids, streams, report = {}, [], []
    for p in paths:
        meta, df, rois, shifts = load(p)
        bad = equivalence(meta, df, rois, risk_score)
        sh = shots(meta, df, shifts, split_cuts)
        kept = [s for s in sh if s["keep"]]
        name = meta["name"]
        wins = [[a / meta["src_fps"], b / meta["src_fps"]] for a, b in meta.get("windows_frames", [])]
        vids[name] = {"category": meta["category"], "windows": wins,
                      "kept_s": sum(s["dur"] for s in kept), "dur": meta["duration_s"],
                      "n_shots": len(sh), "n_kept": len(kept), "mismatch": int(bad),
                      "frames": len(df)}
        for s in kept:
            st = Stream(name, meta, df, rois, s["a"], s["b"])
            st.t0, st.t1 = s["t0"], s["t1"]
            streams.append(st)
        report.append(vids[name])
    return vids, streams


def build_meva(paths, risk_score):
    streams, mism = [], 0
    for p in sorted(paths):
        meta, df, rois, shifts = load(p)
        mism += equivalence(meta, df, rois, risk_score)
        st = Stream(meta["key"], meta, df, rois, 0, len(df))
        st.camera = meta["camera"]
        streams.append(st)
    return streams, mism


def split(vids, seed=SEED):
    rng = random.Random(seed)
    cal, test = set(), set()
    by = {}
    for v, d in sorted(vids.items()):
        by.setdefault(d["category"], []).append(v)
    for cat, vs in sorted(by.items()):
        rng.shuffle(vs)
        h = (len(vs) + rng.randint(0, 1)) // 2       # odd sizes: random extra side
        cal.update(vs[:h])
        test.update(vs[h:])
    return cal, test


# ── state machines ───────────────────────────────────────────────────────
# replay (calibrated machine) and replay_risk (shipped RiskStateMachine) come
# from risk_model, the code the live node runs. Every stream starts in NORMAL.
def replay_original(st):
    return replay_risk(st.risk)


# ── metrics ──────────────────────────────────────────────────────────────
def episodes(t, states, fps):
    eps, start = [], None
    for k in range(len(states)):
        if states[k] == C and start is None:
            start = t[k]
        elif states[k] != C and start is not None:
            eps.append((start, t[k]))
            start = None
    if start is not None:
        eps.append((start, t[-1] + 1.0 / fps))
    return eps


def _overlap(iv, s, e):
    """Length of [s, e] covered by the union of intervals iv."""
    pts = sorted((max(a, s), min(b, e)) for a, b in iv if b > s and a < e)
    tot, cur_a, cur_b = 0.0, None, None
    for a, b in pts:
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                tot += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        tot += cur_b - cur_a
    return tot


def evaluate(streams, states, vids, video_set):
    """Incident recall/coverage on anomaly videos, false CRITICAL on normals."""
    inc = {}                     # (video, k) -> accumulators
    neg_frames = neg_c = neg_onsets = 0
    neg_s = 0.0
    for st, s in zip(streams, states):
        if st.vid not in video_set:
            continue
        d = vids[st.vid]
        eps = episodes(st.t, s, st.fps)
        if d["category"] == "Normal":
            neg_frames += len(s)
            neg_c += int((s == C).sum())
            neg_onsets += len(eps)
            neg_s += len(s) / st.fps
            continue
        full = [(a - PRE_S, max(b, a + POST_S)) for a, b in eps] + eps
        for k, (ws, we) in enumerate(d["windows"]):
            lo, hi = max(ws, st.t0), min(we, st.t1)
            if hi <= lo:
                continue
            m = (st.t >= lo) & (st.t < hi)
            acc = inc.setdefault((st.vid, k), {"len": we - ws, "in": 0.0, "c": False,
                                                "full": 0.0, "alert": 0.0})
            acc["in"] += hi - lo
            acc["c"] |= bool((s[m] == C).any())
            acc["full"] += _overlap(full, lo, hi)
            fr = 1.0 / st.fps
            alert_iv = [(st.t[q], st.t[q] + fr) for q in np.where(m & (s >= A))[0]]
            acc["alert"] += _overlap(alert_iv + full, lo, hi)
    ev = [a for a in inc.values() if a["in"] >= 0.5 * a["len"]]
    res = {"incidents": len(ev),
           "recall_c": float(np.mean([a["c"] for a in ev])) if ev else float("nan"),
           "full_cov": float(np.mean([a["full"] / a["in"] for a in ev])) if ev else float("nan"),
           "alert_cov": float(np.mean([a["alert"] / a["in"] for a in ev])) if ev else float("nan"),
           "neg_hours": neg_s / 3600,
           "neg_occ_c": neg_c / neg_frames if neg_frames else float("nan"),
           "neg_onsets_h": neg_onsets / (neg_s / 3600) if neg_s else float("nan")}
    return res


def by_category(streams, states, vids, video_set):
    cats = sorted({vids[v]["category"] for v in video_set} - {"Normal"})
    out = {}
    for c in cats:
        vs = {v for v in video_set if vids[v]["category"] == c}
        r = evaluate(streams, states, vids, vs)
        out[c] = {"incidents": r["incidents"], "recall_c": r["recall_c"], "alert_cov": r["alert_cov"]}
    return out


# ── learned model ────────────────────────────────────────────────────────
def training_rows(streams, vids, video_set, every=3):
    X, y, g = [], [], []
    for st in streams:
        if st.vid not in video_set:
            continue
        d = vids[st.vid]
        lab = np.zeros(len(st.t), int)
        use = np.ones(len(st.t), bool)
        for ws, we in d["windows"]:
            lab[(st.t >= ws) & (st.t < we)] = 1
            guard = ((st.t >= ws - GUARD_S) & (st.t < ws)) | ((st.t >= we) & (st.t < we + GUARD_S))
            use &= ~guard
        idx = np.where(use)[0][::every]
        X.append(st.X[idx])
        y.append(lab[idx])
        g += [st.vid] * len(idx)
    return np.vstack(X), np.concatenate(y), np.asarray(g)


def fit_learned(streams, vids, cal):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y, g = training_rows(streams, vids, cal)
    cv = {}
    k = min(5, len(set(g)))
    for Cr in (0.01, 0.1, 1.0):
        aucs = []
        for tr, te in GroupKFold(n_splits=k).split(X, y, g):
            if y[te].min() == y[te].max() or y[tr].min() == y[tr].max():
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(
                C=Cr, class_weight="balanced", max_iter=3000))
            m.fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        cv[Cr] = float(np.mean(aucs)) if aucs else float("nan")
    valid = {c: v for c, v in cv.items() if v == v}
    best = max(valid, key=valid.get) if valid else 0.1     # tiny sets: no valid fold
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=best, class_weight="balanced", max_iter=3000)).fit(X, y)
    return model, {"cv_auc_by_C": cv, "C": best, "rows": int(len(y)), "pos": int(y.sum())}


def logistic_params(model):
    """Export the fitted scaler + logistic regression for risk_model.Logistic."""
    sc, lr = model[0], model[-1]
    return {"features": list(FEATURES), "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


# ── sweep ────────────────────────────────────────────────────────────────
def sweep(streams, vids, cal, score_attr, taus):
    rows = []
    for tau in taus:
        for hold in (2.0, 5.0, 10.0):
            for deb in (1, 8, 15):
                states = [replay(getattr(st, score_attr), st.alert, st.fps, tau, hold, deb)
                          for st in streams]
                r = evaluate(streams, states, vids, cal)
                rows.append({"tau": float(tau), "hold_s": hold, "debounce": deb, **r})
    return rows


def pick(rows, budget):
    """Max recall within the occupancy budget. If no setting meets the
    budget (e.g. a score that saturates in busy scenes), return the lowest-
    occupancy setting, flagged, so the model still has a reported point."""
    ok = [r for r in rows if r["neg_occ_c"] <= budget]
    if not ok:
        best = dict(min(rows, key=lambda r: (r["neg_occ_c"], -r["recall_c"])))
        best["budget_unmet"] = True
        return best
    return dict(max(ok, key=lambda r: (r["recall_c"], -r["neg_occ_c"])))


# ── MEVA ─────────────────────────────────────────────────────────────────
def meva_report(streams, cfgs, arm_rates):
    out = {}
    for cam in sorted({st.camera for st in streams}):
        ss = [st for st in streams if st.camera == cam]
        hours = sum(len(st.t) / st.fps for st in ss) / 3600
        out[cam] = {"clips": len(ss), "hours": round(hours, 3)}
        for name, cfg in cfgs.items():
            if cfg is None:
                continue
            occ, ons = np.zeros(3), 0
            for st in ss:
                s = (replay_original(st) if name == "original" else
                     replay(getattr(st, cfg["score"]), st.alert, st.fps,
                            cfg["tau"], cfg["hold_s"], cfg["debounce"]))
                occ += np.bincount(s, minlength=3) / st.fps
                ons += len(episodes(st.t, s, st.fps))
            occ = occ / occ.sum()
            est = {}
            for arm, rates in arm_rates.get(cam, {}).items():
                if all(rates.get(k) is not None for k in ("normal", "alert", "critical")):
                    cost = occ[N] * rates["normal"] + occ[A] * rates["alert"] + occ[C] * rates["critical"]
                    est[arm] = round(100 * (1 - cost), 1)
            out[cam][name] = {"occupancy_pct": [round(100 * float(x), 2) for x in occ],
                              "critical_onsets_per_hour": round(ons / hours, 1) if hours else None,
                              "storage_cut_est_pct_excl_archives": est}
    return out


def meva_rates():
    if not MEVA_SUMMARY.exists():
        return {}
    s = json.loads(MEVA_SUMMARY.read_text())
    rates = {}
    for cam, d in s.items():
        rates[cam] = {arm: v["rate_vs_uniform_by_state"] for arm, v in d.get("arms", {}).items()}
    # G299 had no measured ALERT time: borrow G423's ALERT rate (flagged)
    for cam in rates:
        for arm, r in rates[cam].items():
            if r.get("alert") is None:
                for other in rates:
                    if other != cam and rates[other].get(arm, {}).get("alert") is not None:
                        r["alert"] = rates[other][arm]["alert"]
                        r["alert_borrowed_from"] = other
    return rates


# ── main ─────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ucf", required=True)
    p.add_argument("--meva", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--budget", type=float, default=OCC_BUDGET)
    p.add_argument("--no-cut-split", action="store_true",
                   help="sensitivity: treat each video as one shot (no cut split)")
    p.add_argument("--final", action="store_true",
                   help="also evaluate TEST and MEVA. Without it only CAL is touched, "
                        "so interim runs on partial data cannot steer choices")
    a = p.parse_args()

    import w3_event_recall as rec
    _, risk_score = rec._live_fns()

    paths = sorted(Path(a.ucf).glob("*.json.gz"))
    vids, streams = build_ucf(paths, risk_score, split_cuts=not a.no_cut_split)
    mism = sum(v["mismatch"] for v in vids.values())
    frames = sum(v["frames"] for v in vids.values())
    print(f"[cal] UCF videos {len(vids)} ({sum(v['category'] != 'Normal' for v in vids.values())} "
          f"anomaly), frames {frames}, equivalence mismatches {mism}")
    if mism > 1e-4 * frames:
        sys.exit("[cal] replay does not reproduce the live state machine: stop")
    cal, test = split(vids)
    kept = {k: round(sum(v["kept_s"] for v in vids.values() if v["category"] == k) / 60, 1)
            for k in sorted({v["category"] for v in vids.values()})}
    print(f"[cal] kept static minutes by category: {kept}")

    model, fit = fit_learned(streams, vids, cal)
    lparams = logistic_params(model)
    lr = Logistic(lparams)                 # the scorer the live node runs
    for st in streams:
        st.score = np.array([lr(x) for x in st.X])
    print(f"[cal] learned: {fit}")
    cal_norm = np.concatenate([st.score for st in streams
                               if st.vid in cal and vids[st.vid]["category"] == "Normal"])
    taus_l = sorted(set(float(np.quantile(cal_norm, q)) for q in
                        (0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999)))
    rows_l = sweep(streams, vids, cal, "score", taus_l)
    rows_o = sweep(streams, vids, cal, "risk", [0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0])
    cfgs = {"original": {"score": "risk"},
            "orig-tau": pick(rows_o, a.budget),
            "learned": pick(rows_l, a.budget)}
    if cfgs["orig-tau"]:
        cfgs["orig-tau"]["score"] = "risk"
    if cfgs["learned"]:
        cfgs["learned"]["score"] = "score"

    res = {"protocol": {"cut_hcorr": CUT_HCORR, "min_shot_s": MIN_SHOT_S, "win_s": WIN_S,
                        "guard_s": GUARD_S, "budget": a.budget, "seed": SEED,
                        "split_cuts": not a.no_cut_split},
           "videos": {"cal": len(cal), "test": len(test)}, "kept_minutes": kept,
           "equivalence_mismatches": mism, "learned_fit": fit, "configs": {}, "results": {}}
    for name, cfg in cfgs.items():
        if cfg is None:
            res["configs"][name] = None
            continue
        res["configs"][name] = {k: cfg.get(k) for k in ("tau", "hold_s", "debounce", "score",
                                                        "budget_unmet")}
        for part, vs in (("cal", cal), ("test", test)) if a.final else (("cal", cal),):
            states = [replay_original(st) if name == "original" else
                      replay(getattr(st, cfg["score"]), st.alert, st.fps,
                             cfg["tau"], cfg["hold_s"], cfg["debounce"]) for st in streams]
            r = evaluate(streams, states, vids, vs)
            r["by_category"] = by_category(streams, states, vids, vs)
            res["results"].setdefault(name, {})[part] = r
    res["learned_top_coefs"] = sorted(((n, round(float(c), 3)) for n, c in
                                       zip(FEATURES, lparams["coef"])),
                                      key=lambda x: -abs(x[1]))[:12]
    res["learned_model"] = lparams
    res["sweeps"] = {"learned": rows_l, "orig-tau": rows_o}

    if a.final and a.meva and list(Path(a.meva).glob("*.json.gz")):
        ms, mm = build_meva(list(Path(a.meva).glob("*.json.gz")), risk_score)
        for st in ms:
            st.score = np.array([lr(x) for x in st.X])
        res["meva"] = meva_report(ms, cfgs, meva_rates())
        res["meva_equivalence_mismatches"] = mm

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = ("_nocut" if a.no_cut_split else "") + ("" if a.final else "_interim")
    (out / f"calibration{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    # deployable settings (capture_stream.py / w3_meva_longrun.py --risk-model)
    cal_fps = float(np.median([st.fps for st in streams if st.vid in cal]))
    for name in ("orig-tau", "learned"):
        cfg = cfgs[name]
        src = {"calibration": f"calibration{tag}.json", "final": a.final, "budget": a.budget,
               "budget_unmet": bool(cfg.get("budget_unmet", False)),
               "cal_videos": len(cal), "split_cuts": not a.no_cut_split}
        st_ = make_settings(name, cfg["tau"], cfg["hold_s"], cfg["debounce"], cal_fps,
                            logistic=lparams if name == "learned" else None, source=src)
        (out / f"risk_model_{name}{tag}.json").write_text(json.dumps(st_, indent=1))
    for name in ("original", "orig-tau", "learned"):
        cfg = res["configs"].get(name)
        print(f"[cal] {name:9s} cfg={cfg}")
        for part in ("cal", "test"):
            r = res["results"].get(name, {}).get(part)
            if r:
                print(f"         {part:4s} incidents {r['incidents']:3d} recall@C {r['recall_c']:.2f} "
                      f"full-cov {r['full_cov']:.2f} >=A-cov {r['alert_cov']:.2f} | normals "
                      f"{r['neg_hours']:.2f} h: C-occ {100 * r['neg_occ_c']:.1f}% "
                      f"onsets/h {r['neg_onsets_h']:.1f}")
    if "meva" in res:
        print("[cal] MEVA:", json.dumps(res["meva"], indent=1))


if __name__ == "__main__":
    main()
