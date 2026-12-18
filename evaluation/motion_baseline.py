#!/usr/bin/env python3
"""
Motion-triggered recording baseline (weakness review, 2026-12-07).

The classic recorder stores video only while its motion detector fires,
plus a pre- and post-record buffer. We simulate it from the per-frame
motion the analysis already measures and compare it with the state-driven
recorder's stored stream. Protocol, fixed before any result was seen:

Motion recorder (MTR). Motion m = moving-pixel fraction between
consecutive analysed frames at the 15 fps loop rate (|luma difference| >
25 on the 320-px luma, risk_model.MotionFeatures: the node's own measure;
the classic frame-difference detector). A frame with m >= theta triggers
recording of [t - pre, t + post] at full rate and full resolution, at the
uniform stream's settings; nothing is stored otherwise. theta: 25 values
log-spaced over 0.05 %..20 % of the pixels, all reported. Buffers: 5 s / 5 s
(primary) and our archive's 15 s / 10 s (secondary).

State-driven recorder (ours). The shipped (original) risk model replayed
from the cached live risk (risk_model.replay_original); its stored stream
costs the per-state rates measured on the MEVA corridor (W3-tuned arm,
fraction of uniform: risk_calibration.meva_rates()) times the state
occupancy, an estimate as in risk_calibration. Full rate and full
resolution = CRITICAL; full rate = ALERT or CRITICAL; NORMAL keeps a
continuous low-rate stream, so no incident is ever without footage. The
event archives (evidence-grade, CRF 18) are a separate layer that a motion
recorder could add the same way; they are left out of both ("ours-stream").
Added after the first run, because that run credited the motion recorder
with its pre/post buffers but not ours: "ours" also keeps the archive
windows (15 s before, 10 s after each CRITICAL episode) at full rate and
resolution and at the stream's quality, charged at the CRITICAL rate
(the motion recorder's recordings are charged at that rate too). Both
variants are reported. Calibrated risk models with --settings (interim
settings only with --videos cal, the split they were fitted on).

Data (cached by risk_features.py, no video decoded except for E):
  U  UCF-Crime test videos: static shots as in risk_calibration (cut split,
     static test); annotated incidents evaluated if >= 50 % of the window
     lies in kept shots. Per incident: share of its time stored at full
     rate (and full resolution), any such footage, no footage at all.
     Storage on the normal videos (estimated fraction of uniform) and
     recording segments per hour.
  M  MEVA long-run clips (routine footage): storage only.
  E  the event-recall clips (w3_event_recall.CLIPS, day and night, cached
     detections): the reference CRITICAL episodes of the native-rate replay
     at 14 h and 23 h (65 events); the share of each stored by MTR, and
     MTR storage per clip (night clips separately). Ours keeps all 65 by
     construction (C-rows of the W3 event recall).

Comparisons (U, then E at the same theta):
  matched storage   theta_s = the most sensitive theta whose storage on the
                    normal videos is <= ours; incident coverage, MTR minus
                    ours, with a 95 % video-level bootstrap CI (2000
                    resamples, seed 0), for full rate + full resolution
                    (vs CRITICAL) and full rate (vs ALERT or CRITICAL)
  matched coverage  theta_c = the least sensitive theta whose full-rate,
                    full-resolution incident coverage is >= ours; its
                    storage on the normal videos and on MEVA vs ours
The selections use only one side (normal videos for theta_s, incidents for
theta_c); the compared quantity is measured on the other.

Usage:
  python3 evaluation/motion_baseline.py --ucf experiments/risk_calibration_20261206/features \\
      --meva experiments/risk_calibration_20261206/features_meva \\
      --det-dir experiments/phase2_w2w3_20261116/event_recall --out experiments/motion_baseline_20261207
With --meva alone (no --ucf) there are no incidents: only the storage on the
MEVA clips (and the motion segments per hour) is reported, with no coverage
and no theta selection. Per-state rates differ between cameras (a stored
ALERT second costs 0.21 of uniform on the corridor, 0.34 in the gym), so
--rates <summary.json>:<camera> takes them from a camera's own long run; the
default stays the corridor's, as the protocol fixed them.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(BASE))

import risk_calibration as rc  # noqa: E402
from risk_model import small_size  # noqa: E402

THETAS = [round(float(x), 6) for x in np.geomspace(0.0005, 0.2, 25)]
BUFFERS = {"5/5": (5.0, 5.0), "15/10": (15.0, 10.0)}
MOVE_THR = 25
LOOP_FPS = 15.0
RATE_CAM, RATE_ARM = "G423", "W3-tuned"
N, A, C = rc.N, rc.A, rc.C
NIGHT = {"cdnet_streetCornerAtNight", "night"}


# ── intervals ────────────────────────────────────────────────────────────
def merge(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def length(iv):
    return sum(b - a for a, b in iv)


def mtr_iv(t, mot, theta, pre, post, t0, t1):
    """Recording intervals of the motion recorder (merged, clipped)."""
    out = []
    for x in t[mot >= theta]:
        a, b = max(x - pre, t0), min(x + post, t1)
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        elif b > a:
            out.append([a, b])
    return out


def state_iv(t, states, fps, which):
    """Intervals of the analysed frames whose state is in `which`."""
    out, fr = [], 1.0 / fps
    for q in np.where(np.isin(states, list(which)))[0]:
        a, b = t[q], t[q] + fr
        if out and a <= out[-1][1] + 1e-9:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def ours_cost(states, rates):
    occ = np.bincount(states, minlength=3) / max(len(states), 1)
    return float(occ[N] * rates["normal"] + occ[A] * rates["alert"] + occ[C] * rates["critical"])


def buffered_cost(full, rate_iv, dur, rates):
    """Full rate + resolution time at the CRITICAL rate, other ALERT time at
    the ALERT rate, the rest at the NORMAL rate."""
    lf, lr = length(full), length(rate_iv)
    return (lf * rates["critical"] + (lr - lf) * rates["alert"]
            + (dur - lr) * rates["normal"]) / dur


# ── U / M: cached features ───────────────────────────────────────────────
def load_streams(ucf_dir, meva_dir, models):
    sts, vids = [], {}
    need_x = any(m and m.get("logistic") for m in models.values())
    for p in sorted(Path(ucf_dir).glob("*.json.gz")) if ucf_dir else []:
        meta, df, rois, shifts = rc.load(p)
        wins = [[a / meta["src_fps"], b / meta["src_fps"]] for a, b in meta.get("windows_frames", [])]
        vids[meta["name"]] = {"category": meta["category"], "windows": wins}
        for s in rc.shots(meta, df, shifts, True):
            if s["keep"]:
                sts.append(_stream("ucf", meta["name"], meta, df, rois, s["a"], s["b"], s["t0"],
                                   s["t1"], models, need_x))
    for p in sorted(Path(meva_dir).glob("*.json.gz")) if meva_dir else []:
        meta, df, rois, _ = rc.load(p)
        fps = meta["src_fps"] / meta["step"]
        sts.append(_stream("meva", meta["key"], meta, df, rois, 0, len(df), float(df.t.values[0]),
                           float(df.t.values[-1]) + 1.0 / fps, models, need_x))
    return sts, vids


def _stream(kind, vid, meta, df, rois, a, b, t0, t1, models, need_x):
    from risk_model import Logistic, replay
    fps = meta["src_fps"] / meta["step"]
    risk = df.risk.values[a:b]
    alert = risk >= rc.RISK_NORMAL_THRESHOLD
    X = rc.stream_features(df, rois, fps, a, b) if need_x else None
    states = {}
    for name, m in models.items():
        if m is None:
            states[name] = np.asarray(rc.replay_risk(risk), int)
            continue
        score = np.array([Logistic(m["logistic"])(x) for x in X]) if m.get("logistic") else risk
        states[name] = np.asarray(replay(score, alert, fps, m["tau"], m["hold_s"], m["debounce"]), int)
    return {"kind": kind, "vid": vid, "t": df.t.values[a:b], "mot": df.mot.values[a:b],
            "fps": fps, "t0": t0, "t1": t1, "states": states}


def recorders(st, rates):
    """name -> (full-rate full-res intervals, full-rate intervals, storage fraction)."""
    t, fps, t0, t1 = st["t"], st["fps"], st["t0"], st["t1"]
    dur, out = t1 - t0, {}
    for name, s in st["states"].items():
        crit, rate_iv = state_iv(t, s, fps, {C}), state_iv(t, s, fps, {A, C})
        out[f"ours-stream {name}"] = (crit, rate_iv, ours_cost(s, rates))
        wins = [[max(a - rc.PRE_S, t0), min(max(b, a + rc.POST_S), t1)]
                for a, b in rc.episodes(t, s, fps)]
        full = merge(crit + wins)
        rate_all = merge(rate_iv + full)
        out[f"ours {name}"] = (full, rate_all, buffered_cost(full, rate_all, dur, rates))
    for b, (pre, post) in BUFFERS.items():
        for th in THETAS:
            iv = mtr_iv(t, st["mot"], th, pre, post, t0, t1)
            out[f"mtr {b} {th}"] = (iv, iv, length(iv) * rates["critical"] / dur)
    return out


def evaluate_u(sts, vids, rates):
    inc, neg, meva = {}, {}, {}
    for st in sts:
        recs = recorders(st, rates)
        dur = st["t1"] - st["t0"]
        if st["kind"] == "meva":
            for name, (_, iv, cost) in recs.items():
                m = meva.setdefault(name, {"s": 0.0, "cost": 0.0, "seg": 0})
                m["s"] += dur
                m["cost"] += cost * dur
                m["seg"] += len(iv) if name.startswith("mtr") else 0
            continue
        d = vids[st["vid"]]
        if d["category"] == "Normal":
            for name, (_, iv, cost) in recs.items():
                m = neg.setdefault(name, {"s": 0.0, "cost": 0.0, "seg": 0})
                m["s"] += dur
                m["cost"] += cost * dur
                m["seg"] += len(iv) if name.startswith("mtr") else 0
            continue
        for k, (ws, we) in enumerate(d["windows"]):
            lo, hi = max(ws, st["t0"]), min(we, st["t1"])
            if hi <= lo:
                continue
            for name, (ivc, iva, _) in recs.items():
                acc = inc.setdefault((st["vid"], k), {"len": we - ws, "in": 0.0, "r": {}})
                r = acc["r"].setdefault(name, {"c": 0.0, "a": 0.0})
                r["c"] += rc._overlap(ivc, lo, hi)
                r["a"] += rc._overlap(iva, lo, hi)
            inc[(st["vid"], k)]["in"] += hi - lo
    # the per-recorder loop above added `in` once per stream; keep incidents
    # with >= 50 % of their window in kept shots
    ev = {k: v for k, v in inc.items() if v["in"] >= 0.5 * v["len"]}
    names = list(next(iter(ev.values()))["r"]) if ev else list(meva)   # MEVA alone: storage only
    res = {}
    for name in names:
        cov_c = [v["r"][name]["c"] / v["in"] for v in ev.values()]
        cov_a = [v["r"][name]["a"] / v["in"] for v in ev.values()]
        n = neg.get(name, {"s": 0.0, "cost": 0.0, "seg": 0})
        m = meva.get(name)
        res[name] = {"incidents": len(cov_c),
                     "cov_full_res": float(np.mean(cov_c)) if cov_c else None,
                     "cov_full_rate": float(np.mean(cov_a)) if cov_a else None,
                     "any_full_res": float(np.mean([x > 0 for x in cov_c])) if cov_c else None,
                     "any_full_rate": float(np.mean([x > 0 for x in cov_a])) if cov_a else None,
                     "no_footage": (0.0 if name.startswith("ours") else
                                    float(np.mean([x == 0 for x in cov_a]))) if cov_a else None,
                     "normal_hours": n["s"] / 3600,
                     "normal_storage": n["cost"] / n["s"] if n["s"] else None,
                     "normal_segments_per_h": n["seg"] / (n["s"] / 3600)
                     if n["s"] and name.startswith("mtr") else None,
                     "meva_hours": m["s"] / 3600 if m else None,
                     "meva_storage": m["cost"] / m["s"] if m and m["s"] else None,
                     "meva_segments_per_h": m["seg"] / (m["s"] / 3600)
                     if m and m["s"] and name.startswith("mtr") else None}
    per_inc = {k: {name: (v["r"][name]["c"] / v["in"], v["r"][name]["a"] / v["in"]) for name in names}
               for k, v in ev.items()}
    return res, per_inc


def boot_diff(per_inc, a, b, idx, n=2000, seed=0):
    """95 % video-level bootstrap CI of mean coverage a - b (idx 0 full res, 1 full rate)."""
    by = {}
    for (vid, _), r in per_inc.items():
        by.setdefault(vid, []).append(r[a][idx] - r[b][idx])
    v = list(by)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        pick = [x for i in rng.integers(0, len(v), len(v)) for x in by[v[i]]]
        stats.append(np.mean(pick))
    d = float(np.mean([x for xs in by.values() for x in xs]))
    return [round(d, 4), round(float(np.percentile(stats, 2.5)), 4), round(float(np.percentile(stats, 97.5)), 4)]


def compare(res, per_inc):
    return {o: compare_one(res, per_inc, o) for o in res if o.startswith("ours")}


def compare_one(res, per_inc, ours_name):
    ours = res[ours_name]
    out = {}
    for b in BUFFERS:
        names = [f"mtr {b} {th}" for th in THETAS]
        ok_s = [nm for nm in names if res[nm]["normal_storage"] is not None
                and res[nm]["normal_storage"] <= ours["normal_storage"]]
        th_s = ok_s[0] if ok_s else None
        ok_c = [nm for nm in names if res[nm]["cov_full_res"] >= ours["cov_full_res"]]
        th_c = ok_c[-1] if ok_c else None
        o = {"theta_s": float(th_s.split()[-1]) if th_s else None,
             "theta_c": float(th_c.split()[-1]) if th_c else None}
        if th_s:
            o["matched_storage"] = {
                "mtr": {k: res[th_s][k] for k in ("normal_storage", "cov_full_res", "cov_full_rate",
                                                   "any_full_rate", "no_footage", "meva_storage")},
                "mtr_minus_ours_full_res": boot_diff(per_inc, th_s, ours_name, 0),
                "mtr_minus_ours_full_rate": boot_diff(per_inc, th_s, ours_name, 1)}
        if th_c:
            o["matched_coverage"] = {k: res[th_c][k] for k in ("cov_full_res", "normal_storage",
                                                                "meva_storage", "no_footage")}
        out[b] = o
    return out


# ── E: event-recall clips ────────────────────────────────────────────────
def event_clips(det_dir):
    import w3_event_recall as rec
    merge_rois, _ = rec._live_fns()
    out = []
    for path in rec.CLIPS:
        if not path.exists():
            print(f"[mtr] missing {path}", flush=True)
            continue
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps / LOOP_FPS)))
        runners = {h: rec.Runner("REF", h, fps) for h in rec.HOURS}
        dpath = Path(det_dir) / f"det_{path.stem}.json"
        det = {int(k): v for k, v in json.loads(dpath.read_text()).items()}
        mt, mv, prev, idx = [], [], None, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            def get_det(i):
                if i not in det:
                    raise RuntimeError(f"{path.stem}: frame {i} not in the detection cache")
                return [dict(d) for d in det[i]]
            for r in runners.values():
                if r.wants(idx):
                    r.step(idx, frame, gray, get_det, merge_rois)
            if idx % step == 0:
                h, w = gray.shape
                small = cv2.resize(gray, small_size(w, h), interpolation=cv2.INTER_AREA)
                mv.append(float((cv2.absdiff(small, prev) > MOVE_THR).mean()) if prev is not None else 0.0)
                mt.append(idx / fps)
                prev = small
            idx += 1
        cap.release()
        end_t = idx / fps
        for r in runners.values():
            r.finish(end_t)
        out.append({"clip": path.stem, "fps": fps, "end_t": end_t, "t": np.array(mt), "mot": np.array(mv),
                    "eps": {h: rec.episodes(runners[h].timeline, end_t) for h in rec.HOURS}})
        print(f"[mtr] {path.stem}: {idx} frames, events "
              + ", ".join(f"h{h} {len(e)}" for h, e in out[-1]["eps"].items()), flush=True)
    return out


def evaluate_e(clips, thetas):
    res = {}
    for b, (pre, post) in BUFFERS.items():
        for th in thetas:
            evs, cov, store = 0, [], {"day": [0.0, 0.0], "night": [0.0, 0.0]}
            per_clip = {}
            for c in clips:
                iv = mtr_iv(c["t"], c["mot"], th, pre, post, 0.0, c["end_t"])
                share = length(iv) / c["end_t"]
                key = "night" if c["clip"] in NIGHT else "day"
                store[key][0] += length(iv)
                store[key][1] += c["end_t"]
                per_clip[c["clip"]] = round(share, 4)
                for h, eps in c["eps"].items():
                    for a, e in eps:
                        evs += 1
                        cov.append(rc._overlap(iv, a, max(e, a + 1e-6)) / max(e - a, 1e-6))
            res[f"mtr {b} {th}"] = {
                "events": evs, "any": int(sum(x > 0 for x in cov)),
                "full": int(sum(x >= 0.999 for x in cov)),
                "mean_cov": round(float(np.mean(cov)), 4) if cov else None,
                "recorded_share_day": round(store["day"][0] / store["day"][1], 4) if store["day"][1] else None,
                "recorded_share_night": round(store["night"][0] / store["night"][1], 4) if store["night"][1] else None,
                "per_clip_share": per_clip}
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ucf", default="")
    p.add_argument("--meva", default="")
    p.add_argument("--det-dir", default="", help="event-recall detection cache (part E)")
    p.add_argument("--settings", action="append", default=[],
                   help="calibrated risk model settings (risk_model_<name>.json)")
    p.add_argument("--videos", choices=("all", "cal", "test"), default="all",
                   help="UCF videos: all, or one half of risk_calibration's split")
    p.add_argument("--rates", default="", metavar="SUMMARY:CAMERA",
                   help="per-state storage rates from this w3_meva_summary.py file and camera "
                        "(default: the corridor's, as fixed in the protocol)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rate_cam = RATE_CAM
    if a.rates:
        path, rate_cam = a.rates.rsplit(":", 1)
        rates = json.loads(Path(path).read_text())[rate_cam]["arms"][RATE_ARM]["rate_vs_uniform_by_state"]
    else:
        rates = rc.meva_rates()[RATE_CAM][RATE_ARM]
    models = {"original": None}
    for f in a.settings:
        models[Path(f).stem.replace("risk_model_", "")] = json.loads(Path(f).read_text())
    res = {"protocol": {"thetas": THETAS, "buffers": BUFFERS, "move_thr": MOVE_THR,
                        "loop_fps": LOOP_FPS, "rates": {"camera": rate_cam, "arm": RATE_ARM, **rates}},
           "settings": a.settings, "videos": a.videos}
    sts, vids = load_streams(a.ucf, a.meva, models)
    if a.videos != "all":
        cal, test = rc.split(vids)
        keep = cal if a.videos == "cal" else test
        sts = [st for st in sts if st["kind"] == "meva" or st["vid"] in keep]
        vids = {v: d for v, d in vids.items() if v in keep}
    u, per_inc = evaluate_u(sts, vids, rates)
    if not per_inc:     # MEVA alone: storage on the long-run clips, no incidents to cover
        res["recorders"] = u
        for name in [n for n in u if n.startswith("ours")]:
            print(f"[mtr] {name}: MEVA storage {u[name]['meva_storage']:.3f} of uniform "
                  f"({u[name]['meva_hours']:.2f} h)")
        for b in BUFFERS:
            for th in THETAS:
                r = u[f"mtr {b} {th}"]
                print(f"   mtr {b:5s} theta {th:8.5f}: MEVA storage {r['meva_storage']:.3f}, "
                      f"{r['meva_segments_per_h']:.0f} segments/h")
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
        return
    res["ucf_videos"] = {"anomaly": sum(v["category"] != "Normal" for v in vids.values()),
                         "normal": sum(v["category"] == "Normal" for v in vids.values())}
    res["recorders"] = u
    res["compare"] = compare(u, per_inc)
    o = u["ours original"]
    print(f"[mtr] UCF {res['ucf_videos']} ({a.videos}), incidents {o['incidents']}, normal "
          f"{o['normal_hours']:.2f} h, MEVA {o['meva_hours']}")
    for name in [n for n in u if n.startswith("ours")]:
        o = u[name]
        print(f"[mtr] {name}: storage normal {o['normal_storage']:.3f} meva {o['meva_storage']} | "
              f"coverage full-res {o['cov_full_res']:.3f} full-rate {o['cov_full_rate']:.3f} any "
              f"full-rate {o['any_full_rate']:.3f}")
    for b in BUFFERS:
        for th in THETAS:
            r = u[f"mtr {b} {th}"]
            print(f"   mtr {b:5s} theta {th:8.5f}: storage normal {r['normal_storage']:.3f} "
                  f"meva {r['meva_storage'] if r['meva_storage'] is None else round(r['meva_storage'], 3)} "
                  f"seg/h {r['normal_segments_per_h']:.0f} | coverage {r['cov_full_res']:.3f} any "
                  f"{r['any_full_rate']:.3f} none {r['no_footage']:.3f}")
    print("[mtr] compare:", json.dumps(res["compare"], indent=1))
    if a.det_dir:
        clips = event_clips(a.det_dir)
        res["events"] = evaluate_e(clips, THETAS)
        for b in BUFFERS:
            th = res["compare"]["ours original"][b].get("theta_s")
            if th is not None:
                print(f"[mtr] E at theta_s {b}:", json.dumps(res["events"][f"mtr {b} {th}"]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
