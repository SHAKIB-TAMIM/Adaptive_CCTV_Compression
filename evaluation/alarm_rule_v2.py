#!/usr/bin/env python3
"""
Alarm rule, version 2: chosen on development data, then read once on footage
that had no part in the choice (2026-12-17).

The calibrated rule of 2026-12-06 compares one learned score with one fixed
threshold. It caught 73 % of the held-out incidents (the hand-set rule 87 %),
fired 143 times an hour on a busy walkway, and a windy clip without people
raised it. Version 2 keeps the score and its weights and changes the trigger
(edge-node/risk_model.py, AlarmRule): an object gate, a threshold that follows
the camera, and a 10 s hold.

DEVELOPMENT (--stage dev)
  Data: the calibration half of UCF-Crime (risk_calibration.split, the half the
  weights were fitted on) and the two MEVA cameras, corridor G423 and gym G299.
  Fixed beforehand: gate person/vehicle, hold 10 s (the post-event window),
  budget 6 alarms an hour (one per ten minutes), 1 h of history in 30 s blocks,
  adaptation from 10 min of history on.
  Chosen: the floor of the threshold, as the highest value of FLOORS at which a
  camera that has just started catches at least as many calibration incidents
  as the hand-set rule. Other gates, holds and budgets are tabulated only.
  Writes risk_model_v2.json, the file the nodes load.

TEST (--stage test), fixed before it was run and run once
  1. UCF-Crime's test half: incident recall at CRITICAL, full-quality coverage,
     and CRITICAL time and onsets per hour on normal videos, for the hand-set
     rule, the calibrated rule and version 2; 95 % bootstrap intervals over
     incidents (2000 resamples, seed 0), exact McNemar tests of v2 against both.
  2. The same incidents on a busy camera. UCF videos last minutes, so there the
     threshold never adapts and 1. shows a camera that has just started. Every
     test video is therefore also played as if it happened on a routine camera,
     after each full hour of that camera's day: corridor, gym, and the ADOC
     walkway (24 h), which had no part in the development.
  3. Alarms per hour, CRITICAL time and archived time on the ADOC day, whole,
     by day and by night, for the three rules; share of ADOC's annotated events
     with a CRITICAL frame. The states are written for the storage measurement.

  python3 evaluation/alarm_rule_v2.py --stage dev  --out experiments/alarm_rule_v2_20261217
  python3 evaluation/alarm_rule_v2.py --stage test --out experiments/alarm_rule_v2_20261217
"""

import argparse
import copy
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "edge-node"))

import risk_calibration as rc  # noqa: E402
from risk_model import (AlarmRule, Logistic, load_settings, make_settings,  # noqa: E402
                        replay_original, replay_rule)
from temporal_policy import RiskStateMachine  # noqa: E402

E = ROOT / "experiments"
UCF = E / "risk_calibration_20261206" / "features"
V1 = E / "risk_calibration_20261206" / "risk_model_learned.json"
MEVA = {"corridor": E / "meva_longrun_cal_20261211/features_G423",
        "gym": E / "meva_longrun_cal_20261211/features_G299"}
ADOC = E / "adoc_scores_20261217"
ADOC_DATA = E / "adoc_24h_20261211/data"
ADOC_RUN = E / "adoc_24h_20261211/run"

FLOORS = (0.50, 0.534, 0.56, 0.58, 0.60, 0.625, 0.65, 0.718)
GATE, HOLD_S = "person/vehicle", 10.0
STANDOUT = {"alarms_per_hour": 6, "window_s": 3600.0, "block_s": 30.0, "min_s": 600.0}
PRE_S, POST_S = rc.PRE_S, rc.POST_S
BOOT, SEED = 2000, 0


# ── data ─────────────────────────────────────────────────────────────────
def scored(streams, lr):
    for st in streams:
        st.score = np.array([lr(x) for x in st.X])
        st.X = st.X.astype(np.float32)       # the gate only asks for > 0
    return streams


def cached(path, build):
    """Streams are slow to rebuild from the caches; kept next to the results."""
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    v = build()
    tmp = path.with_suffix(".part")
    with open(tmp, "wb") as f:
        pickle.dump(v, f)
    tmp.replace(path)
    return v


def load_ucf(work, lr):
    import w3_event_recall as rec

    def build():
        vids, streams = rc.build_ucf(sorted(UCF.glob("*.json.gz")), rec._live_fns()[1])
        return vids, scored(streams, lr)
    return cached(work / "ucf.pkl", build)


def load_camera(work, name, folder, lr):
    import w3_event_recall as rec

    def build():
        paths = sorted(Path(folder).glob("*.json.gz"))
        if name == "walkway":
            streams, bad, fresh = load_day(paths, rec._live_fns()[1])
            print(f"[alarm] walkway: {len(streams)} clips, recorded from a fresh start: {', '.join(fresh)}", flush=True)
        else:
            streams, bad = rc.build_meva(paths, rec._live_fns()[1])
        if bad:
            sys.exit(f"[alarm] {name}: {bad} frames do not reproduce the recorded states")
        return scored(streams, lr)
    return cached(work / f"{name}.pkl", build)


def replay_check(meta, df, rois, risk_score, sm):
    """rc.equivalence with a given state machine, which it moves on."""
    bad, area, scene, st = 0, df.area.values, df.scene.values, df.state.values
    for j, rr in enumerate(rois):
        r = risk_score([{"bbox": b[:4], "priority": rc.PRIO[b[4]]} for b in rr],
                       area[j], meta["hour_ref"], scene[j])
        s, _ = sm.step(r)
        bad += rc.STATE[s] != st[j]
    return bad


def load_day(paths, risk_score):
    """The walkway: one camera's day, its clips in time order. adoc_scores.py
    recorded the shipped state machine continuing from clip to clip within a
    6 h part, and from a fresh start at the beginning of a part or where an
    interrupted part was resumed. Each clip must reproduce its recorded states
    one of these two ways (rc.equivalence starts every file afresh, which only
    fits separate clips). Returns the streams, the frames reproduced neither
    way, and the clips recorded from a fresh start."""
    streams, bad, fresh, sm = [], 0, [], None
    for p in paths:
        meta, df, rois, _ = rc.load(p)
        tries = ([copy.deepcopy(sm)] if sm is not None else []) + [RiskStateMachine()]
        best = None
        for m in tries:
            n = replay_check(meta, df, rois, risk_score, m)
            if best is None or n < best[0]:
                best = (n, m)
            if n == 0:
                break
        bad += best[0]
        if best[1] is tries[-1]:
            fresh.append(meta["key"])
        sm = best[1]
        st = rc.Stream(meta["key"], meta, df, rois, 0, len(df))
        st.camera = meta["camera"]
        streams.append(st)
    return streams, bad, fresh


def replay_hand_set(streams):
    """The shipped state machine over one camera's clips in time order,
    continuing from clip to clip as the other rules do with carry."""
    sm, out = RiskStateMachine(), []
    for st in streams:
        out.append(np.array([rc.STATE[sm.step(r)[0]] for r in np.asarray(st.risk, float).tolist()], np.int8))
    return out


# ── rules ────────────────────────────────────────────────────────────────
def play(streams, settings, carry=False, warm=None):
    """States per stream. settings None = the hand-set rule. carry: the streams
    are one camera in time order. warm: an AlarmRule whose threshold history
    each stream starts from (its state machine starts in NORMAL)."""
    if settings is None:
        return replay_hand_set(streams) if carry else [replay_original(st.risk) for st in streams]
    out, rule = [], None
    for st in streams:
        if warm is not None:
            rule = AlarmRule(settings, st.fps)
            rule.standout = copy.deepcopy(warm.standout)
        elif rule is None or not carry:
            rule = AlarmRule(settings, st.fps)
        out.append(replay_rule(st.score, st.alert, st.X, rule))
    return out


def hourly_rules(streams, settings):
    """The camera's AlarmRule after each full hour of footage, and the states."""
    rule, t, marks, states = AlarmRule(settings, streams[0].fps), 0.0, [], []
    for st in streams:
        states.append(replay_rule(st.score, st.alert, st.X, rule))
        t += len(st.t) / st.fps
        if t >= 3600.0 * (len(marks) + 1) - 1.0:
            marks.append(copy.deepcopy(rule))
    if not marks:
        marks.append(copy.deepcopy(rule))
    return marks, states


def camera_row(streams, states):
    """Alarms, CRITICAL time and time inside event clips (15 s before an onset
    to the end of the CRITICAL state, at least 10 s)."""
    sec = sum(len(st.t) / st.fps for st in streams)
    n = clip = crit = 0
    for st, s in zip(streams, states):
        eps = rc.episodes(st.t, s, st.fps)
        n += len(eps)
        crit += int((s == rc.C).sum()) / st.fps
        iv = [(a - PRE_S, max(b, a + POST_S)) for a, b in eps]
        clip += rc._overlap(iv, st.t[0], st.t[-1] + 1 / st.fps)
    return {"hours": round(sec / 3600, 3), "alarms_per_hour": round(n / sec * 3600, 2),
            "critical_pct": round(100 * crit / sec, 2), "event_clip_pct": round(100 * clip / sec, 2)}


def incident_rows(streams, states, vids, vset):
    """rc.evaluate's numbers, plus caught / covered per incident."""
    r = rc.evaluate(streams, states, vids, vset)
    per = {}
    for v in sorted(vset):
        if vids[v]["category"] == "Normal":
            continue
        sel = [(st, s) for st, s in zip(streams, states) if st.vid == v]
        for k, w in enumerate(vids[v]["windows"]):
            one = {v: dict(vids[v], windows=[w])}
            q = rc.evaluate([a for a, _ in sel], [b for _, b in sel], one, {v})
            if q["incidents"]:
                per[f"{v}#{k}"] = (q["recall_c"], q["full_cov"])
    assert len(per) == r["incidents"] and abs(np.mean([x[0] for x in per.values()]) - r["recall_c"]) < 1e-9
    return r, per


def ci(x):
    x, rng = np.asarray(x, float), np.random.default_rng(SEED)
    m = x[rng.integers(0, len(x), (BOOT, len(x)))].mean(1)
    return [round(100 * float(np.percentile(m, q)), 1) for q in (2.5, 97.5)]


def mcnemar(a, b):
    """Exact two-sided p for paired yes/no outcomes."""
    up, dn = sum(x > y for x, y in zip(a, b)), sum(x < y for x, y in zip(a, b))
    n, k = up + dn, min(up, dn)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"only_first": up, "only_second": dn, "p": round(p, 4)}


def summary(r, per):
    c, f = [x[0] for x in per.values()], [x[1] for x in per.values()]
    return {"incidents": r["incidents"], "recall_pct": round(100 * r["recall_c"], 1), "recall_ci95": ci(c),
            "full_quality_pct": round(100 * r["full_cov"], 1), "full_quality_ci95": ci(f),
            "normal_hours": round(r["neg_hours"], 2), "normal_critical_pct": round(100 * r["neg_occ_c"], 1),
            "normal_onsets_per_hour": round(r["neg_onsets_h"], 1)}


def line(tag, s):
    return (f"{tag:44s} recall {s['recall_pct']:5.1f} {s['recall_ci95']}  full quality {s['full_quality_pct']:5.1f}  "
            f"normal videos: CRITICAL {s['normal_critical_pct']:4.1f} %, {s['normal_onsets_per_hour']:4.1f}/h")


# ── stages ───────────────────────────────────────────────────────────────
def v2_settings(v1, floor, gate=GATE, hold=HOLD_S, standout=STANDOUT, source=None):
    return make_settings("learned", floor, hold, v1["debounce"], v1["fps"], logistic=v1["logistic"],
                         gate=gate, standout=standout, source=source)


def dev(out, work, v1, lr):
    vids, streams = load_ucf(work, lr)
    cal, _ = rc.split(vids)
    cs = [st for st in streams if st.vid in cal]
    cams = {n: load_camera(work, n, d, lr) for n, d in MEVA.items()}
    res = {"data": "UCF-Crime calibration half; MEVA G423 (corridor) and G299 (gym)", "rules": {}}

    def add(tag, settings):
        s = summary(*incident_rows(cs, play(cs, settings), vids, cal))
        row = {"just_started": s, "cameras": {}}
        txt = line(tag, s)
        for n, ms in cams.items():
            if settings is None or not settings.get("standout"):
                row["cameras"][n] = camera_row(ms, play(ms, settings, carry=settings is not None))
            else:
                marks, states = hourly_rules(ms, settings)
                per_h = [summary(*incident_rows(cs, play(cs, settings, warm=m), vids, cal)) for m in marks]
                rec = [p["recall_pct"] for p in per_h]
                row["cameras"][n] = dict(camera_row(ms, states), thresholds=[round(m.standout.threshold, 4) for m in marks],
                                         recall_after_each_hour=rec)
                txt += f"\n{'':44s} {n}: incidents there {min(rec):.1f}-{max(rec):.1f} % caught"
            c = row["cameras"][n]
            txt += f"\n{'':44s} {n}: {c['alarms_per_hour']:.1f} alarms/h, CRITICAL {c['critical_pct']:.1f} %, clips {c['event_clip_pct']:.1f} %"
        res["rules"][tag] = row
        print(txt, flush=True)
        return row

    hand = add("hand-set rule", None)
    add("calibrated rule (v1)", v1)
    add("v1 + gate", dict(v2_settings(v1, v1["tau"], hold=v1["hold_s"], standout=None)))
    add("v1 + gate + hold 10 s", v2_settings(v1, v1["tau"], standout=None))
    grid = {f: add(f"v2 floor {f}", v2_settings(v1, f)) for f in FLOORS}
    need = hand["just_started"]["recall_pct"]
    ok = [f for f in FLOORS if grid[f]["just_started"]["recall_pct"] >= need]
    floor = max(ok)
    add(f"v2 floor {floor}, no gate", v2_settings(v1, floor, gate=None))
    for b in (3, 12):
        add(f"v2 floor {floor}, budget {b}/h", v2_settings(v1, floor, standout=dict(STANDOUT, alarms_per_hour=b)))
    for h in (2.0, 5.0):
        add(f"v2 floor {floor}, hold {h:g} s", v2_settings(v1, floor, hold=h))
    res["chosen"] = {"floor": floor, "criterion": f"highest floor with recall >= the hand-set rule's {need} %"}
    s = v2_settings(v1, floor, source={"script": "evaluation/alarm_rule_v2.py", "date": "2026-12-17",
                                       "weights_from": str(V1.relative_to(ROOT)), "development": res["data"]})
    (out / "risk_model_v2.json").write_text(json.dumps(s, indent=1))
    (out / "dev.json").write_text(json.dumps(res, indent=1))
    print(f"[alarm] chosen floor {floor} -> {out / 'risk_model_v2.json'}")


def adoc_rows(streams, states):
    """The states in adoc_longrun.py's row format, for adoc_read / the storage run."""
    import adoc_read
    night = {r["key"]: r["night"] for r in adoc_read.load(ADOC_RUN)}
    rows = []
    for st, s in zip(streams, states):
        cut = np.flatnonzero(np.diff(s)) + 1
        edges = [0, *cut.tolist(), len(s)]
        key = st.meta["key"]
        rows.append({"key": key, "part": int(key[4]), "frame0": int(key.split("_")[1]) * adoc_read.CLIP_FRAMES,
                     "camera_frames": len(s) // adoc_read.REP, "duration_s": len(s) / st.fps, "night": night[key],
                     "runs": [[adoc_read.STATES[s[a]], a, b] for a, b in zip(edges[:-1], edges[1:])]})
    return rows


def test(out, work, v1, lr):
    import adoc_read
    v2 = load_settings(out / "risk_model_v2.json")
    rules = {"hand-set": None, "calibrated": v1, "v2": v2}
    vids, streams = load_ucf(work, lr)
    _, held = rc.split(vids)
    ts = [st for st in streams if st.vid in held]
    res = {"ucf_test": {}, "on_a_routine_camera": {}, "adoc": {}}
    per = {}
    for n, s in rules.items():
        r, per[n] = incident_rows(ts, play(ts, s), vids, held)
        res["ucf_test"][n] = dict(summary(r, per[n]), by_category=rc.by_category(ts, play(ts, s), vids, held))
        print(line(f"TEST {n}", res["ucf_test"][n]), flush=True)
    ks = sorted(per["v2"])
    for o in ("calibrated", "hand-set"):
        res["ucf_test"][f"v2_vs_{o}"] = mcnemar([per["v2"][k][0] for k in ks], [per[o][k][0] for k in ks])
        print(f"  v2 against {o}: {res['ucf_test'][f'v2_vs_{o}']}")
    parts = sorted(ADOC.glob("part*.json.gz"))
    if len(parts) != 288:
        print(f"[alarm] ADOC scores: {len(parts)} of 288 clips; the walkway is read when they are complete")
    cams = {n: load_camera(work, n, d, lr) for n, d in MEVA.items()}
    if len(parts) == 288:
        cams["walkway"] = load_camera(work, "walkway", ADOC, lr)
    for n, ms in cams.items():
        marks, states = hourly_rules(ms, v2)
        rows = [summary(*incident_rows(ts, play(ts, v2, warm=m), vids, held)) for m in marks]
        rec = [r["recall_pct"] for r in rows]
        res["on_a_routine_camera"][n] = {
            "hours": len(marks), "thresholds": [round(m.standout.threshold, 4) for m in marks], "recall_pct": rec,
            "recall_mean": round(float(np.mean(rec)), 1), "recall_min": min(rec), "recall_max": max(rec),
            "full_quality_mean": round(float(np.mean([r["full_quality_pct"] for r in rows])), 1)}
        print(f"TEST incidents on the {n}: caught {np.mean(rec):.1f} % on average over {len(marks)} h ({min(rec)}-{max(rec)})", flush=True)
        if n != "walkway":
            continue
        for rn, rs in rules.items():
            sts = states if rn == "v2" else play(ms, rs, carry=True)
            rr = adoc_rows(ms, sts)
            sel = {"day+night": [True] * len(rr), "day": [not r["night"] for r in rr], "night": [r["night"] for r in rr]}
            res["adoc"][rn] = {k: camera_row([m for m, f in zip(ms, keep) if f], [x for x, f in zip(sts, keep) if f])
                               for k, keep in sel.items()}
            res["adoc"][rn]["events"] = adoc_read.event_read(rr, ADOC_DATA)
            print(f"  walkway, {rn}: {res['adoc'][rn]['day+night']}", flush=True)
            if rn == "v2":
                (out / "adoc_states_v2.json").write_text(json.dumps(rr))
    (out / "test.json").write_text(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["dev", "test"], required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    work = out / "streams"
    work.mkdir(parents=True, exist_ok=True)
    v1 = load_settings(V1)
    {"dev": dev, "test": test}[a.stage](out, work, v1, Logistic(v1["logistic"]))


if __name__ == "__main__":
    main()
