#!/usr/bin/env python3
"""Tests for edge-node/risk_model.py (task 3.5 deployment path).

The *_ref functions are frozen copies of the code that ran before the
module existed: capture_stream.risk_score, risk_calibration.replay and the
calibration's pandas feature code (frame_features + window_features). They
pin two promises: with no settings the node behaves exactly as shipped, and
the model the calibration fits is the model the node runs.

Run: python3 evaluation/test_risk_model.py      (pytest also works)
     RISK_MODEL_FAST=1 ... skips the video test (YOLO on a 37 s clip)
"""
import gzip
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(ROOT / "evaluation"))

import risk_model as rm  # noqa: E402
from temporal_policy import HYSTERESIS_FRAMES, RiskStateMachine  # noqa: E402

CLIP = ROOT / "experiments/phase2_w2w3_20261116/sources/cdnet_pedestrians.mp4"
UCF_CACHE = ROOT / "experiments/risk_calibration_20261206/features"
PRIO_NAME = {2: "high", 1: "medium", 0: "low"}


class Skip(Exception):
    pass


# ── frozen references ────────────────────────────────────────────────────
def _risk_score_ref(rois, motion_area_frac, hour_of_day, scene_change_score=0.0):
    score = 0.0
    for r in rois:
        p = r.get("priority", "low")
        if p == "high":
            score += 0.30
        elif p == "medium":
            score += 0.10
        else:
            score += 0.03
    score += min(float(motion_area_frac), 1.0) * 0.25
    if hour_of_day < 6 or hour_of_day >= 22:
        score += 0.20
    score += min(float(scene_change_score), 1.0) * 0.15
    score += min(len(rois) * 0.04, 0.15)
    return min(score, 1.0)


def _replay_ref(score, alert, fps, tau, hold_s, debounce):
    N, A, C = 0, 1, 2
    hold_f = max(1, int(round(hold_s * fps)))
    out = np.empty(len(score), np.int8)
    state, hyst, above, hold = N, 0, 0, 0
    for j in range(len(score)):
        hi = score[j] >= tau
        above = above + 1 if hi else 0
        if state == C:
            hold = hold_f if hi else hold - 1
            if hold <= 0:
                state, hyst = A, HYSTERESIS_FRAMES
        elif above >= debounce:
            state, hold = C, hold_f
        if state != C:
            if alert[j]:
                state = A
            elif hyst > 0:
                hyst -= 1
            else:
                state = N
        out[j] = state
    return out


def _features_ref(cols, rois, fps):
    """risk_calibration.frame_features + window_features as of 2026-12-06,
    for one stream starting at frame 0."""
    import pandas as pd
    n = len(rois)
    npers, nveh, nlow = np.zeros(n), np.zeros(n), np.zeros(n)
    close, speed = np.zeros(n), np.zeros(n)
    cen = []
    for j, rr in enumerate(rois):
        ps = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(1, b[3] - b[1])]
                       for b in rr if b[4] == 2]).reshape(-1, 3)
        cen.append(ps)
        npers[j] = len(ps)
        nveh[j] = sum(1 for b in rr if b[4] == 1)
        nlow[j] = sum(1 for b in rr if b[4] == 0)
        if len(ps) >= 2:
            d = np.hypot(ps[:, None, 0] - ps[None, :, 0], ps[:, None, 1] - ps[None, :, 1])
            d = d / (0.5 * (ps[:, None, 2] + ps[None, :, 2]))
            np.fill_diagonal(d, np.inf)
            close[j] = max(0.0, 2.0 - float(d.min()))
    lag = max(1, int(round(fps)))
    for j in range(lag, n):
        cur, old = cen[j], cen[j - lag]
        if len(cur) and len(old):
            d = np.hypot(cur[:, None, 0] - old[None, :, 0], cur[:, None, 1] - old[None, :, 1])
            speed[j] = min(3.0, float((d.min(1) / cur[:, 2]).max()))
    w = max(1, int(round(2.0 * fps)))
    br = pd.Series(np.asarray(cols["bright"], float))
    bchg = (br - br.shift(1).rolling(w, min_periods=1).mean()).abs().fillna(0).values
    f = {k: np.asarray(cols[k], float) for k in ("area", "scene", "mot", "fmean", "fp95", "fcoh",
                                                  "fper", "fper_rel", "mper")}
    ff = pd.DataFrame({"npers": npers, "nveh": nveh, "nlow": nlow, "area": f["area"],
                       "scene": f["scene"], "mot": f["mot"], "fmean": f["fmean"],
                       "fp95": f["fp95"], "fcoh": f["fcoh"], "fper": f["fper"],
                       "fper_rel": f["fper_rel"], "mper": f["mper"],
                       "close": close, "speed": speed, "bchg": bchg})
    r = ff.rolling(w, min_periods=1)
    X = pd.concat([r.mean().add_suffix("_mean"), r.max().add_suffix("_max")], axis=1)
    X = np.log1p(X.clip(lower=0))
    return tuple(X.columns), X.values


# ── helpers ──────────────────────────────────────────────────────────────
def _rand_rois(rng):
    out = []
    for _ in range(rng.choice([0, 0, 1, 1, 2, 3, 5, 7])):
        x, y = rng.randint(0, 600), rng.randint(0, 400)
        out.append({"bbox": [x, y, x + rng.randint(5, 120), y + rng.randint(5, 200)],
                    "priority": rng.choice(["high", "high", "medium", "low"]),
                    "class": rng.choice([0, 2, -1])})
    return out


def _synthetic_stream(seed, n=700):
    """Moving persons (some close, some still), vehicles, motion ROIs and
    random motion/brightness columns with exact zeros and steps."""
    rng = np.random.default_rng(seed)
    persons = [[rng.uniform(0, 600), rng.uniform(0, 400), rng.uniform(40, 180),
                rng.uniform(-6, 6), rng.uniform(-3, 3)] for _ in range(4)]
    rois, cols = [], {k: [] for k in ("bright", "area", "scene", "mot", "fmean", "fp95",
                                      "fcoh", "fper", "fper_rel", "mper")}
    bright = 120.0
    for j in range(n):
        rr = []
        for k, p in enumerate(persons):
            if (j // (60 + 17 * k)) % 3 == 2:          # persons come and go
                continue
            p[0] += p[3]
            p[1] += p[4]
            rr.append([int(p[0]), int(p[1]), int(p[0] + 0.4 * p[2]), int(p[1] + p[2]), 2, 0])
        if j % 50 < 20:
            rr.append([300, 300, 420, 360, 1, 2])
        if rng.random() < 0.1:
            rr.append([10, 10, 40, 30, 0, -1])
        rois.append(rr)
        bright += rng.normal(0, 2) + (40 if j == 350 else 0)
        cols["bright"].append(bright)
        cols["area"].append(rng.uniform(0, 0.3) if rr else 0.0)
        for c in ("scene", "mot", "fmean", "fp95", "fcoh", "fper", "fper_rel", "mper"):
            cols[c].append(0.0 if rng.random() < 0.2 else float(rng.exponential(0.5)))
    return cols, rois


def _stream_X(cols, rois, fps):
    fs = rm.FeatureState(fps)
    keys = ("bright", "mot", "fmean", "fp95", "fcoh", "fper", "fper_rel", "mper")
    return np.array([fs.update(rois[j], cols["area"][j], cols["scene"][j],
                               {k: cols[k][j] for k in keys}) for j in range(len(rois))])


def _logistic_params(X, coef, intercept):
    return {"features": list(rm.FEATURES), "mean": X.mean(0).tolist(),
            "scale": np.where(X.std(0) > 0, X.std(0), 1.0).tolist(),
            "coef": list(coef), "intercept": float(intercept)}


def _demo_coef():
    """A hand-set learned model that reacts to motion inside person boxes,
    person speed and proximity (for tests only)."""
    c = np.zeros(len(rm.FEATURES))
    for name, v in (("fper_max", 1.0), ("mper_mean", 0.8), ("speed_max", 0.8),
                    ("close_max", 0.6), ("npers_mean", 0.5), ("fmean_mean", 0.4)):
        c[rm.FEATURES.index(name)] = v
    return c


# ── tests ────────────────────────────────────────────────────────────────
def test_default_model_is_the_shipped_node():
    rng = random.Random(0)
    for _ in range(100):
        m, sm = rm.RiskModel(None, fps=15), RiskStateMachine()
        for _ in range(300):
            rois, area = _rand_rois(rng), rng.random() * 0.5
            hour, scene = rng.choice([3, 5, 6, 14, 21, 22, 23]), rng.random() * 0.4
            r = _risk_score_ref(rois, area, hour, scene)
            assert m.step(rois, area, hour, scene) == sm.step(r)
            assert m.risk == r and m.score == r and m.state == sm.state
    assert rm.RiskModel.load(None).name == rm.RiskModel({"model": "original"}).name == "original"


def test_capture_stream_uses_the_module():
    src = (ROOT / "edge-node/capture_stream.py").read_text()
    assert "def risk_score" not in src and "RiskStateMachine()" not in src
    assert "risk_model.step(" in src and "from risk_model import RiskModel, risk_score" in src


def test_calibrated_machine_matches_calibration_replay():
    rng = np.random.default_rng(1)
    for fps in (15.0, 12.5):
        for tau in (0.3, 0.55, 0.8):
            # smooth score with plateaus, exact == tau values and spikes
            s = np.clip(np.cumsum(rng.normal(0, 0.05, 3000)) % 1.0, 0, 1)
            s[rng.integers(0, 3000, 120)] = tau
            s[rng.integers(0, 3000, 60)] = 1.0
            alert = np.repeat(rng.random(300) < 0.5, 10)
            for hold in (0.05, 2.0, 5.0, 10.0):
                for deb in (1, 8, 15):
                    got = rm.replay(s, alert, fps, tau, hold, deb)
                    want = _replay_ref(s, alert, fps, tau, hold, deb)
                    assert np.array_equal(got, want), (fps, tau, hold, deb)


def test_orig_tau_model_step_matches_replay():
    rng = random.Random(2)
    st = rm.make_settings("orig-tau", 0.7, 5.0, 8, 15.0)
    m = rm.RiskModel(st, fps=15)
    risks, states = [], []
    hold = 0
    for _ in range(4000):
        if hold <= 0:                      # scenes persist for 1-40 frames
            rois, hold = _rand_rois(rng), rng.randint(1, 40)
        hold -= 1
        area, scene = rng.random() * 0.5, rng.random() * 0.4
        m.step(rois, area, 14, scene)
        risks.append(m.risk)
        states.append(rm.STATE_CODE[m.state])
        assert m.score == m.risk == _risk_score_ref(rois, area, 14, scene)
    r = np.array(risks)
    assert np.array_equal(np.array(states, np.int8), _replay_ref(r, r >= 0.30, 15.0, 0.7, 5.0, 8))
    assert len(set(states)) == 3


def test_feature_state_matches_pandas_reference_synthetic():
    for seed, fps in ((0, 15.0), (1, 12.5), (2, 30.0)):
        cols, rois = _synthetic_stream(seed)
        names, ref = _features_ref(cols, rois, fps)
        assert names == rm.FEATURES
        got = _stream_X(cols, rois, fps)
        assert got.shape == ref.shape
        assert np.max(np.abs(got - ref)) < 1e-9, np.max(np.abs(got - ref))
        assert np.ptp(got[:, rm.FEATURES.index("close_max")]) > 0
        assert np.ptp(got[:, rm.FEATURES.index("speed_max")]) > 0


def test_feature_state_matches_pandas_reference_on_cached_ucf():
    paths = sorted(UCF_CACHE.glob("*.json.gz"))[:3]
    if not paths:
        raise Skip("no cached UCF features")
    for p in paths:
        o = json.load(gzip.open(p, "rt"))
        fps = o["meta"]["src_fps"] / o["meta"]["step"]
        _, ref = _features_ref(o["cols"], o["rois"], fps)
        got = _stream_X(o["cols"], o["rois"], fps)
        assert np.max(np.abs(got - ref)) < 1e-9, (p.name, np.max(np.abs(got - ref)))


def test_calibration_stream_features_are_the_live_code():
    import pandas as pd
    import risk_calibration as rc
    cols, rois = _synthetic_stream(3, n=400)
    df = pd.DataFrame({k: np.asarray(v, float) for k, v in cols.items()})
    full = rc.stream_features(df, rois, 15.0, 0, 400)
    assert np.array_equal(full, _stream_X(cols, rois, 15.0))
    # a later shot starts with empty history, like a camera that just started
    part = rc.stream_features(df, rois, 15.0, 150, 400)
    sub = {k: v[150:] for k, v in cols.items()}
    assert np.array_equal(part, _stream_X(sub, rois[150:], 15.0))


def test_logistic_matches_sklearn():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import risk_calibration as rc
    rng = np.random.default_rng(4)
    X = np.abs(rng.normal(0, 1, (800, len(rm.FEATURES))))
    X[:, 5] = 0.0                                          # a constant column
    y = (X[:, 0] + X[:, 7] + rng.normal(0, 0.5, 800) > 2.0).astype(int)
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=3000)).fit(X, y)
    lr = rm.Logistic(json.loads(json.dumps(rc.logistic_params(model))))   # via JSON
    Xt = np.vstack([np.abs(rng.normal(0, 1, (300, len(rm.FEATURES)))),
                    np.full((1, len(rm.FEATURES)), 80.0), np.zeros((1, len(rm.FEATURES)))])
    want = model.predict_proba(Xt)[:, 1]
    got = np.array([lr(x) for x in Xt])
    assert np.max(np.abs(got - want)) < 1e-12, np.max(np.abs(got - want))


def test_settings_round_trip_and_validation():
    X = np.abs(np.random.default_rng(5).normal(0, 1, (50, len(rm.FEATURES))))
    lp = _logistic_params(X, _demo_coef(), -1.0)
    st = rm.make_settings("learned", 0.6, 2.0, 8, 15.0, logistic=lp, source={"test": True})
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "risk_model_learned.json"
        p.write_text(json.dumps(st))
        m = rm.RiskModel.load(str(p), fps=15)
        assert m.name == "learned" and "learned tau=0.6" in m.describe()
        assert rm.RiskModel.load(str(p), fps=14).name == "learned"        # within 10 %

        def bad(change, fps=15.0):
            s = json.loads(json.dumps(st))
            change(s)
            try:
                rm.RiskModel(s, fps=fps)
            except (ValueError, KeyError):
                return True
            return False

        assert bad(lambda s: s.update(format="risk-model-v0"))
        assert bad(lambda s: s.update(model="fancy"))
        assert bad(lambda s: s["logistic"]["features"].reverse())
        assert bad(lambda s: s.update(win_s=3.0))
        assert bad(lambda s: s.update(hysteresis_frames=4))
        assert bad(lambda s: s.update(alert_threshold=0.4))
        assert bad(lambda s: None, fps=30.0)                               # loop rate
        assert not bad(lambda s: None)
    try:
        rm.RiskModel(st).step([], 0.0, 14, 0.0)
        raise AssertionError("learned model ran without the grey frame")
    except ValueError:
        pass


def test_live_runner_matches_offline_calibration_path():
    """The live per-frame path (Runner -> RiskModel with a learned model, the
    node's code) against the calibration path (feature cache ->
    stream_features -> Logistic -> replay) on a real clip. The only
    difference allowed is the cache's 5-decimal rounding."""
    if os.environ.get("RISK_MODEL_FAST"):
        raise Skip("RISK_MODEL_FAST set")
    if not CLIP.exists():
        raise Skip(f"{CLIP} missing")
    import cv2
    import pandas as pd
    import risk_calibration as rc
    import risk_features as rf
    import w3_event_recall as rec
    det, merge_rois = rf.load_models(threads=2)
    cache = rf.extract(CLIP, det, merge_rois)                    # YOLO, original model
    meta, cols, rois = cache["meta"], cache["cols"], cache["rois"]
    fps = meta["src_fps"] / meta["step"]
    df = pd.DataFrame({k: np.asarray(v, float) for k, v in cols.items()})
    X = rc.stream_features(df, rois, fps, 0, len(df))
    lp = _logistic_params(X, _demo_coef(), -1.0)
    lr = rm.Logistic(lp)
    off_score = np.array([lr(x) for x in X])
    tau = float(np.quantile(off_score, 0.7))
    st = rm.make_settings("learned", tau, 2.0, 8, fps, logistic=lp)
    off_state = rm.replay(off_score, df.risk.values >= 0.30, fps, tau, 2.0, 8)

    # live path, same frames and detections (cached boxes are the detector's ints)
    runner = rec.Runner("REF", meta["hour_ref"], rf.LOOP_FPS, model=st)
    dets = {int(k): v for k, v in cache["dets"].items()}
    cap = cv2.VideoCapture(str(CLIP))
    on_score, on_state, on_risk, on_motion, t_model = [], [], [], [], []
    i = j = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % meta["step"] == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            def get_det(_idx, j=j):
                return [{"bbox": b[:4], "priority": PRIO_NAME[b[4]], "class": b[5]}
                        for b in dets[j]]
            t0 = time.perf_counter()
            runner.step(j, frame, gray, get_det, merge_rois)
            t_model.append(time.perf_counter() - t0)
            on_score.append(runner.rm.score)
            on_state.append(rm.STATE_CODE[runner.state])
            on_risk.append(runner.rm.risk)
            on_motion.append([runner.rm.motion[k] for k in ("bright", "mot", "fmean", "fp95",
                                                              "fcoh", "fper", "fper_rel", "mper")])
            j += 1
        i += 1
    cap.release()
    on_score, on_state = np.array(on_score), np.array(on_state, np.int8)
    assert len(on_score) == len(off_score) == meta["n_frames"]
    # same ROIs and original risk as the cache (rounding only)
    assert np.max(np.abs(np.array(on_risk) - df.risk.values)) < 1e-4
    # the node's motion features are the cached ones (rounding only)
    cached_m = df[["bright", "mot", "fmean", "fp95", "fcoh", "fper", "fper_rel", "mper"]].values
    dm = np.max(np.abs(np.array(on_motion) - cached_m))
    assert dm < 1e-4, dm
    ds = np.max(np.abs(on_score - off_score))
    agree = float(np.mean(on_state == off_state))
    print(f"      {CLIP.name}: {len(on_score)} frames, max |score diff| {ds:.2e}, "
          f"state agreement {100 * agree:.2f} %, CRITICAL {100 * np.mean(on_state == 2):.1f} % "
          f"of frames, Runner+model {1e3 * np.median(t_model):.1f} ms/frame (median)")
    assert ds < 1e-3, ds
    assert agree >= 0.99
    assert (on_state == 2).any() and (on_state == 0).any()


def _v2(floor=0.5, **k):
    X = np.abs(np.random.default_rng(5).normal(0, 1, (50, len(rm.FEATURES))))
    a = dict(gate="person/vehicle", standout={"alarms_per_hour": 6})
    a.update(k)
    return rm.make_settings("learned", floor, 10.0, 1, 15.0,
                            logistic=_logistic_params(X, _demo_coef(), -1.0), **a)


def _x(persons=1, vehicles=0):
    x = np.zeros(len(rm.FEATURES))
    x[rm.FEATURES.index("npers_max")], x[rm.FEATURES.index("nveh_max")] = persons, vehicles
    return x


def test_v1_settings_run_as_before_through_the_rule():
    rng = np.random.default_rng(7)
    s = np.clip(np.cumsum(rng.normal(0, 0.05, 6000)) % 1.0, 0, 1)
    alert = np.repeat(rng.random(600) < 0.5, 10)
    st = rm.make_settings("orig-tau", 0.6, 2.0, 8, 15.0)
    assert st["format"] == rm.FORMAT and "gate" not in st and "standout" not in st
    assert np.array_equal(rm.replay_rule(s, alert, None, rm.AlarmRule(st, 15.0)),
                          _replay_ref(s, alert, 15.0, 0.6, 2.0, 8))


def test_gate_needs_a_person_or_vehicle():
    n = 300
    for x, want in ((_x(0, 0), False), (_x(1, 0), True), (_x(0, 1), True)):
        st = rm.replay_rule(np.full(n, 0.99), np.ones(n, bool), [x] * n, rm.AlarmRule(_v2(standout=None), 15.0))
        assert bool((st == 2).any()) == want and (st >= 1).all()      # ALERT either way
    only = rm.AlarmRule(_v2(gate="person", standout=None), 15.0)
    assert not (rm.replay_rule(np.full(n, 0.99), np.ones(n, bool), [_x(0, 1)] * n, only) == 2).any()


def test_threshold_follows_the_camera():
    """A walkway whose score peaks every 20 s: the fixed threshold fires at
    every peak, version 2 about six times an hour, and an incident that stands
    out from the crowd is still caught on its first frame."""
    fps, rng = 15.0, np.random.default_rng(8)
    n = int(3 * 3600 * fps)
    s = np.full(n, 0.2)
    for a in range(0, n, int(20 * fps)):
        s[a:a + 15] = rng.uniform(0.6, 0.9)
    x, alert = [_x()] * n, np.ones(n, bool)
    onsets = lambda st: int(((st[1:] == 2) & (st[:-1] != 2)).sum() + (st[0] == 2))    # noqa: E731
    fixed = onsets(rm.replay_rule(s, alert, x, rm.AlarmRule(_v2(standout=None), fps)))
    rule = rm.AlarmRule(_v2(), fps)
    st = rm.replay_rule(s, alert, x, rule)
    warm = int(600 * fps)
    assert fixed == 540, fixed                                        # 180 an hour
    assert onsets(st[:warm]) == 30                                    # no history yet: the floor
    later = onsets(st[warm:]) / (n / fps / 3600 - 1 / 6)
    assert 3 <= later <= 9, later
    assert 0.85 < rule.standout.threshold < 0.9
    quiet = rm.replay_rule(np.full(300, 0.2), np.ones(300, bool), [_x()] * 300, rule)
    assert (quiet[151:] == 1).all()                                   # the hold has run out
    assert rule.step(0.95, True, _x())[0] == rm.STATE_CRITICAL
    # a quiet camera never goes below the floor
    q = rm.Standout(0.5, fps)
    for v in np.full(int(1800 * fps), 0.1):
        assert q.update(v) == 0.5


def test_standout_ignores_the_present_block():
    q = rm.Standout(0.5, 15.0, alarms_per_hour=6, min_s=60.0)
    for _ in range(int(120 * 15)):
        q.update(0.3)
    thr = [q.update(0.9) for _ in range(int(29 * 15))]                # an incident of 29 s
    assert thr == [0.5] * len(thr)


def test_live_v2_model_matches_its_replay():
    rng = random.Random(9)
    st = _v2(floor=0.3, standout={"alarms_per_hour": 6, "window_s": 120.0, "block_s": 2.0, "min_s": 10.0})
    m, rule, seen = rm.RiskModel(st, fps=15), rm.AlarmRule(st, 15.0), set()
    img, hold, rois = np.random.default_rng(9), 0, []
    for k in range(1500):
        if hold <= 0:
            rois, hold = _rand_rois(rng), rng.randint(1, 40)
        hold -= 1
        gray = np.clip(img.normal(110, 12, (120, 160)) + 40 * (k % 97 < 20), 0, 255).astype(np.uint8)
        state, _ = m.step(rois, rng.random() * 0.3, 14, rng.random() * 0.2, gray)
        assert state == rule.step(m.score, m.risk >= 0.30, m.x)[0]
        assert m.threshold == rule.threshold >= 0.3
        seen.add(state)
    assert len(seen) == 3 and "budget=6" in m.describe() and "gate=person/vehicle" in m.describe()


def test_moving_raises_alert_only():
    gray = np.full((120, 160), 100, np.uint8)
    for settings in (None, rm.make_settings("orig-tau", 0.7, 5.0, 8, 15.0), _v2()):
        m = rm.RiskModel(settings, fps=15)
        assert [m.step([], 0.0, 14, 0.0, gray)[0] for _ in range(20)] == [rm.STATE_NORMAL] * 20
        assert [m.step([], 0.0, 14, 0.0, gray, moving=True)[0] for _ in range(60)] == [rm.STATE_ALERT] * 60
        back = [m.step([], 0.0, 14, 0.0, gray)[0] for _ in range(20)]
        assert back[0] in (rm.STATE_ALERT, rm.STATE_NORMAL) and back[-1] == rm.STATE_NORMAL
        assert m.risk == 0.0                                          # the reported risk is untouched


def test_shown_score_is_the_deciding_one():
    gray, person = np.full((120, 160), 100, np.uint8), [{"bbox": [60, 30, 80, 90], "priority": "high", "class": 0}]
    m = rm.RiskModel(_v2(), fps=15)
    for k in range(60):
        state, _ = m.step(person if k >= 20 else [], 0.1, 14, 0.0, gray)
        assert m.alarm_score == (m.score if m._sm.gate_open else 0.0)
        if k < 20:
            assert m.alarm_score == 0.0 and state == rm.STATE_NORMAL
    assert m._sm.gate_open and m.alarm_score == m.score
    m = rm.RiskModel(None, fps=15)
    m.step(person, 0.1, 14, 0.0)
    assert m.alarm_score == m.risk > 0 and m.threshold == 0.65


def test_v2_settings_are_checked():
    def bad(change):
        s = json.loads(json.dumps(_v2()))
        change(s)
        try:
            rm.RiskModel(s, fps=15)
        except (ValueError, TypeError):
            return True
        return False
    assert not bad(lambda s: None) and _v2()["format"] == rm.FORMAT_V2
    assert bad(lambda s: s.update(format=rm.FORMAT))                  # an old node must not half-run it
    assert bad(lambda s: s.update(gate="cat"))
    assert bad(lambda s: s["standout"].update(alarms=3))
    assert bad(lambda s: s.update(model="orig-tau"))


def test_which_rule_a_node_runs():
    v2 = rm.settings_for(None, "v2", 15)
    assert v2["gate"] and v2["standout"]["alarms_per_hour"] == 6 and rm.RiskModel(v2, fps=15).name == "learned"
    assert rm.settings_for(None, "v1", 15) is None                    # as everything measured before
    assert rm.settings_for("original", "v2", 15) is None
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "rule.json"
        p.write_text(json.dumps(_v2()))
        assert rm.settings_for(str(p), "v1", 15) == rm.load_settings(p)
    assert rm.settings_for(None, "v2", 14) and rm.settings_for(None, "v2", 25) is None      # trained at 15 fps


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    fails = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS {name} ({time.time() - t0:.1f}s)")
        except Skip as e:
            print(f"SKIP {name}: {e}")
        except Exception as e:                       # noqa: BLE001
            fails += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
