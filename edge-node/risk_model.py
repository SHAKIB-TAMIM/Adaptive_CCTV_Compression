#!/usr/bin/env python3
"""
Edge-node risk model: the per-frame risk score and the NORMAL / ALERT /
CRITICAL state machine (deployment path of the risk calibration, task 3.5).

One implementation, used by
  - the live node        edge-node/capture_stream.py
  - the offline replays  evaluation/w3_event_recall.Runner, which the MEVA
                         long run and the risk-feature cache drive
  - the calibration      evaluation/risk_calibration.py (stream features,
                         learned score, state replay, exported settings)
so the model that was calibrated is the model that runs.

Models (the "model" field of a settings file):
  original  risk_score + temporal_policy.RiskStateMachine, unchanged. The
            default when no settings file is given.
  orig-tau  CRITICAL from the original risk score with a calibrated
            threshold `tau`, `debounce` and `hold_s` (CalibratedStateMachine)
  learned   CRITICAL from a logistic regression on causal 2 s window
            features (FeatureState over MotionFeatures), same state machine
In the calibrated models ALERT is "original risk >= 0.30" (activity
present) and the original 8-frame hysteresis follows each CRITICAL exit.

Per-frame inputs are what the live loop already has: the ROI list, the ROI
area fraction, the scene-change score, the hour and (learned model only)
the grey frame. Window lengths (2 s window, 1 s speed lag, hold) become
frame counts at the nominal analysis rate `fps`, as in the calibration.
risk_score keeps its after-hours bonus (+0.20, 22:00-06:00); the
calibration runs at a day hour, so at night orig-tau is more sensitive than
calibrated and ALERT is unchanged from the shipped node.

Settings files are written by risk_calibration.py (risk_model_<name>.json)
and loaded with RiskModel.load(path, fps) or `capture_stream.py
--risk-model PATH`.
"""

import collections
import json
import math

import cv2
import numpy as np

from temporal_policy import (HYSTERESIS_FRAMES, RISK_NORMAL_THRESHOLD,
                             STATE_ALERT, STATE_CRITICAL, STATE_NORMAL,
                             RiskStateMachine)

FORMAT = "risk-model-v1"
MODELS = ("original", "orig-tau", "learned")
WIN_S = 2.0                    # causal feature window
ANALYSIS_LONG = 320            # long side of the motion-analysis luma (= scene_adaptivity)
PRIO = {"high": 2, "medium": 1, "low": 0}
STATE_CODE = {STATE_NORMAL: 0, STATE_ALERT: 1, STATE_CRITICAL: 2}
MOTION_KEYS = ("bright", "hcorr", "mot", "fmean", "fp95", "fcoh", "fper", "fper_rel", "mper")
BASE_FEATS = ("npers", "nveh", "nlow", "area", "scene", "mot", "fmean", "fp95", "fcoh",
              "fper", "fper_rel", "mper", "close", "speed", "bchg")
FEATURES = tuple(f + "_mean" for f in BASE_FEATS) + tuple(f + "_max" for f in BASE_FEATS)


# ── original score (moved verbatim from capture_stream.py) ───────────────
def risk_score(rois, motion_area_frac, hour_of_day, scene_change_score=0.0):
    """
    Compute a normalized risk score [0.0, 1.0] for the current frame.

    Inputs:
      - rois             : list of ROI dicts with 'priority' field
      - motion_area_frac : fraction of frame pixels covered by ROI bounding boxes (0.0–1.0)
      - hour_of_day      : integer hour 0–23 (used for after-hours weighting)
      - scene_change_score: normalized frame-to-frame diff magnitude (0.0–1.0)

    Scoring logic:
      - Each HIGH-priority object (person) contributes 0.30
      - Each MEDIUM-priority object (vehicle) contributes 0.10
      - Each LOW-priority object contributes 0.03
      - Motion area fraction contributes up to 0.25
      - After-hours period (22:00–06:00) adds a flat 0.20 bonus
      - Scene change magnitude contributes up to 0.15
      - ROI density (count) adds up to 0.15
    """
    score = 0.0

    # Object presence
    for r in rois:
        p = r.get("priority", "low")
        if p == "high":
            score += 0.30
        elif p == "medium":
            score += 0.10
        else:
            score += 0.03

    # Motion intensity (area fraction)
    score += min(float(motion_area_frac), 1.0) * 0.25

    # After-hours bonus (10 PM – 6 AM)
    if hour_of_day < 6 or hour_of_day >= 22:
        score += 0.20

    # Scene change magnitude
    score += min(float(scene_change_score), 1.0) * 0.15

    # ROI density bonus (more objects = more suspicious)
    score += min(len(rois) * 0.04, 0.15)

    return min(score, 1.0)


def roi_box(r):
    """ROI dict -> [x1, y1, x2, y2, priority code, class] (the cache format)."""
    return [int(v) for v in r["bbox"]] + [PRIO.get(r.get("priority"), 0), int(r.get("class", -1))]


# ── motion features (moved from risk_features.extract) ───────────────────
def small_size(w, h):
    k = ANALYSIS_LONG / max(w, h)
    return (max(2, int(round(w * k / 2)) * 2), max(2, int(round(h * k / 2)) * 2))


class MotionFeatures:
    """Per analysed frame, on a 320-px luma: brightness, histogram correlation
    to the previous frame, moving-pixel fraction (|diff| > 25), DIS optical
    flow (mean, p95, coherence = |mean vector| / mean magnitude) and, over
    person ROIs, the max of mean flow, mean flow / box height and moving
    fraction. Flow is in pixels of the small luma per analysed-frame step."""

    def __init__(self):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.size = None
        self.prev_small = self.prev_hist = None

    def update(self, gray, rois):
        h, w = gray.shape
        if self.size is None:
            self.size = small_size(w, h)
        size = self.size
        small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        hist = cv2.calcHist([small], [0], None, [32], [0, 256])
        cv2.normalize(hist, hist)
        fper = fper_rel = mper = 0.0
        if self.prev_small is not None:
            hc = float(cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_CORREL))
            moving = cv2.absdiff(small, self.prev_small) > 25
            mot = float(moving.mean())
            flow = self.dis.calc(self.prev_small, small, None)
            mag = np.hypot(flow[..., 0], flow[..., 1])
            fmean = float(mag.mean())
            fp95 = float(np.percentile(mag, 95))
            mv = flow.reshape(-1, 2).mean(0)
            fcoh = float(np.hypot(mv[0], mv[1]) / (fmean + 1e-6))
            sx, sy = size[0] / w, size[1] / h
            for r in rois:
                if r.get("priority") != "high":
                    continue
                x1, y1, x2, y2 = r["bbox"]
                a0, b0 = max(0, int(x1 * sx)), max(0, int(y1 * sy))
                a1, b1 = min(size[0], int(x2 * sx) + 1), min(size[1], int(y2 * sy) + 1)
                if a1 - a0 < 2 or b1 - b0 < 2:
                    continue
                m = float(mag[b0:b1, a0:a1].mean())
                fper = max(fper, m)
                fper_rel = max(fper_rel, m / (b1 - b0))
                mper = max(mper, float(moving[b0:b1, a0:a1].mean()))
        else:
            hc, mot, fmean, fp95, fcoh = 1.0, 0.0, 0.0, 0.0, 0.0
        self.prev_small, self.prev_hist = small, hist
        return {"bright": float(small.mean()), "hcorr": hc, "mot": mot, "fmean": fmean,
                "fp95": fp95, "fcoh": fcoh, "fper": fper, "fper_rel": fper_rel, "mper": mper}


# ── window features (online; the calibration uses this same class) ───────
class FeatureState:
    """Causal features of one stream, one frame at a time.

    Per frame: person / vehicle / other ROI counts, ROI area, scene change,
    the motion features, person proximity `close` (> 0 when two persons are
    within 2 body heights), person `speed` (body heights per second over a
    1 s lag, capped at 3) and brightness change `bchg` (vs the mean of the
    previous 2 s). Returned: mean and max of each over the last 2 s,
    log1p-compressed, in FEATURES order. History starts empty, like a camera
    that just started."""

    def __init__(self, fps):
        self.w = max(1, int(round(WIN_S * fps)))
        self.lag = max(1, int(round(fps)))
        self.rows = collections.deque(maxlen=self.w)
        self.cens = collections.deque(maxlen=self.lag + 1)
        self.brights = collections.deque(maxlen=self.w)

    def update(self, boxes, area, scene, motion):
        """boxes: roi_box() lists; motion: MotionFeatures.update() values."""
        ps = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(1, b[3] - b[1])]
                       for b in boxes if b[4] == 2]).reshape(-1, 3)
        close = 0.0
        if len(ps) >= 2:
            d = np.hypot(ps[:, None, 0] - ps[None, :, 0], ps[:, None, 1] - ps[None, :, 1])
            d = d / (0.5 * (ps[:, None, 2] + ps[None, :, 2]))
            np.fill_diagonal(d, np.inf)
            close = max(0.0, 2.0 - float(d.min()))
        speed = 0.0
        self.cens.append(ps)
        if len(self.cens) == self.lag + 1:
            cur, old = self.cens[-1], self.cens[0]
            if len(cur) and len(old):
                d = np.hypot(cur[:, None, 0] - old[None, :, 0], cur[:, None, 1] - old[None, :, 1])
                speed = min(3.0, float((d.min(1) / cur[:, 2]).max()))
        # fsum: exactly rounded whatever the input type, so the node (Python
        # floats) and the calibration (numpy scalars) get identical values
        b = float(motion["bright"])
        bchg = abs(b - math.fsum(self.brights) / len(self.brights)) if self.brights else 0.0
        self.brights.append(b)
        self.rows.append((len(ps), sum(1 for x in boxes if x[4] == 1),
                          sum(1 for x in boxes if x[4] == 0), float(area), float(scene),
                          *(float(motion[k]) for k in ("mot", "fmean", "fp95", "fcoh",
                                                       "fper", "fper_rel", "mper")),
                          close, speed, bchg))
        r = np.asarray(self.rows, dtype=float)
        return np.log1p(np.clip(np.concatenate([r.mean(0), r.max(0)]), 0, None))


class Logistic:
    """Standardised logistic regression exported by the calibration."""

    def __init__(self, p):
        if tuple(p["features"]) != FEATURES:
            raise ValueError("risk model features differ from risk_model.FEATURES "
                             "(model trained on another feature definition)")
        self.mean = np.asarray(p["mean"], dtype=float)
        self.scale = np.asarray(p["scale"], dtype=float)
        self.coef = np.asarray(p["coef"], dtype=float)
        self.intercept = float(p["intercept"])

    def __call__(self, x):
        z = float(np.dot((x - self.mean) / self.scale, self.coef)) + self.intercept
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)


# ── state machines ───────────────────────────────────────────────────────
def hold_frames(hold_s, fps):
    return max(1, int(round(hold_s * fps)))


class CalibratedStateMachine:
    """CRITICAL when score >= tau for `debounce` consecutive frames, held
    until the score has been below tau for `hold` frames; then ALERT with
    the original hysteresis. Outside CRITICAL: ALERT while `alert` (original
    risk >= 0.30), else the hysteresis count-down, else NORMAL."""

    def __init__(self, tau, hold, debounce, hysteresis=HYSTERESIS_FRAMES):
        self.tau, self.hold_f = float(tau), max(1, int(hold))
        self.debounce, self.hyst_f = max(1, int(debounce)), int(hysteresis)
        self.state = STATE_NORMAL
        self.hyst = self.above = self.hold = 0

    def step(self, score, alert):
        prev = self.state
        hi = score >= self.tau
        self.above = self.above + 1 if hi else 0
        if self.state == STATE_CRITICAL:
            self.hold = self.hold_f if hi else self.hold - 1
            if self.hold <= 0:
                self.state, self.hyst = STATE_ALERT, self.hyst_f
        elif self.above >= self.debounce:
            self.state, self.hold = STATE_CRITICAL, self.hold_f
        if self.state != STATE_CRITICAL:
            if alert:
                self.state = STATE_ALERT
            elif self.hyst > 0:
                self.hyst -= 1
            else:
                self.state = STATE_NORMAL
        return self.state, prev


def replay(score, alert, fps, tau, hold_s, debounce):
    """States (0/1/2) of the calibrated machine over a score sequence."""
    sm = CalibratedStateMachine(tau, hold_frames(hold_s, fps), debounce)
    out = np.empty(len(score), np.int8)
    for j, (s, a) in enumerate(zip(np.asarray(score, float).tolist(), np.asarray(alert).tolist())):
        out[j] = STATE_CODE[sm.step(s, a)[0]]
    return out


def replay_original(risk):
    """States (0/1/2) of the shipped RiskStateMachine over a risk sequence."""
    sm = RiskStateMachine()
    out = np.empty(len(risk), np.int8)
    for j, r in enumerate(np.asarray(risk, float).tolist()):
        out[j] = STATE_CODE[sm.step(r)[0]]
    return out


# ── settings ─────────────────────────────────────────────────────────────
def make_settings(name, tau, hold_s, debounce, fps, logistic=None, source=None):
    if name not in ("orig-tau", "learned"):
        raise ValueError(f"no settings for model {name!r}")
    s = {"format": FORMAT, "model": name, "tau": float(tau), "hold_s": float(hold_s),
         "debounce": int(debounce), "fps": float(fps),
         "alert_threshold": RISK_NORMAL_THRESHOLD, "hysteresis_frames": HYSTERESIS_FRAMES}
    if name == "learned":
        s["win_s"] = WIN_S
        s["logistic"] = logistic
    if source:
        s["source"] = source
    return s


def load_settings(path):
    """Read and check a settings file; None or "" -> None (original model)."""
    if not path:
        return None
    with open(path) as f:
        s = json.load(f)
    check_settings(s)
    return s


def check_settings(s):
    if s.get("model", "original") == "original":
        return
    if s.get("format") != FORMAT:
        raise ValueError(f"risk model settings: format {s.get('format')!r}, expected {FORMAT!r}")
    if s["model"] not in MODELS:
        raise ValueError(f"unknown risk model {s['model']!r}")
    if (s.get("alert_threshold") != RISK_NORMAL_THRESHOLD
            or s.get("hysteresis_frames") != HYSTERESIS_FRAMES):
        raise ValueError("risk model settings: ALERT threshold / hysteresis differ from "
                         "temporal_policy (calibrated against another state machine)")
    if s["model"] == "learned":
        if abs(float(s.get("win_s", -1)) - WIN_S) > 1e-9:
            raise ValueError(f"risk model settings: feature window {s.get('win_s')} s, "
                             f"this node computes {WIN_S} s")
        Logistic(s["logistic"])          # feature list check


class RiskModel:
    """Score and state of one camera stream, one analysed frame at a time.

    step() returns (state, previous state) like RiskStateMachine.step and
    leaves the original risk in .risk and the CRITICAL score in .score
    (= risk for original / orig-tau); for the learned model also the frame's
    motion features in .motion and its window features in .x."""

    def __init__(self, settings=None, fps=15.0):
        s = dict(settings) if settings else {"model": "original"}
        check_settings(s)
        self.settings, self.name, self.fps = s, s.get("model", "original"), float(fps)
        self.risk = self.score = 0.0
        self.state = STATE_NORMAL
        self.motion = self.x = None
        self._lr = self._motion = self._feats = None
        if self.name == "original":
            self._sm = RiskStateMachine()
            return
        self._sm = CalibratedStateMachine(s["tau"], hold_frames(s["hold_s"], self.fps),
                                          s["debounce"])
        if self.name == "learned":
            # flow and motion features are per analysed-frame step, so the
            # loop must run at the rate the model was calibrated at
            cal_fps = float(s.get("fps") or self.fps)
            if abs(self.fps - cal_fps) > 0.1 * cal_fps:
                raise ValueError(f"learned risk model calibrated at {cal_fps:g} fps, "
                                 f"analysis loop runs at {self.fps:g} fps")
            self._lr = Logistic(s["logistic"])
            self._motion = MotionFeatures()
            self._feats = FeatureState(self.fps)

    @classmethod
    def load(cls, path=None, fps=15.0):
        return cls(load_settings(path), fps)

    def describe(self):
        if self.name == "original":
            return "original (risk_score + RiskStateMachine)"
        s = self.settings
        return (f"{self.name} tau={s['tau']:.4g} hold={s['hold_s']:g}s debounce={s['debounce']} "
                f"(calibrated at {s.get('fps', 0):g} fps)")

    def step(self, rois, area, hour, scene, gray=None, extra_risk=0.0):
        """extra_risk: a non-negative term added to the original risk before
        its 1.0 cap (camera_manager's audio term). It feeds ALERT and the
        original / orig-tau score; the learned score is video-only."""
        risk = risk_score(rois, area, hour, scene)
        if extra_risk:
            risk = min(risk + extra_risk, 1.0)
        if self._lr is not None:
            if gray is None:
                raise ValueError("the learned risk model needs the grey frame")
            self.motion = self._motion.update(gray, rois)
            self.x = self._feats.update([roi_box(r) for r in rois], area, scene, self.motion)
            score = self._lr(self.x)
        else:
            score = risk
        if self.name == "original":
            state, prev = self._sm.step(risk)
        else:
            state, prev = self._sm.step(score, risk >= RISK_NORMAL_THRESHOLD)
        self.risk, self.score, self.state = risk, score, state
        return state, prev
