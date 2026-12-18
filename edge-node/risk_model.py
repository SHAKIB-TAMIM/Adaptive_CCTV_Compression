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

Alarm rule, version 2 (settings format risk-model-v2, 2026-12-17). The learned
score is unchanged; three things were wrong with comparing it to one fixed
threshold, and each has its own optional entry in the settings:
  gate      CRITICAL needs a detected person or vehicle within the last 2 s.
            Wind in trees moves pixels, and moving pixels alone could alarm.
  standout  the threshold follows the camera: what counts is whether a moment
            stands out from this camera's own last hour. One threshold for all
            cameras fired 143 times an hour on a busy walkway, and the value
            that kept a gym quiet missed a third of the incidents.
  hold_s    10 s, the length of the post-event window: shorter gaps only split
            one event into several.
Parameters were chosen on the calibration half of UCF-Crime and two MEVA
cameras (claims C101); version 1 files run exactly as before.

ALERT has one more cause in both versions when the node passes `moving`
(motion_regions): something travels through the picture that no detection
covers, as about half of the vehicles at night.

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
import os

import cv2
import numpy as np

from temporal_policy import (HYSTERESIS_FRAMES, RISK_ALERT_THRESHOLD,
                             RISK_NORMAL_THRESHOLD, STATE_ALERT, STATE_CRITICAL,
                             STATE_NORMAL, RiskStateMachine)

FORMAT = "risk-model-v1"
FORMAT_V2 = "risk-model-v2"    # + gate, standout (learned model only)
MODELS = ("original", "orig-tau", "learned")
WIN_S = 2.0                    # causal feature window
ANALYSIS_LONG = 320            # long side of the motion-analysis luma (= scene_adaptivity)
PRIO = {"high": 2, "medium": 1, "low": 0}
STATE_CODE = {STATE_NORMAL: 0, STATE_ALERT: 1, STATE_CRITICAL: 2}
MOTION_KEYS = ("bright", "hcorr", "mot", "fmean", "fp95", "fcoh", "fper", "fper_rel", "mper")
BASE_FEATS = ("npers", "nveh", "nlow", "area", "scene", "mot", "fmean", "fp95", "fcoh",
              "fper", "fper_rel", "mper", "close", "speed", "bchg")
FEATURES = tuple(f + "_mean" for f in BASE_FEATS) + tuple(f + "_max" for f in BASE_FEATS)
# what must have been detected within the feature window for a CRITICAL state
GATES = {"person/vehicle": (FEATURES.index("npers_max"), FEATURES.index("nveh_max")),
         "person": (FEATURES.index("npers_max"),)}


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

    def update(self, gray, rois, small=None):
        """small: the 320-px luma of `gray` if the caller has it already."""
        h, w = gray.shape
        if self.size is None:
            self.size = small_size(w, h)
        size = self.size
        if small is None:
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


class Standout:
    """The CRITICAL threshold of one camera, following that camera.

    Time is cut into blocks; each block keeps the highest score seen in it.
    The threshold is the `alarms_per_hour`-th highest block of the last
    `window_s`, so about that many moments an hour can pass it, and never below
    `floor` (a quiet camera does not have to fill its budget). While the history
    is shorter than the window the rank shrinks with it, and before `min_s` of
    history the floor alone applies. A block is compared with the blocks before
    it, never with itself: an incident cannot raise the bar it has to pass."""

    def __init__(self, floor, fps, alarms_per_hour=6, window_s=3600.0, block_s=30.0, min_s=600.0):
        self.floor, self.n = float(floor), max(1, int(round(block_s * fps)))
        self.full = max(1, int(round(window_s / block_s)))
        self.rank = float(alarms_per_hour) * window_s / 3600.0
        self.min_blocks = max(1, int(round(min_s / block_s)))
        self.blocks = collections.deque(maxlen=self.full)
        self.threshold = self.floor
        self._i, self._peak = 0, 0.0

    def update(self, score):
        """The threshold for this frame; then the frame joins its block."""
        thr = self.threshold
        self._peak = max(self._peak, float(score))
        self._i += 1
        if self._i >= self.n:
            self.blocks.append(self._peak)
            self._i, self._peak = 0, 0.0
            if len(self.blocks) >= self.min_blocks:
                k = max(1, int(round(self.rank * len(self.blocks) / self.full)))
                self.threshold = max(self.floor, sorted(self.blocks, reverse=True)[k - 1])
        return thr


class AlarmRule:
    """From a frame's score to a state, for the calibrated models: the object
    gate and the camera's threshold (version 2), then the state machine. The
    live node and every offline replay run this class."""

    def __init__(self, settings, fps):
        s = settings
        self.tau, self.threshold, self.gate_open = float(s["tau"]), float(s["tau"]), True
        self.gate = GATES[s["gate"]] if s.get("gate") else None
        self.standout = Standout(s["tau"], fps, **s["standout"]) if s.get("standout") else None
        self.sm = CalibratedStateMachine(s["tau"], hold_frames(s["hold_s"], fps), s["debounce"])

    def step(self, score, alert, x=None):
        """x: the frame's window features (FEATURES order), needed by the gate."""
        if self.gate is not None:
            self.gate_open = any(x[i] > 0 for i in self.gate)
            score = score if self.gate_open else 0.0
        if self.standout is not None:
            self.threshold = self.standout.update(score)
            score = score if score >= self.threshold else 0.0
        return self.sm.step(score, alert)


def replay_rule(score, alert, X, rule):
    """States (0/1/2) over a score sequence. `rule` keeps its state: pass the
    same object again for the next clip of the same camera."""
    out = np.empty(len(score), np.int8)
    for j, (s, a) in enumerate(zip(np.asarray(score, float).tolist(), np.asarray(alert).tolist())):
        out[j] = STATE_CODE[rule.step(s, a, None if X is None else X[j])[0]]
    return out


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
def make_settings(name, tau, hold_s, debounce, fps, logistic=None, source=None,
                  gate=None, standout=None):
    """gate / standout (version 2, learned model only): see the module text.
    With standout, tau is the floor of the threshold."""
    if name not in ("orig-tau", "learned"):
        raise ValueError(f"no settings for model {name!r}")
    s = {"format": FORMAT_V2 if gate or standout else FORMAT,
         "model": name, "tau": float(tau), "hold_s": float(hold_s),
         "debounce": int(debounce), "fps": float(fps),
         "alert_threshold": RISK_NORMAL_THRESHOLD, "hysteresis_frames": HYSTERESIS_FRAMES}
    if name == "learned":
        s["win_s"] = WIN_S
        s["logistic"] = logistic
    if gate:
        s["gate"] = gate
    if standout:
        s["standout"] = dict(standout)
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


# the alarm rule a node runs when no settings file is named, per recording policy
DEFAULT_RULE = {"v2": os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs",
                                   "alarm_rule_v2.json")}


def settings_for(path, policy, fps):
    """Rule settings of a node: the named file, "original" = the hand-set rule,
    nothing named = the policy's own rule. That one was trained at 15 fps, so a
    camera at another rate gets the hand-set rule (and says so)."""
    if path:
        return None if path == "original" else load_settings(path)
    s = load_settings(DEFAULT_RULE.get(policy))
    if s and abs(float(fps) - s["fps"]) > 0.1 * s["fps"]:
        print(f"[risk-model] {s['model']} rule needs {s['fps']:g} fps, this camera runs at {fps:g}: hand-set rule")
        return None
    return s


def check_settings(s):
    if s.get("model", "original") == "original":
        return
    if s.get("format") not in (FORMAT, FORMAT_V2):
        raise ValueError(f"risk model settings: format {s.get('format')!r}, expected {FORMAT!r} or {FORMAT_V2!r}")
    if s["model"] not in MODELS:
        raise ValueError(f"unknown risk model {s['model']!r}")
    v2 = {k: s[k] for k in ("gate", "standout") if s.get(k)}
    if v2 and (s["format"] != FORMAT_V2 or s["model"] != "learned"):
        raise ValueError(f"risk model settings: {sorted(v2)} need format {FORMAT_V2!r} and the learned model")
    if s.get("gate") and s["gate"] not in GATES:
        raise ValueError(f"risk model settings: unknown gate {s['gate']!r}, expected one of {sorted(GATES)}")
    if s.get("standout"):
        Standout(s["tau"], 15.0, **s["standout"])        # parameter name check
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
        self._sm = AlarmRule(s, self.fps)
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

    @property
    def threshold(self):
        """What the score is compared with now (follows the camera in version 2)."""
        return RISK_ALERT_THRESHOLD if self.name == "original" else self._sm.threshold

    @property
    def alarm_score(self):
        """The number that decides about CRITICAL against `threshold`, for display:
        the score, 0 while the gate sees no person or vehicle."""
        return self.score if self.name == "original" or self._sm.gate_open else 0.0

    def describe(self):
        if self.name == "original":
            return "original (risk_score + RiskStateMachine)"
        s = self.settings
        extra = f"gate={s['gate']} " if s.get("gate") else ""
        if s.get("standout"):
            extra += f"budget={s['standout'].get('alarms_per_hour', 6):g} alarms/h "
        return (f"{self.name} tau={s['tau']:.4g} hold={s['hold_s']:g}s debounce={s['debounce']} {extra}"
                f"(calibrated at {s.get('fps', 0):g} fps)")

    def step(self, rois, area, hour, scene, gray=None, extra_risk=0.0, moving=False, small=None):
        """extra_risk: a non-negative term added to the original risk before
        its 1.0 cap (camera_manager's audio term). It feeds ALERT and the
        original / orig-tau score; the learned score is video-only.
        moving: an object travels through the picture that no detection covers
        (motion_regions): at least ALERT, never CRITICAL.
        small: the 320-px luma, if the caller has it already."""
        risk = risk_score(rois, area, hour, scene)
        if extra_risk:
            risk = min(risk + extra_risk, 1.0)
        if self._lr is not None:
            if gray is None:
                raise ValueError("the learned risk model needs the grey frame")
            self.motion = self._motion.update(gray, rois, small)
            self.x = self._feats.update([roi_box(r) for r in rois], area, scene, self.motion)
            score = self._lr(self.x)
        else:
            score = risk
        if self.name == "original":
            # `moving` lifts the state to ALERT by lifting the risk to its threshold
            state, prev = self._sm.step(max(risk, RISK_NORMAL_THRESHOLD) if moving else risk)
        else:
            state, prev = self._sm.step(score, risk >= RISK_NORMAL_THRESHOLD or bool(moving), self.x)
        self.risk, self.score, self.state = risk, score, state
        return state, prev
