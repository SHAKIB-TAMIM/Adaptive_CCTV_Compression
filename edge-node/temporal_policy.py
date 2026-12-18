#!/usr/bin/env python3
"""
Risk-state TEMPORAL adaptation (W3, tasks 2.11-2.12).

Design: analysis is decoupled from storage.
  * Capture, detection, risk scoring and the pre-event buffer always run at
    the native (loop) frame rate - the state machine never sees fewer frames
    because the scene is quiet, so frame-rate reduction cannot by itself
    delay or miss a CRITICAL transition.
  * Only the STORED/STREAMED video is decimated per state:
        NORMAL   ~1-5 fps   (default target 2 fps)
        ALERT    10-15 fps  (default target 10 fps)
        CRITICAL native fps (no decimation) + full resolution
    Decimation is an integer stride (keep every k-th frame) so the encoder
    can be told the exact output rate (native / k) and timestamps stay exact.
  * Event evidence comes from the full-rate pre-event buffer (time-based,
    PRE_EVENT_SECONDS) plus a time-based post-event window - both untouched
    by the storage decimation ("pre/post event buffer unchanged").

Also hosts RiskStateMachine, the NORMAL/ALERT/CRITICAL transition logic
lifted verbatim from capture_stream.main so the live node and the offline
recall simulator (evaluation/w3_event_recall.py) run the same code.
"""

import collections
import math
import time

STATE_NORMAL = "normal"
STATE_ALERT = "alert"
STATE_CRITICAL = "critical"

RISK_NORMAL_THRESHOLD = 0.30         # below => NORMAL
RISK_ALERT_THRESHOLD = 0.65          # above => CRITICAL
RISK_CRITICAL_EXIT_THRESHOLD = 0.50  # below exits CRITICAL (hysteresis)
HYSTERESIS_FRAMES = 8

# Storage frame-rate targets per state (fps). None = native.
STATE_FPS = {STATE_NORMAL: 2.0, STATE_ALERT: 10.0, STATE_CRITICAL: None}
# GOP length per state, in SECONDS of output video (NORMAL = ~10 s
# background refresh, W2 task 2.8).
STATE_GOP_SECONDS = {STATE_NORMAL: 10.0, STATE_ALERT: 2.0, STATE_CRITICAL: 0.67}
# Stored width per state (W3/2.6); height follows the source aspect and the
# source is never upscaled (None = native: CRITICAL keeps full resolution).
STATE_WIDTH = {STATE_NORMAL: 640, STATE_ALERT: 854, STATE_CRITICAL: None}

_RANK = {STATE_NORMAL: 0, STATE_ALERT: 1, STATE_CRITICAL: 2}

# How a node stores the states.
#   v1  every result before 2026-12-17: the tables above; a file per GOP with
#       region offsets (roi_recorder); CRITICAL stored twice, as part of the
#       stored stream and as an event clip.
#   v2  one quality everywhere and still areas held (still_hold, hold_recorder),
#       key frames every 20 s, and an event is stored once: while an event clip
#       is open the stored stream pauses and refers to it. So the stream has no
#       CRITICAL size of its own; if a clip fails, the event is stored like
#       ALERT. After ALERT the stream keeps the ALERT size for linger_s: each
#       change of size costs a key frame.
POLICIES = {
    "v1": {"state_fps": STATE_FPS, "gop_s": STATE_GOP_SECONDS, "width": STATE_WIDTH,
           "linger_s": 0.0, "recorder": "regions", "archive_crf": 18},
    "v2": {"state_fps": {STATE_NORMAL: 2.0, STATE_ALERT: None, STATE_CRITICAL: None},
           "gop_s": {STATE_NORMAL: 20.0, STATE_ALERT: 20.0, STATE_CRITICAL: 20.0},
           "width": {STATE_NORMAL: 640, STATE_ALERT: 854, STATE_CRITICAL: 854},
           "linger_s": 10.0, "recorder": "hold", "archive_crf": 23},
}
DEFAULT_POLICY = "v2"


class RiskStateMachine:
    """NORMAL/ALERT/CRITICAL with hysteresis (verbatim from capture_stream)."""

    def __init__(self):
        self.state = STATE_NORMAL
        self.hysteresis = 0

    def step(self, risk):
        prev = self.state
        s = self.state
        if risk >= RISK_ALERT_THRESHOLD:
            s = STATE_CRITICAL
            self.hysteresis = HYSTERESIS_FRAMES
        elif risk >= RISK_NORMAL_THRESHOLD:
            if s == STATE_CRITICAL:
                if risk < RISK_CRITICAL_EXIT_THRESHOLD:
                    s = STATE_ALERT
                    self.hysteresis = HYSTERESIS_FRAMES
            else:
                s = STATE_ALERT
        else:
            if s == STATE_CRITICAL:
                s = STATE_ALERT
                self.hysteresis = HYSTERESIS_FRAMES
            elif self.hysteresis > 0:
                self.hysteresis -= 1
            else:
                s = STATE_NORMAL
        self.state = s
        return s, prev


def state_stride(native_fps, state, state_fps=None):
    """Integer keep-every-k stride for a state. floor() so the effective
    rate never falls below the target (15 fps native, ALERT 10 -> k=1)."""
    target = (state_fps or STATE_FPS).get(state)
    if not target or target >= native_fps:
        return 1
    return max(1, int(math.floor(native_fps / target)))


def state_size(state, src_w, src_h, state_width=None):
    """Stored frame size for a state: STATE_WIDTH wide (even height, source
    aspect), or the source size when that is not smaller."""
    tw = (state_width or STATE_WIDTH).get(state)
    if not tw or tw >= src_w:
        return src_w, src_h
    return tw, int(round(src_h * tw / src_w / 2)) * 2


def state_output_fps(native_fps, state, state_fps=None):
    return native_fps / state_stride(native_fps, state, state_fps)


def state_gop(native_fps, state, state_fps=None, gop_s=None):
    fps = state_output_fps(native_fps, state, state_fps)
    return max(1, int(round((gop_s or STATE_GOP_SECONDS)[state] * fps)))


class StorageState:
    """The state the stored stream follows: the highest one of the last
    linger_s, so it goes up at once and comes down late."""

    def __init__(self, linger_s=0.0):
        self.linger_s = float(linger_s)
        self._seen = {}

    def step(self, state, t):
        self._seen[state] = t
        return max((s for s, u in self._seen.items() if t - u <= self.linger_s), key=_RANK.get)


class StateFrameDecimator:
    """Decides which analysed frames go to storage under the current state.

    The phase counter restarts on every state change and the first frame
    after any change is always kept, so an upgrade to ALERT/CRITICAL is
    stored from its first frame.
    """

    def __init__(self, native_fps, state_fps=None):
        self.native_fps = float(native_fps)
        self.state_fps = state_fps or STATE_FPS
        self._state = None
        self._phase = 0

    def restart(self):
        """The next frame is the first one of its state: kept."""
        self._state = None

    def keep(self, state):
        if state != self._state:
            self._state = state
            self._phase = 0
        k = state_stride(self.native_fps, state, self.state_fps)
        keep = (self._phase % k) == 0
        self._phase += 1
        return keep


class LoopPacer:
    """Holds a live node's analysis loop at `fps` on average.

    Frames do not cost the same: the detector runs on every third one. Each
    frame is due one period after the previous one was DUE, not after it was
    finished, so the overrun of a detection frame is made up on the next two.
    (Until 2026-12-16 the nodes slept the rest of each frame's own period and
    lost every overrun: a 720p camera that could be analysed at 19.8 fps ran at
    12.2.) More than max_lag_s behind, the schedule restarts from now, so a
    stall is not followed by a burst.
    """

    def __init__(self, fps, max_lag_s=1.0, clock=time.monotonic, sleep=time.sleep):
        self.period, self.max_lag_s = 1.0 / fps, max_lag_s
        self._clock, self._sleep = clock, sleep
        self._due = clock()

    def wait(self):
        """Once per frame, at the end of the loop."""
        self._due += self.period
        now = self._clock()
        if now < self._due:
            self._sleep(self._due - now)
        elif now - self._due > self.max_lag_s:
            self._due = now


class TimeWindowBuffer:
    """Rolling pre-event buffer bounded by TIME (seconds) instead of a frame
    count, so its coverage does not depend on the loop rate. A frame cap
    guards memory if timestamps stall."""

    def __init__(self, seconds, max_frames):
        self.seconds = float(seconds)
        self._q = collections.deque(maxlen=int(max_frames))

    def append(self, t, item):
        self._q.append((t, item))
        while self._q and t - self._q[0][0] > self.seconds:
            self._q.popleft()

    def __len__(self):
        return len(self._q)

    def __iter__(self):
        return (item for _, item in self._q)

    def timestamps(self):
        return [t for t, _ in self._q]

    def span(self):
        return (self._q[-1][0] - self._q[0][0]) if len(self._q) > 1 else 0.0


def buffer_integrity(timestamps, native_fps, want_seconds, available_seconds):
    """Check an event archive's frame timestamps: full-rate (no gap larger
    than 1.5 native frame periods) and covering min(want, available) s."""
    if not timestamps:
        return {"ok": want_seconds <= 0 or available_seconds <= 0,
                "frames": 0, "span_s": 0.0, "max_gap_s": None}
    gaps = [b - a for a, b in zip(timestamps, timestamps[1:])]
    max_gap = max(gaps) if gaps else 0.0
    span = timestamps[-1] - timestamps[0]
    need = min(want_seconds, available_seconds) - 1.5 / native_fps
    ok = max_gap <= 1.5 / native_fps + 1e-9 and span >= need - 1e-9
    return {"ok": bool(ok), "frames": len(timestamps), "span_s": round(span, 3),
            "max_gap_s": round(max_gap, 4)}
