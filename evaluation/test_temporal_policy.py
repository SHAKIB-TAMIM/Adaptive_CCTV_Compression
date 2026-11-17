#!/usr/bin/env python3
"""Unit tests for edge-node/temporal_policy.py (W3, tasks 2.11-2.12).

Run: python3 -m pytest evaluation/test_temporal_policy.py -q
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "edge-node"))

import temporal_policy as tp  # noqa: E402


def _legacy_step(state, hyst, risk):
    """The pre-refactor inline transition block of capture_stream.main."""
    if risk >= 0.65:
        state, hyst = "critical", 8
    elif risk >= 0.30:
        if state == "critical":
            if risk < 0.50:
                state, hyst = "alert", 8
        else:
            state = "alert"
    else:
        if state == "critical":
            state, hyst = "alert", 8
        elif hyst > 0:
            hyst -= 1
        else:
            state = "normal"
    return state, hyst


def test_state_machine_matches_legacy_inline_logic():
    rng = random.Random(0)
    for _ in range(200):
        sm = tp.RiskStateMachine()
        state, hyst = "normal", 0
        for _ in range(300):
            r = rng.choice([rng.random(), rng.uniform(0.25, 0.7), 0.0, 1.0, 0.3, 0.5, 0.65])
            got, _ = sm.step(r)
            state, hyst = _legacy_step(state, hyst, r)
            assert got == state and sm.hysteresis == hyst


def test_state_output_fps_bands():
    for native in (12, 15, 20, 24, 25, 30, 50, 60):
        n = tp.state_output_fps(native, tp.STATE_NORMAL)
        a = tp.state_output_fps(native, tp.STATE_ALERT)
        c = tp.state_output_fps(native, tp.STATE_CRITICAL)
        assert 1.0 <= n <= 5.0, (native, n)
        assert 10.0 <= a <= 15.0 or a == native, (native, a)
        assert c == native


def test_strides_examples():
    assert tp.state_stride(30, tp.STATE_NORMAL) == 15
    assert tp.state_stride(30, tp.STATE_ALERT) == 3
    assert tp.state_stride(30, tp.STATE_CRITICAL) == 1
    assert tp.state_stride(15, tp.STATE_ALERT) == 1
    assert tp.state_gop(30, tp.STATE_NORMAL) == 20     # 10 s at 2 fps


def test_decimator_keeps_first_frame_of_each_state_and_ratio():
    d = tp.StateFrameDecimator(30)
    seq = ["normal"] * 300 + ["critical"] * 30 + ["alert"] * 30 + ["normal"] * 31
    kept = [d.keep(s) for s in seq]
    assert kept[0] and kept[300] and kept[330] and kept[360]
    assert sum(kept[:300]) == 20          # 2 fps for 10 s
    assert sum(kept[300:330]) == 30       # critical = every frame
    assert sum(kept[330:360]) == 10       # alert 10 fps for 1 s
    assert sum(kept[360:]) == 3           # frames 0, 15, 30


def test_time_window_buffer_bounded_by_time():
    b = tp.TimeWindowBuffer(15, max_frames=10 ** 6)
    for i in range(30 * 60):
        b.append(i / 30, i)
    assert b.span() <= 15.0 + 1e-9
    assert len(b) == 15 * 30 + 1


def test_buffer_integrity_detects_gaps_and_short_coverage():
    full = [i / 30 for i in range(451)]
    assert tp.buffer_integrity(full, 30, 15, 100)["ok"]
    gappy = full[::2]
    assert not tp.buffer_integrity(gappy, 30, 15, 100)["ok"]
    short = full[:150]
    assert not tp.buffer_integrity(short, 30, 15, 100)["ok"]
    assert tp.buffer_integrity(short, 30, 15, 5)["ok"]   # clip only 5 s old


if __name__ == "__main__":   # works with or without pytest installed
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                failed += 1
                print("FAIL", name, e)
    sys.exit(1 if failed else 0)
