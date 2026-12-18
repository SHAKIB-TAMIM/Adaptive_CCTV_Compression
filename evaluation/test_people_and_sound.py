#!/usr/bin/env python3
"""
Tests for the parts of the node around the recording: person numbers (person_tracker),
camera control (ptz_controller) and sounds (audio_monitor, yamnet_classifier).

Usage: python3 evaluation/test_people_and_sound.py
"""
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "edge-node"), str(ROOT / "evaluation")]
import ptz_controller                                                      # noqa: E402
from person_tracker import PersonTracker, number_people                    # noqa: E402
from ptz_controller import FOV_SPACE, GENERIC_SPACE, PtzController         # noqa: E402


# ── person numbers ───────────────────────────────────────────────────────
def test_two_people_cross_and_keep_their_numbers():
    tr, got = PersonTracker(), []
    for k in range(40):                                  # 5 pictures per second, 8 s
        t = k / 5
        a, b = [100 + 40 * t, 100, 140 + 40 * t, 200], [420 - 40 * t, 105, 460 - 40 * t, 205]
        people = [a] if 18 <= k < 23 else ([b, a] if k % 2 else [a, b])      # b is hidden for 1 s
        n = tr.update(people, t)
        got.append({"a": n[people.index(a)], "b": n[people.index(b)] if b in people else None})
    assert got[0] == {"a": None, "b": None}              # no number on the first sighting
    assert len({g["a"] for g in got[1:]}) == 1 and len({g["b"] for g in got[1:] if g["b"]}) == 1
    assert got[-1]["a"] != got[-1]["b"]


def test_no_number_stands_on_two_people():
    import numpy as np
    rng, tr = np.random.default_rng(0), PersonTracker()
    at = rng.uniform([0, 0], [1800, 900], (30, 2))
    for k in range(60):
        at += rng.normal(0, 12, at.shape)
        here = at[rng.random(30) < 0.8]                  # a fifth of the people is missed
        n = [v for v in tr.update(np.hstack([here, here + [40, 100]]), k / 5) if v]
        assert len(n) == len(set(n))
    tr.update([], 12.0), tr.update([[0, 0, 5, 5]], 5.0)   # nobody; the clock set back
    assert len(tr.box) == 1


def test_the_number_goes_to_the_box_of_the_person():
    tr = PersonTracker()
    person = {"bbox": [100, 100, 140, 200], "priority": "high", "class": 0}
    car = {"bbox": [300, 100, 400, 180], "priority": "medium", "class": 2}
    rois = [{"bbox": [98, 98, 141, 199], "priority": "high", "ttl": 9}, {"bbox": [300, 100, 400, 180], "priority": "medium"},
            {"bbox": [600, 100, 640, 200], "priority": "high", "track_id": 7}]          # somebody who has left
    for t in (0.0, 0.2):
        number_people(rois, [person, car], tr, t)
    assert [r.get("track_id") for r in rois] == [1, None, None]


# ── camera control ───────────────────────────────────────────────────────
class FakeOnvif:
    def __init__(self):
        self.sent = []

    def create_type(self, name):
        return type(name, (), {})()

    def RelativeMove(self, r):
        self.sent.append(r.Translation["PanTilt"])


def _controller(space=FOV_SPACE, **config):
    now = [0.0]
    c = PtzController(dict(config), clock=lambda: now[0])      # no protocol: nothing is contacted
    c.protocol, c._ptz, c._space = "onvif", FakeOnvif(), space
    return c, now


def _sent(c, n):
    for _ in range(100):
        if len(c._ptz.sent) >= n:
            break
        time.sleep(0.01)
    return c._ptz.sent


def test_the_edge_of_the_picture_is_half_a_picture_away():
    c, _ = _controller()
    assert c.offset([1900, 0, 1940, 0], 1920, 1080) == (1.0, 1.0)          # upper right corner
    c.look_at(1.0, 0.0)
    assert _sent(c, 1) == [{"x": 1.0, "y": 1.0, "space": FOV_SPACE}]
    g, _ = _controller(GENERIC_SPACE, half_picture=[0.17, 0.2])            # not the whole turning range
    g.look_at(1.0, 1.0)
    assert _sent(g, 1) == [{"x": 0.17, "y": -0.2, "space": GENERIC_SPACE}]
    c2, _ = _controller()
    assert c2.look_at(0.5, 0.5) is None and c2.look_at(0.7, 0.4) is None   # in the middle: no turn


def test_one_turn_at_a_time_and_one_person():
    c, now = _controller()
    far, near = (4, [1800, 500, 1840, 600]), (9, [20, 300, 220, 900])
    pan, tilt = c.follow([far, near], 1920, 1080)                          # the nearest person first
    assert pan < -0.8 and c._who == 9
    assert c.follow([far, near], 1920, 1080) is None                       # the turn is still on
    now[0] = 1.1
    assert c.follow([far, (9, [900, 300, 1100, 900])], 1920, 1080) is None and c._who == 9
    now[0] = 2.0
    assert c.follow([far], 1920, 1080) is None                             # hidden: wait for 9
    now[0] = 6.0
    assert c.follow([far], 1920, 1080)[0] > 0.8 and c._who == 4            # gone: the next one
    assert len(_sent(c, 2)) == 2


def test_a_moving_person_is_met_where_the_turn_ends():
    c, now = _controller()
    turn = None
    for k in range(40):
        now[0] = k / 5
        x = 960 + 250 * now[0]
        turn = c.follow([(1, [x - 20, 490, x + 20, 590])], 1920, 1080)
        if turn:
            break
    assert (x - 960) / 960 < 0.6 < turn[0] <= (x - 960) / 960 + 250 / 960 + 0.01


def test_an_http_camera_is_always_told_to_stop():
    calls = []

    def get(url, timeout):
        calls.append(url.split("action=")[1].split("&channel")[0] + " " + url.split("code=")[1].split("&")[0])
        if len(calls) == 1:
            raise OSError("no answer")
    old, ptz_controller.requests.get = ptz_controller.requests.get, get
    try:
        c = PtzController({"protocol": "http", "half_picture_s": 0.01})
        assert c.relative_move(-0.9, 0.2) is False and calls == ["start PanLeft", "stop PanLeft"]
        calls.append("")
        assert c.relative_move(0.1, -0.7) is True and calls[-2:] == ["start TiltDown", "stop TiltDown"]
    finally:
        ptz_controller.requests.get = old


# ── sounds ───────────────────────────────────────────────────────────────
def test_class_numbers_are_the_models_own():
    from yamnet_classifier import CLASS_INDICES, DANGER, DANGER_LABELS, LABEL_META
    names = zipfile.ZipFile(ROOT / "edge-node/models/yamnet.tflite").read("yamnet_label_list.txt").decode().splitlines()
    word = {"gunshot": "gun", "glass_break": "glass", "car_horn": "horn", "siren": "siren", "dog_bark": "bark",
            "clapping": "clapping", "footsteps": "footsteps", "scream": "screaming", "talking": "speech",
            "knocking": "knock", "alarm": "alarm", "explosion": "explosion"}
    assert set(word) == set(CLASS_INDICES) == set(LABEL_META)
    for k, w in word.items():
        assert any(w in names[i].lower() for i in CLASS_INDICES[k]), k
    used = [i for v in CLASS_INDICES.values() for i in v]
    assert len(used) == len(set(used)) and names[11] == "Screaming" and 11 in CLASS_INDICES["scream"]
    assert DANGER_LABELS <= set(LABEL_META)
    twins = [" / ".join(names[i].split(",")[0] for i in t) for _, t in DANGER]
    assert twins == ["Fireworks / Firecracker / Thunderstorm / Thunder", "",
                     "Vehicle horn / Toot / Air horn / Telephone / Telephone bell ringing / Ringtone",
                     "Children shouting / Cheering / Children playing"], twins


def _classifier(**marks):
    """The node's classifier whose model hears a fixed mixture: {class name: mark}."""
    import yamnet_classifier as yc
    names = zipfile.ZipFile(ROOT / "edge-node/models/yamnet.tflite").read("yamnet_label_list.txt").decode().splitlines()
    c = yc.YamNetClassifier("")
    c.available = True
    scores = np.zeros(521, np.float32)
    for name, mark in marks.items():
        scores[names.index(name.replace("_", " "))] = mark
    c._infer = lambda waveform: scores
    return c


def test_danger_is_not_thunder_fireworks_or_a_telephone():
    chunk = np.zeros(1024, np.float32)

    def heard(**marks):
        c, last = _classifier(**marks), None
        for _ in range(60):
            c.feed_chunk(chunk)
            last = c.heard if c.heard[0] else last
        return last and last[0]

    assert heard(Explosion=0.9) == "explosion"
    assert heard(Explosion=0.9, Fireworks=0.9) is None
    assert heard(Explosion=0.9, Thunder=0.6) is None
    assert heard(Speech=0.95, Screaming=0.5) == "scream", "loud talk must not hide a scream"
    assert heard(Siren=0.7, Music=0.9) == "siren"
    assert heard(Alarm=0.8, Ringtone=0.7) is None
    assert heard(Shatter=0.3) is None
    assert heard(Speech=0.9) is None


def test_only_sounds_of_danger_reach_the_camera():
    import audio_monitor as am

    def run(**marks):
        m, told, shown = am.AudioMonitor.__new__(am.AudioMonitor), [], []
        m.on_sound, m.yamnet = (lambda *a: told.append(a[0])), _classifier(**marks)
        m._emit_event = lambda kind, *a: shown.append(kind)
        for _ in range(60):
            m._listen(np.zeros(1024, np.float32), {"rms": 0.1, "rms_db": -20.0})
        time.sleep(0.05)
        return set(told), set(shown)

    assert run(Speech=0.9) == (set(), {"talking"})
    told, shown = run(Siren=0.8, Speech=0.9)
    assert told == {"siren"} and "siren" in shown, (told, shown)
    assert run(Explosion=0.9, Thunderstorm=0.9) == (set(), set()), "thunder is not shown as an explosion"


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    fails = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:                       # noqa: BLE001
            fails += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
