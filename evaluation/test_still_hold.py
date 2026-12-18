#!/usr/bin/env python3
"""Tests for edge-node/still_hold.py, motion_regions.py (camera movement) and
hold_recorder.py: recording policy v2.

Run: python3 evaluation/test_still_hold.py      (pytest also works)
Needs ffmpeg with libx265. Uses a temp dir; ~1 min.
"""
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "edge-node"))

import still_hold  # noqa: E402
from hold_recorder import HoldRecorder  # noqa: E402
from i420 import shrink, to_i420  # noqa: E402
from motion_regions import MotionRegions, ViewShift  # noqa: E402
from still_hold import StillHold  # noqa: E402
from temporal_policy import POLICIES, StateFrameDecimator, StorageState, state_gop  # noqa: E402


def _texture(h, w, seed=1, blur=2.0, ch=None):
    rng = np.random.default_rng(seed)
    a = cv2.GaussianBlur(rng.random((h, w) if ch is None else (h, w, ch)).astype(np.float32), (0, 0), blur)
    a = (a - a.min()) / (a.max() - a.min())
    return (40 + 160 * a).astype(np.uint8)


def _noisy(a, rng, sigma=3.0):
    return np.clip(a.astype(np.float32) + rng.normal(0, sigma, a.shape), 0, 255).astype(np.uint8)


# ── still_hold ───────────────────────────────────────────────────────────
def test_first_and_whole_frames_pass_unchanged():
    for w, h in ((320, 240), (854, 480), (1280, 720)):
        s, f = StillHold(w, h, 15), _texture(h * 3 // 2, w)
        assert np.array_equal(s.apply(f), f) and s.live == 1.0
        g = _texture(h * 3 // 2, w, seed=2)
        assert np.array_equal(s.apply(g, whole=True), g) and s.live == 1.0


def test_still_picture_is_sent_once_and_settles_to_its_mean():
    w, h, rng = 320, 240, np.random.default_rng(0)
    bg = _texture(h * 3 // 2, w)
    s, outs = StillHold(w, h, 15), []
    for _ in range(60):
        outs.append(s.apply(_noisy(bg, rng)).copy())
    assert s.live == 0.0
    changes = [i for i in range(1, 60) if not np.array_equal(outs[i], outs[i - 1])]
    assert len(changes) == 1, changes                    # only the settling, then nothing to encode
    noise = [float((o.astype(float) - bg).std()) for o in (outs[0], outs[-1])]
    assert changes == [still_hold.SETTLED] and noise[0] > 2.5 and noise[1] < 0.35 * noise[0], noise


def test_everything_that_changes_is_live_and_nothing_stays_behind():
    """An object without a detection and without a foreground mask: the change
    rule alone has to show it, and to clear the place it left."""
    w, h, rng = 320, 240, np.random.default_rng(0)
    bg, obj = _texture(h * 3 // 2, w), _texture(64, 32, seed=9) // 4 + 180
    for fps in (2, 15):
        s = StillHold(w, h, fps)
        for i in range(40):
            f = bg.copy()
            x = 16 + 8 * i
            if x + 32 <= w:
                f[80:144, x:x + 32] = obj
            o = s.apply(_noisy(f, rng, 2.0))
            if i:
                off = np.abs(cv2.blur(o[:h].astype(np.float32), (8, 8)) - cv2.blur(f[:h].astype(np.float32), (8, 8)))
                assert off.max() < 24, (fps, i, off.max())   # a visible step is at most 12; a blur window spans two blocks
        assert np.abs(cv2.blur(o[:h].astype(np.float32), (8, 8)) - cv2.blur(bg[:h].astype(np.float32), (8, 8))).max() < 14


def test_boxes_and_foreground_show_the_camera_picture():
    w, h, rng = 640, 360, np.random.default_rng(0)
    bg = _texture(h * 3 // 2, w)
    s = StillHold(w, h, 15)
    fg = np.zeros((180, 320), np.uint8)
    fg[100:120, 200:230] = 255                           # 400..460, 200..240 of the picture
    for i in range(30):
        f = _noisy(bg, rng)
        o = s.apply(f, fg, [[-20, -10, 60, 70], [600, 300, 700, 400]])
        assert np.array_equal(o[:78, :68], f[:78, :68]) and np.array_equal(o[292:h, 592:], f[292:h, 592:])
        assert np.array_equal(o[200:240, 400:460], f[200:240, 400:460])
        u, uo = f[h:].reshape(2, h // 2, w // 2), o[h:].reshape(2, h // 2, w // 2)
        assert np.array_equal(u[:, :35, :30], uo[:, :35, :30])       # colour with it
        if i > 20:
            assert not np.array_equal(o[200:240, 100:160], f[200:240, 100:160]) and s.live < 0.1


def test_a_key_frame_refreshes_everything():
    """A drift below the visible step is held, but not beyond the key frame."""
    w, h = 320, 240
    bg = _texture(h * 3 // 2, w) // 2 + 60
    s = StillHold(w, h, 15)
    for i in range(45):
        f = bg + np.uint8(i // 15)                       # 2 grey levels in 3 s
        if i == 44:
            held = s.apply(f).copy()
            s.reset()
        o = s.apply(f)
    assert np.abs(held.astype(int) - f).max() >= 1 and s.live == 1.0
    assert np.abs(o.astype(int) - f).max() <= 1


# ── does the camera move? ────────────────────────────────────────────────
def _view(scene, x, y):
    """The 320 x 180 cut of a large scene at a subpixel position."""
    return cv2.warpAffine(scene, np.float32([[1, 0, -x], [0, 1, -y]]), (320, 180), flags=cv2.INTER_LINEAR)


def test_view_shift_tells_a_moving_camera_from_a_busy_scene():
    scene = cv2.resize(_texture(300, 500, blur=1.0), (1000, 600), interpolation=cv2.INTER_CUBIC)
    rng = np.random.default_rng(0)
    people = [(int(rng.integers(0, 280)), int(rng.integers(0, 130)), int(rng.integers(-3, 4)) or 2) for _ in range(12)]
    crowd = _texture(40, 30, seed=5, blur=1.0)
    v, seen = ViewShift(15), []
    for i in range(150):                                 # a fixed camera, a third of the picture walks by
        f = _view(scene, 300, 200)
        for x, y, d in people:
            x = (x + d * i) % 290
            f[y:y + 40, x:x + 30] = crowd
        seen.append(v.update(_noisy(f, rng, 2.0)))
    assert not any(seen)
    v, seen = ViewShift(15), []
    for i in range(150):                                 # a mast that trembles by half a pixel
        seen.append(v.update(_noisy(_view(scene, 300 + 0.5 * np.sin(i / 3), 200 + 0.3 * np.cos(i / 5)), rng, 2.0)))
    assert not any(seen)
    v, seen = ViewShift(15), []
    for i in range(225):                                 # 5 s still, 5 s of panning, 5 s still
        seen.append(v.update(_noisy(_view(scene, 300 + 1.0 * min(max(i - 75, 0), 75), 200), rng, 2.0)))
    assert not any(seen[:75]) and all(seen[90:150]) and not any(seen[190:]), seen


def test_motion_mask_movers_and_light_switch():
    bg = cv2.resize(_texture(180, 320), (640, 360))
    obj = np.full((60, 40), 230, np.uint8)
    m = MotionRegions(15)
    rng = np.random.default_rng(0)
    for _ in range(60):
        m.update(_noisy(bg, rng, 2.0))
    assert not m.mask.any() and not m.regions and not m.whole
    movers = []
    for i in range(30):
        f = bg.copy()
        x = 100 + 8 * i
        f[150:210, x:x + 40] = obj
        small = cv2.resize(_noisy(f, rng, 2.0), (320, 180), interpolation=cv2.INTER_AREA)
        m.update(f, [], small)
        assert m.mask[78:102, x // 2 + 3:x // 2 + 17].mean() > 200, i          # the object is new ...
        assert np.count_nonzero(m.mask) < 3 * 30 * 20, i                       # ... and little else
        movers.append(bool(m.movers))
    assert any(movers) and m.movers
    m.update(f, [{"bbox": [x - 10, 140, x + 60, 220]}], small)
    assert not m.movers                                                        # a detection covers it
    m.update(np.clip(bg.astype(int) + 60, 0, 255).astype(np.uint8))
    assert m.whole and m.mask.all() and m.regions == [[0, 0, 640, 360]] and not m.movers


# ── the recorder ─────────────────────────────────────────────────────────
def _scene(n, size=(960, 540), seed=1, blur=3.0):
    bg = _texture(size[1], size[0], seed, blur, 3)
    obj = _texture(120, 70, seed + 1, 2.0, 3)
    out = []
    for i in range(n):
        f = bg.copy()
        x = 40 + (9 * i) % (size[0] - 150)
        f[200:320, x:x + 70] = obj
        out.append((f, [{"bbox": [x, 200, x + 70, 320], "priority": "high"}]))
    return out


def _segments(d):
    lines = [json.loads(x) for x in open(os.path.join(d, "segments.jsonl"))]
    files = []
    for s in lines:
        if s["file"] is None:
            continue
        path, n = os.path.join(d, s["file"]), 0
        cap = cv2.VideoCapture(path)
        while True:
            ok, f = cap.read()
            if not ok:
                break
            n += 1
            assert [f.shape[1], f.shape[0]] == s["size"]
        assert n == s["frames"], s
        assert hashlib.sha256(open(path, "rb").read()).hexdigest() == s["sha256"]
        assert os.path.getsize(path) == s["bytes"]
        files.append(s)
    return lines, files


def test_policy_v2_tables():
    p = POLICIES["v2"]
    assert state_gop(15, "normal", p["state_fps"], p["gop_s"]) == round(20 * 15 / 7)      # 2.1 fps
    assert state_gop(15, "alert", p["state_fps"], p["gop_s"]) == 300
    st = StorageState(10)
    seq = [("normal", 0), ("alert", 1), ("normal", 2), ("normal", 10.9), ("normal", 11.1), ("critical", 12),
           ("normal", 13), ("alert", 21), ("normal", 22.5)]
    assert [st.step(s, t) for s, t in seq] == ["normal", "alert", "alert", "alert", "normal", "critical",
                                               "critical", "critical", "alert"]


def test_recorder_stores_every_chosen_frame_at_the_states_size():
    d, scene = tempfile.mkdtemp(prefix="holdrec_"), _scene(60)
    rec = HoldRecorder(d, 15, (960, 540))
    plan = ["normal"] * 330 + ["alert"] * 30 + ["normal"] * 165      # 22 s, 2 s, 11 s
    want, state, dec, st = [], None, StateFrameDecimator(15, POLICIES["v2"]["state_fps"]), StorageState(10)
    for i, s in enumerate(plan):
        f, rois = scene[i % 60]
        rec.frame(s, f, rois, 100 + i / 15, i + 1)
        k = st.step(s, 100 + i / 15)
        if dec.keep(k):
            want.append((k, i + 1))
    rec.close()
    assert not rec.errors, rec.errors
    lines, files = _segments(d)
    assert [x["state"] for x in lines] == ["normal", "normal", "alert", "normal"]          # a key frame after 20 s
    assert sum(x["frames"] for x in files) == len(want)
    assert files[0]["frames"] == 43 and [x["size"] for x in files] == [[640, 360]] * 2 + [[854, 480], [640, 360]]
    # ALERT from its first frame, kept 10 s longer than it lasted, every frame of it
    assert files[2]["first_frame_id"] == 331 and files[2]["frames"] == 30 + 150
    assert files[0]["t_first"] == 100.0 and files[2]["last_frame_id"] == 510
    assert all(0 < x["live"] < 0.6 for x in files), [x["live"] for x in files]


def test_an_event_is_stored_once():
    d, scene = tempfile.mkdtemp(prefix="holdrec_"), _scene(90)
    rec = HoldRecorder(d, 15, (960, 540))
    for i, (f, rois) in enumerate(scene):
        clip = "event_a" if 30 <= i < 60 else "event_a_part2" if 60 <= i < 75 else None
        rec.frame("alert" if i < 30 else "critical", f, rois, float(i), i, clip=clip)
    rec.close()
    lines, files = _segments(d)
    assert [x["state"] for x in lines] == ["alert", "event", "event", "critical"], lines
    ev = lines[1:3]
    assert [(e["archive"], e["frames"], e["first_frame_id"], e["last_frame_id"]) for e in ev] == [
        ("event_a", 30, 30, 59), ("event_a_part2", 15, 60, 74)]
    # nothing is missing between the stream and the clips, nothing is there twice
    ids = [(x["first_frame_id"], x["last_frame_id"]) for x in lines]
    assert ids[0][0] == 0 and ids[-1][1] == 89 and all(b[0] == a[1] + 1 for a, b in zip(ids, ids[1:])), ids
    assert files[-1]["size"] == [854, 480] and files[-1]["frames"] == 15


def test_held_picture_is_faithful_after_decoding():
    """Decoded frames against the camera's: the object as good as without
    holding, the rest without a visible error, for fewer bytes."""
    scene, rng = _scene(90, (640, 360), blur=1.2), np.random.default_rng(0)
    frames = [(_noisy(f, rng, 6.0), r) for f, r in scene]        # a camera in low light
    res = {}
    for hold in (True, False):
        d = tempfile.mkdtemp(prefix="holdrec_")
        rec = HoldRecorder(d, 15, (640, 360))
        for i, (f, rois) in enumerate(frames):
            rec.frame("alert", f, rois, float(i) / 15, i, whole=not hold)
        rec.close()
        s = json.loads(open(os.path.join(d, "segments.jsonl")).read())
        cap, e_obj, e_all = cv2.VideoCapture(os.path.join(d, s["file"])), [], []
        for (clean, rois) in scene:
            ok, o = cap.read()
            assert ok and s["size"] == [640, 360]
            b = rois[0]["bbox"]
            e = (cv2.cvtColor(o, cv2.COLOR_BGR2GRAY).astype(float) - cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)) ** 2
            e_obj.append(e[b[1]:b[3], b[0]:b[2]].mean())
            e_all.append(e.mean())
        res[hold] = (s["bytes"], 10 * np.log10(255 ** 2 / np.mean(e_obj)), 10 * np.log10(255 ** 2 / np.mean(e_all)))
    assert res[True][0] < 0.8 * res[False][0], res
    assert res[True][1] > res[False][1] - 0.3 and res[True][2] > res[False][2] - 1.5, res
    print(f"      bytes {res[True][0]} against {res[False][0]}, object {res[True][1]:.1f} / {res[False][1]:.1f} dB, "
          f"picture {res[True][2]:.1f} / {res[False][2]:.1f} dB")


def test_slow_encoder_holds_the_loop_and_bounds_the_memory():
    d, scene = tempfile.mkdtemp(prefix="holdrec_"), _scene(60)
    rec = HoldRecorder(d, 15, (960, 540), max_wait_s=0.5)
    write = rec._write
    rec._write = lambda *a: (time.sleep(0.02), write(*a))
    most = 0
    for i, (f, rois) in enumerate(scene):
        rec.frame("alert", f, rois, i / 15, i)
        most = max(most, rec.pending())
    rec.close()
    _, files = _segments(d)
    assert most <= 8 and rec.held_s > 0.2, (most, rec.held_s)
    assert sum(x["frames"] for x in files) == 60                     # waited, dropped nothing


def test_encoder_failure_does_not_stop_the_node():
    d, scene = tempfile.mkdtemp(prefix="holdrec_"), _scene(20)
    rec = HoldRecorder(d, 15, (960, 540), codec="no_such_codec")
    for i, (f, rois) in enumerate(scene):
        rec.frame("alert", f, rois, i / 15, i)
        time.sleep(0.02)
    rec.close()
    assert rec.errors and not rec._worker.is_alive()


def test_power_cut_loses_seconds_not_the_file():
    """The process is killed in the middle of a 20 s file: what was written
    (fragments of 5 s) still plays."""
    d = tempfile.mkdtemp(prefix="holdrec_")
    code = f"""
import sys, time
sys.path[:0] = [{os.path.dirname(os.path.abspath(__file__))!r}]
import test_still_hold as t
rec, scene = t.HoldRecorder({d!r}, 15, (960, 540)), t._scene(60)
for i in range(270):
    rec.frame("alert", *scene[i % 60], i / 15, i)
while rec.pending():
    time.sleep(0.1)
time.sleep(1.5)
print("written", flush=True)
time.sleep(60)
"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, start_new_session=True)
    assert p.stdout.readline().strip() == b"written"
    os.killpg(p.pid, signal.SIGKILL)                     # the recorder and its encoder
    p.wait()
    cap, n = cv2.VideoCapture(os.path.join(d, "seg_000000_alert.mp4")), 0
    while cap.read()[0]:
        n += 1
    assert n >= 75, n                                    # 18 s written: at least one whole fragment survives
    print(f"      {n} of 270 frames survive the kill")


def test_colours_and_scaling_match_ffmpeg():
    f = _texture(1080, 1920, 3, 6.0, 3)
    for w, h in ((854, 480), (640, 360)):
        got = to_i420(f, w, h)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-i", "-",
                              "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"],
                             input=f.tobytes(), capture_output=True, check=True).stdout
        ref = np.frombuffer(raw, np.uint8).reshape(h * 3 // 2, w)
        assert np.abs(got[:h].astype(int) - ref[:h]).mean() < 1.0
        assert np.abs(got[h:].astype(int) - ref[h:]).mean() < 1.0
    assert shrink(f, 1920, 1080) is f


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            try:
                fn()
                print(f"PASS {name} ({time.time() - t0:.1f}s)", flush=True)
            except Exception as e:                       # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
