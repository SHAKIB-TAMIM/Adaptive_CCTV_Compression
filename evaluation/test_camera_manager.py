#!/usr/bin/env python3
"""Tests for edge-node/camera_manager.py on the shared node modules.

camera_manager.py is the multi-camera node start.sh launches. Since the
port it runs the evaluated node's per-camera logic (capture_stream.py)
through risk_model, temporal_policy and event_archive. Checked here:
  - on a recorded clip, a real CameraThread (camera, clock and server
    stubbed) gives the same state on every frame as the evaluated node's
    replay (w3_event_recall.Runner), with the original model, with a learned
    model, and with the alarm rule and the motion analysis of recording policy
    v2; every CRITICAL onset leaves one verifiable video archive, one server
    post, and no JPEG;
  - the audio term reproduces camera_manager's former risk formula;
  - the streamed-video encoder follows the W3 per-state policy;
  - a dangerous sound counts for some seconds and then no more;
  - the detector gets dark frames enhanced exactly as in the evaluation, and
    no other frame is enhanced;
  - the ROI recorder (--record-dir) gets the original pixels of every stored
    frame, the same with and without the UDP stream (--no-stream), and the
    masked frame in a privacy mode; --no-stream starts no encoder;
  - policy v2: every moment is stored once, in the stream or in an event clip;
    in a privacy mode the stream goes on beside the clip, masked.

Run: python3 evaluation/test_camera_manager.py      (pytest also works)
     CAMERA_MANAGER_FAST=1 ... skips the video test (YOLO, ~2 x 20 s clip)
"""
import datetime
import glob
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(ROOT / "evaluation"))

import risk_model as rm  # noqa: E402
from event_archive import read_frames  # noqa: E402
from temporal_policy import RiskStateMachine, state_gop, state_output_fps  # noqa: E402

CLIP = ROOT / "experiments/phase2_w2w3_20261116/sources/cdnet_pedestrians.mp4"
DEMO_LEARNED = ROOT / "experiments/risk_model_deploy_20261207/demo_learned_settings.json"
RULE_V2 = ROOT / "experiments/alarm_rule_v2_20261217/risk_model_v2.json"


class Skip(Exception):
    pass


def _cm():
    old = sys.argv
    sys.argv = ["camera_manager"]
    try:
        import camera_manager
    finally:
        sys.argv = old
    return camera_manager


def _cm_risk_ref(rois, motion_area_frac, hour_of_day, scene_change_score=0.0, audio_risk=0.0):
    """camera_manager.risk_score before the port (frozen copy)."""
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
    score += min(float(audio_risk), 1.0) * 0.30
    return min(score, 1.0)


# ── unit tests ───────────────────────────────────────────────────────────
def test_audio_term_reproduces_former_risk():
    cm = _cm()
    rng = random.Random(0)
    for _ in range(60):
        m, sm = rm.RiskModel(None, fps=15), RiskStateMachine()
        for _ in range(300):
            rois = [{"bbox": [0, 0, 10, 10], "priority": rng.choice(["high", "medium", "low"])}
                    for _ in range(rng.choice([0, 0, 1, 2, 4, 7]))]
            area, hour, scene = rng.random() * 0.6, rng.choice([2, 14, 21, 22]), rng.random() * 0.5
            audio = rng.choice([0.0, 0.0, 0.2, 0.5, 1.0, 1.7])
            want = _cm_risk_ref(rois, area, hour, scene, audio)
            got = m.step(rois, area, hour, scene, extra_risk=cm.audio_term(audio))
            assert m.risk == want, (m.risk, want)
            assert got == sm.step(want)          # the former state machine, unsmoothed
    assert cm.audio_term(-1) == 0.0 and cm.audio_term(5) == cm.AUDIO_RISK_WEIGHT


def test_encoder_follows_w3_state_policy():
    cm = _cm()
    import capture_stream as cs
    for src in ((360, 240), (640, 480), (1280, 720), (1920, 1080), (3840, 2160)):
        enc = cm.CodecEncoder("t", 0)
        starts = []
        enc.start = lambda w, h, fps, codec, bitrate, gop_size=None, x265_params=None: (
            starts.append((w, h, fps, gop_size, x265_params)),
            setattr(enc, "current_w", w), setattr(enc, "current_h", h),
            setattr(enc, "current_fps", fps), setattr(enc, "current_gop", gop_size))
        enc.apply_state("normal", 15, src_size=src)
        for st in ("normal", "alert", "critical", "alert", "normal"):
            enc.apply_state(st, 15)
        assert len(starts) == 5                          # one restart per state change
        for (w, h, fps, gop, x265), st in zip(starts, ("normal", "alert", "critical",
                                                       "alert", "normal")):
            assert (w, h) == cs.CodecManager.state_size(st, *src)
            assert w <= src[0] and h <= src[1]           # never upscaled
            assert fps == state_output_fps(15, st) and gop == state_gop(15, st)
            assert x265 == ("scenecut=0" if st == "normal" else None)


def test_a_dangerous_sound_is_worth_the_full_frame_rate():
    """on_sound adds to the hand-set risk for SOUND_HOLD_S and then no more."""
    cm = _cm()
    t = cm.CameraThread({"id": "cam a/1", "source": "x"}, None, "http://127.0.0.1:9")
    assert t._event_tag == "cam_a_1"                    # safe in event directory names
    t0 = time.time()
    t.on_sound("scream", 1.7)
    assert t.audio_risk == 1.0 and 0 < t.audio_until - t0 <= cm.SOUND_HOLD_S + 1
    t.look_at(0.9, 0.5)                                 # no camera control: ignored, no error


# ── video test ───────────────────────────────────────────────────────────
def _input_15fps(tmp):
    """The clip at the node's 15 fps loop rate (as live_roi_smoke)."""
    out = Path(tmp) / "input.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(CLIP),
                    "-vf", "fps=15", "-an", "-c:v", "libx264", "-crf", "12", "-preset",
                    "veryfast", str(out)], check=True)
    return out


def _run_camera_thread(cm, inp, det, settings, ev_dir, policy="v1", udp_port=45999, every=None):
    """A real CameraThread on a file: camera, clock (14:00) and server stubbed. every:
    seconds that each frame takes, however fast this machine is at the moment."""
    real_cv2, real_time, posts = cm.cv2, cm.time, []
    old_policy, cm.control["POLICY"] = cm.control["POLICY"], policy

    class FileCam:
        def __init__(self, src):
            self.cap = real_cv2.VideoCapture(str(src))

        def isOpened(self):
            return self.cap.isOpened()

        def read(self):
            ok, f = self.cap.read()
            if not ok:
                thread.running = False                  # end of file ends the loop
            return ok, f

        def release(self):
            self.cap.release()

    class CV2Proxy:
        VideoCapture = FileCam

        def __getattr__(self, name):
            return getattr(real_cv2, name)

    class PinnedDT(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 7, 14, 0, 0)

    def fake_post(url, json=None, timeout=None):
        posts.append((url.rsplit("/", 1)[-1], json))

    old = (cm.cv2, cm.datetime, cm.EVENT_DIR, requests.post)
    cm.cv2, cm.EVENT_DIR, requests.post = CV2Proxy(), str(ev_dir), fake_post
    cm.datetime = types.SimpleNamespace(datetime=PinnedDT)
    try:
        thread = cm.CameraThread({"id": "camtest", "source": str(inp), "fps": 15,
                                  "udp_port": udp_port}, det, "http://127.0.0.1:9",
                                 use_optimizer=True, risk_settings=settings)
        thread._no_audio = True
        states, scores = [], []
        step = thread.risk_model.step

        now = [time.time()]
        if every:
            cm.time = types.SimpleNamespace(time=lambda: now[0], sleep=lambda s: None)

        def recording_step(*a, **k):
            now[0] += every or 0
            r = step(*a, **k)
            states.append(r[0])
            scores.append(thread.risk_model.score)
            return r
        thread.risk_model.step = recording_step
        t0 = time.time()
        thread.run()                                    # in this thread, until end of file
        wall = time.time() - t0
    finally:
        cm.cv2, cm.datetime, cm.EVENT_DIR, requests.post = old
        cm.time = real_time
        cm.control["POLICY"] = old_policy
    return states, scores, [p for p in posts if p[0] == "event"], wall


def _runner_states(inp, det, merge_rois, settings, policy="v1"):
    """The evaluated node's per-frame logic on the frames the camera thread
    analyses (its first frame only sets the frame size)."""
    import cv2
    import risk_features as rf
    import w3_event_recall as rec
    runner = rec.Runner("REF", 14, 15.0, model=settings, motion=policy == "v2")
    cap = cv2.VideoCapture(str(inp))
    cap.read()
    states, scores, j = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        runner.step(j, frame, gray, lambda _i, f=frame, g=gray: rf.live_detect(det, f, g),
                    merge_rois)
        states.append(runner.state)
        scores.append(runner.rm.score)
        j += 1
    cap.release()
    return states, scores


def test_camera_thread_matches_evaluated_node_on_video():
    if os.environ.get("CAMERA_MANAGER_FAST"):
        raise Skip("CAMERA_MANAGER_FAST set")
    if not CLIP.exists():
        raise Skip(f"{CLIP} missing")
    cm = _cm()
    import w3_event_recall as rec
    from detector import Detector
    from live_roi_smoke import check_archives
    merge_rois, _ = rec._live_fns()
    det = Detector(model_type="yolo", model_path=str(ROOT / "models" / "yolov8n.pt"))
    models = [("original", None, "v1"), ("original", None, "v2")]
    if DEMO_LEARNED.exists():
        models.append(("learned", rm.load_settings(DEMO_LEARNED), "v1"))
    if RULE_V2.exists():
        st = rm.load_settings(RULE_V2)
        models.append((st.get("name", "learned"), st, "v2"))
    with tempfile.TemporaryDirectory() as tmp:
        inp = _input_15fps(tmp)
        for name, settings, policy in models:
            ev = Path(tmp) / f"events_{name}_{policy}"
            st_cm, sc_cm, posts, wall = _run_camera_thread(cm, inp, det, settings, ev, policy, every=1 / 15)
            st_ref, sc_ref = _runner_states(inp, det, merge_rois, settings, policy)
            n_on = sum(1 for a, b in zip(["normal"] + st_cm, st_cm)
                       if b == "critical" and a != "critical")
            arcs = check_archives(ev, cm.PRE_EVENT_SECONDS, cm.POST_EVENT_SECONDS)
            jpgs = glob.glob(str(ev / "**" / "*.jpg"), recursive=True)
            n_listed = sum(len(a["onsets"]) for a in arcs)
            print(f"      {name} {policy}: {len(st_cm)} frames in {wall:.0f} s, states identical to the "
                  f"evaluated node: {st_cm == st_ref}, CRITICAL onsets {n_on} (listed in "
                  f"archives {n_listed}), archives {len(arcs)} (ok {sum(a['ok'] for a in arcs)}), "
                  f"server posts {len(posts)}, JPEGs {len(jpgs)}")
            assert len(st_cm) == len(st_ref) > 200
            assert st_cm == st_ref
            assert np.max(np.abs(np.array(sc_cm) - np.array(sc_ref))) == 0.0
            # coalesced archives: every onset listed once, its window verified
            assert n_on >= (settings is None) and n_listed == n_on == len(posts) and len(arcs) <= n_on
            if not n_on:
                continue
            assert all(a["ok"] for a in arcs), arcs
            assert sorted(p[1]["archive_id"] for p in posts if p[0] == "event") == sorted(
                a["event"] for a in arcs for _ in a["onsets"])
            assert all(a["risk_model"] == name for a in arcs)
            if name != "original":
                assert all(a["lines_with_score"] == a["lines"] for a in arcs)
            assert not jpgs
            for a in arcs:
                e = json.loads((ev / a["event"] / "event.json").read_text())
                assert e["camera_id"] == "camtest" and "_camtest" in a["event"]


def test_detector_gets_enhanced_dark_frames():
    import cv2
    import risk_features as rf
    cm = _cm()
    rng = np.random.default_rng(5)
    tex = cv2.GaussianBlur((rng.random((240, 320, 3)) * 255).astype(np.uint8), (0, 0), 2)

    class Spy:
        def __init__(self):
            self.seen = []

        def detect(self, frame, conf=0.25):
            self.seen.append((conf, frame.copy()))
            return []

    node, ref, enhanced, real = Spy(), Spy(), [], cm.low_light_enhance
    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "in.mp4"
        wr = cv2.VideoWriter(str(inp), cv2.VideoWriter_fourcc(*"mp4v"), 15, (320, 240))
        for i in range(31):                             # bright, dark, very dark
            wr.write(cv2.convertScaleAbs(tex, alpha=(1.0, 0.45, 0.2)[i // 10 % 3]))
        wr.release()
        cm.low_light_enhance = lambda f, m: (enhanced.append(m), real(f, m))[1]
        try:
            _run_camera_thread(cm, inp, node, None, Path(tmp) / "ev")
        finally:
            cm.low_light_enhance = real
        cap, j = cv2.VideoCapture(str(inp)), 0
        cap.read()                                      # the node's first frame only sets the size
        while True:
            ok, f = cap.read()
            if not ok:
                break
            j += 1
            if j % 3 == 0:                              # the evaluation's detector call
                rf.live_detect(ref, f, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    assert len(node.seen) == len(ref.seen) == 10
    assert all(a == b and np.array_equal(x, y) for (a, x), (b, y) in zip(node.seen, ref.seen))
    dark = sum(conf == 0.20 for conf, _ in ref.seen)
    assert 0 < len(enhanced) == dark < 10 and min(enhanced) < 40 < max(enhanced) < 80
    print(f"      {j} frames, {len(node.seen)} detected, {dark} of them dark and enhanced")


def test_v2_sends_what_it_stores():
    """Policy v2 with a recorder: no encoder of its own for the live stream, and the
    dashboard message says that the event clips are in the stream."""
    import cv2
    import event_archive as ea
    from test_node_output import Receiver
    cm, boxes = _cm(), [(40, 60, 100, 200), (140, 60, 200, 200), (240, 60, 300, 200)]

    class FakeDet:                                      # three people: CRITICAL by the original rule
        def detect(self, *a, **k):
            return [{"bbox": list(b), "conf": 0.9, "class": 0, "priority": "high"} for b in boxes]

    old = {k: cm.control.get(k) for k in ("RECORD_DIR", "STREAM")}
    msgs, popen, own = [], cm.subprocess.Popen, []
    emit, cm.sio.emit = cm.sio.emit, lambda name, msg, namespace=None: msgs.append(msg)
    cm.subprocess = types.SimpleNamespace(**{**vars(subprocess), "Popen": lambda *a, **k: (own.append(a), popen(*a, **k))[1]})
    rx = Receiver()
    with tempfile.TemporaryDirectory() as tmp:
        inp, rec = Path(tmp) / "in.mp4", Path(tmp) / "rec" / "camtest"
        wr = cv2.VideoWriter(str(inp), cv2.VideoWriter_fourcc(*"mp4v"), 15, (320, 240))
        for i in range(76):
            f = np.random.default_rng(i // 15).integers(60, 200, (240, 320, 3), np.uint8)
            wr.write(cv2.GaussianBlur(f, (0, 0), 2))
        wr.release()
        cm.control.update(RECORD_DIR=str(rec.parent), STREAM=True)
        try:
            states, _, posts, _ = _run_camera_thread(cm, inp, FakeDet(), None, Path(tmp) / "ev", "v2", rx.port)
        finally:
            cm.subprocess, cm.sio.emit = subprocess, emit
            cm.control.update({k: v for k, v in old.items() if v is not None})
            for k, v in old.items():
                if v is None:
                    cm.control.pop(k, None)
        sent = Path(rx.stop(Path(tmp) / "rx.ts")).read_bytes()
        segs = [json.loads(x) for x in (rec / "segments.jsonl").read_text().splitlines()]
        clips = list((Path(tmp) / "ev").glob("*/" + ea.CLIP))
        stored = sum(s.get("bytes", 0) for s in segs) + sum(c.stat().st_size for c in clips)
    assert not own, "a second encoder was started"
    assert "critical" in states and len(clips) == len(posts) == 1
    assert any(s.get("archive") for s in segs) and any(s.get("file") for s in segs)
    assert 0.98 * stored < len(sent) < 1.25 * stored, (stored, len(sent))     # the same packets in MPEG-TS
    assert msgs and all(m["clips_in_stream"] and m["recorded"] for m in msgs)
    assert (msgs[-1]["res_w"], msgs[-1]["res_h"], msgs[-1]["gop_size"]) == (320, 240, 30)     # the clip's


def test_recorder_gets_original_pixels():
    import cv2
    import roi_recorder
    cm = _cm()
    # three people, so that the original rule reaches CRITICAL (stored at full size)
    size, box = (960, 540), (400, 200, 520, 440)
    boxes = [box, (40, 200, 160, 440), (760, 200, 880, 440)]
    rng = np.random.default_rng(3)
    bg = cv2.GaussianBlur((rng.random((size[1], size[0], 3)) * 255).astype(np.uint8), (0, 0), 1.2)

    class FakeDet:
        def detect(self, *a, **k):
            return [{"bbox": list(b), "conf": 0.9, "confidence": 0.9, "label": "person",
                     "class": "person", "class_name": "person", "cls": 0, "priority": "high"}
                    for b in boxes]

    Orig, pushes = roi_recorder.RoiSegmentRecorder, []

    class Tee(Orig):
        def push(self, frame, rois):
            pushes.append((self.state, (self.w, self.h), frame.copy(), [dict(r) for r in rois]))
            super().push(frame, rois)

    old = {k: cm.control.get(k) for k in ("RECORD_DIR", "STREAM", "MASK_FACES")}
    starts, popen = [], cm.subprocess.Popen

    def counting_popen(cmd, *a, **k):
        if any(str(c).startswith("udp://") for c in cmd):
            starts.append(cmd)
        return popen(cmd, *a, **k)

    runs = {}
    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "in.mp4"
        wr = cv2.VideoWriter(str(inp), cv2.VideoWriter_fourcc(*"mp4v"), 15, size)
        for i in range(46):
            f = bg.copy()
            cv2.circle(f, (40 + 12 * i, 300), 25, (30, 60, 220), -1)
            wr.write(f)
        wr.release()
        cap, originals = cv2.VideoCapture(str(inp)), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            originals.append(f)
        roi_recorder.RoiSegmentRecorder = Tee
        cm.subprocess = types.SimpleNamespace(**{**vars(subprocess), "Popen": counting_popen})
        try:
            for name, stream, mask in (("stream", True, False), ("record only", False, False),
                                       ("record only, faces masked", False, True)):
                pushes.clear()
                starts.clear()
                cm.control.update(RECORD_DIR=str(Path(tmp) / name), STREAM=stream, MASK_FACES=mask)
                states, _, _, _ = _run_camera_thread(cm, inp, FakeDet(), None, Path(tmp) / f"ev {name}")
                segs = [json.loads(x) for x in
                        (Path(tmp) / name / "camtest" / "segments.jsonl").read_text().splitlines()]
                runs[name] = (states, list(pushes), len(starts), segs)
        finally:
            roi_recorder.RoiSegmentRecorder = Orig
            cm.subprocess = subprocess
            cm.control.update({k: v for k, v in old.items() if v is not None})
            for k, v in old.items():
                if v is None:
                    cm.control.pop(k, None)

    def matches(push, j):
        (w, h), f = push[1], originals[j]
        want = f if (w, h) == size else cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
        return np.array_equal(push[2], want)

    (st_a, a, n_a, seg_a), (st_b, b, n_b, seg_b) = runs["stream"], runs["record only"]
    assert st_a == st_b and len(st_a) == len(originals) - 1
    assert len(a) == len(b) >= 5 and n_a >= 1 and n_b == 0
    assert "critical" in st_a and len({p[1] for p in a}) >= 2       # stored at several sizes
    j = 0
    for pa, pb in zip(a, b):
        assert pa[:2] == pb[:2] and pa[3] == pb[3] and np.array_equal(pa[2], pb[2])
        while j < len(originals) and not matches(pa, j):
            j += 1
        assert j < len(originals), "recorded frame is not an original frame"
    assert sum(s["frames"] for s in seg_a) == sum(s["frames"] for s in seg_b) == len(a)
    assert [s["sha256"] for s in seg_a] == [s["sha256"] for s in seg_b]
    # privacy mode: the person is blurred in what is recorded, the rest is not touched
    masked = [p for p in runs["record only, faces masked"][1] if p[3] and p[1] == size]
    assert masked, "no full-size frame with a person"
    x1, y1, x2, y2 = box
    for p in masked:
        d = [np.abs(p[2].astype(int) - f.astype(int)) for f in originals]
        best = min(d, key=lambda e: e[:, : x1 - 40].mean())
        assert best[y1 + 20:y2 - 20, x1 + 20:x2 - 20].mean() > 5
        assert best[:y1 - 20].max() == 0
    print(f"      {len(a)} stored frames of {len(st_a)}, states {sorted(set(st_a))}, "
          f"segments identical with and without the stream: {len(seg_a)}")


def test_policy_v2_stores_every_moment_once():
    """CRITICAL in the middle of a run: the stream up to it, the clip, the
    stream again, without a gap and without storing a moment twice."""
    import cv2
    cm = _cm()
    size, (x1, y1, x2, y2) = (960, 540), (400, 200, 520, 440)
    rng = np.random.default_rng(3)
    bg = cv2.GaussianBlur((rng.random((size[1], size[0], 3)) * 255).astype(np.uint8), (0, 0), 1.2)
    n, calls = 330, [0]

    class FakeDet:                                        # three people from frame 60 to 120
        def detect(self, *a, **k):
            calls[0] += 1
            return [{"bbox": [x, y1, x + 120, y2], "conf": 0.9, "confidence": 0.9, "label": "person",
                     "class": "person", "class_name": "person", "cls": 0, "priority": "high"}
                    for x in (x1, 40, 760)] if 20 <= calls[0] <= 40 else []

    old = {k: cm.control.get(k) for k in ("RECORD_DIR", "STREAM", "MASK_FACES")}
    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "in.mp4"
        wr = cv2.VideoWriter(str(inp), cv2.VideoWriter_fourcc(*"mp4v"), 15, size)
        for i in range(n + 1):
            wr.write(bg)
        wr.release()
        # recorded faster than real time: the clock follows the frames
        clock, real_time = [0.0], cm.time

        def tick():
            return 1.0e9 + clock[0]
        try:
            for name, mask in (("plain", False), ("masked", True)):
                calls[0], clock[0] = 0, 0.0
                cm.control.update(RECORD_DIR=str(Path(tmp) / name), STREAM=False, MASK_FACES=mask)
                step = rm.RiskModel.step

                def ticking(self, *a, **k):
                    clock[0] += 1 / 15
                    return step(self, *a, **k)
                rm.RiskModel.step = ticking
                cm.time = types.SimpleNamespace(**{k: getattr(time, k) for k in ("perf_counter", "monotonic")},
                                                time=tick, sleep=lambda s: None)
                try:
                    states, _, posts, _ = _run_camera_thread(cm, inp, FakeDet(), None, Path(tmp) / f"ev {name}", "v2")
                finally:
                    rm.RiskModel.step, cm.time = step, real_time
                lines = [json.loads(x) for x in
                         (Path(tmp) / name / "camtest" / "segments.jsonl").read_text().splitlines()]
                crit = [i + 1 for i, s in enumerate(states) if s == "critical"]
                assert crit and len(posts) == 1 and len(states) == n
                arc = Path(tmp) / f"ev {name}" / posts[0][1]["archive_id"]
                ids = [x["frame_id"] for x in read_frames(arc)]
                assert ids == list(range(ids[0], ids[-1] + 1)) and ids[0] <= crit[0] and ids[-1] >= crit[-1]
                spans = [(s["first_frame_id"], s["last_frame_id"], s["state"]) for s in lines]
                if mask:                                  # the clip holds original pixels: the stream goes on
                    assert "event" not in {s[2] for s in spans} and any(s[2] == "critical" for s in spans), spans
                    seg = next(s for s in lines if s["state"] == "critical")
                    cap = cv2.VideoCapture(str(Path(tmp) / name / "camtest" / seg["file"]))
                    ok, f = cap.read()
                    k, detail = seg["size"][0] / size[0], np.abs(cv2.Laplacian(f[:, :, 1].astype(np.float32), cv2.CV_32F))
                    part = (slice(int((y1 + 20) * k), int((y2 - 20) * k)), slice(int((x1 + 20) * k), int((x2 - 20) * k)))
                    assert ok and detail[part].mean() < 0.5 * detail[: int((y1 - 20) * k)].mean(), detail[part].mean()
                    continue
                ev = [s for s in lines if s["state"] == "event"]
                assert len(ev) == 1 and ev[0]["archive"] == posts[0][1]["archive_id"]
                assert ev[0]["first_frame_id"] == crit[0] and ev[0]["frames"] == ev[0]["last_frame_id"] - crit[0] + 1
                # the frame that closes the clip is in both
                assert ids[-1] == ev[0]["last_frame_id"] + 1
                assert all(0 < b[0] - a[1] <= 7 for a, b in zip(spans, spans[1:])), spans
                assert spans[0][0] == 1 and spans[-1][1] > n - 7
                print(f"      {len(states)} frames, CRITICAL {crit[0]}-{crit[-1]}, clip {ids[0]}-{ids[-1]}, "
                      f"stream {spans}")
        finally:
            for k, v in old.items():
                cm.control.pop(k, None) if v is None else cm.control.__setitem__(k, v)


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
