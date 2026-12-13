#!/usr/bin/env python3
"""Tests for edge-node/camera_manager.py on the shared node modules.

camera_manager.py is the multi-camera node start.sh launches. Since the
port it runs the evaluated node's per-camera logic (capture_stream.py)
through risk_model, temporal_policy and event_archive. Checked here:
  - on a recorded clip, a real CameraThread (camera, clock and server
    stubbed) gives the same state on every frame as the evaluated node's
    replay (w3_event_recall.Runner), with the original model and with a
    learned model; every CRITICAL onset leaves one verifiable video archive,
    one server post, and no JPEG;
  - the audio term reproduces camera_manager's former risk formula;
  - the streamed-video encoder follows the W3 per-state policy;
  - an audio PTZ trigger turns the camera instead of raising.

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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(ROOT / "evaluation"))

import risk_model as rm  # noqa: E402
from temporal_policy import RiskStateMachine, state_gop, state_output_fps  # noqa: E402

CLIP = ROOT / "experiments/phase2_w2w3_20261116/sources/cdnet_pedestrians.mp4"
DEMO_LEARNED = ROOT / "experiments/risk_model_deploy_20261207/demo_learned_settings.json"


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


def test_audio_ptz_trigger_turns_the_camera():
    cm = _cm()
    from ptz_controller import PtzController

    class FakePtz:
        center_on_bbox = PtzController.center_on_bbox
        moves = []

        def relative_move(self, pan=0.0, tilt=0.0, zoom=0.0, speed=0.5):
            self.moves.append((round(pan, 3), round(tilt, 3)))

    t = cm.CameraThread({"id": "cam a/1", "source": "x"}, None, "http://127.0.0.1:9")
    t.request_audio_scan(0.9, 0.5)                      # no PTZ: ignored, no error
    t.ptz = FakePtz()
    t.request_audio_scan(0.9, 0.2)                      # right and up
    t.request_audio_scan(0.5, 0.5)                      # centre: no move
    t.request_audio_scan(-3, 7)                         # clamped to the frame
    assert t.ptz.moves == [(0.8, 0.6), (-1.0, -1.0)], t.ptz.moves
    assert t._event_tag == "cam_a_1"                    # safe in event directory names


# ── video test ───────────────────────────────────────────────────────────
def _input_15fps(tmp):
    """The clip at the node's 15 fps loop rate (as live_roi_smoke)."""
    out = Path(tmp) / "input.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(CLIP),
                    "-vf", "fps=15", "-an", "-c:v", "libx264", "-crf", "12", "-preset",
                    "veryfast", str(out)], check=True)
    return out


def _run_camera_thread(cm, inp, det, settings, ev_dir):
    """A real CameraThread on a file: camera, clock (14:00) and server stubbed."""
    real_cv2, posts = cm.cv2, []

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

    old = (cm.cv2, cm.datetime, cm.EVENT_DIR, cm.requests.post)
    cm.cv2, cm.EVENT_DIR, cm.requests.post = CV2Proxy(), str(ev_dir), fake_post
    cm.datetime = types.SimpleNamespace(datetime=PinnedDT)
    try:
        thread = cm.CameraThread({"id": "camtest", "source": str(inp), "fps": 15,
                                  "udp_port": 45999}, det, "http://127.0.0.1:9",
                                 reid_tracker=None, use_optimizer=True, risk_settings=settings)
        thread._no_audio = True
        states, scores = [], []
        step = thread.risk_model.step

        def recording_step(*a, **k):
            r = step(*a, **k)
            states.append(r[0])
            scores.append(thread.risk_model.score)
            return r
        thread.risk_model.step = recording_step
        t0 = time.time()
        thread.run()                                    # in this thread, until end of file
        wall = time.time() - t0
    finally:
        cm.cv2, cm.datetime, cm.EVENT_DIR, cm.requests.post = old
    return states, scores, [p for p in posts if p[0] == "event"], wall


def _runner_states(inp, det, merge_rois, settings):
    """The evaluated node's per-frame logic on the frames the camera thread
    analyses (its first frame only sets the frame size)."""
    import cv2
    import risk_features as rf
    import w3_event_recall as rec
    runner = rec.Runner("REF", 14, 15.0, model=settings)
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
    models = [("original", None)]
    if DEMO_LEARNED.exists():
        models.append(("learned", rm.load_settings(DEMO_LEARNED)))
    with tempfile.TemporaryDirectory() as tmp:
        inp = _input_15fps(tmp)
        for name, settings in models:
            ev = Path(tmp) / f"events_{name}"
            st_cm, sc_cm, posts, wall = _run_camera_thread(cm, inp, det, settings, ev)
            st_ref, sc_ref = _runner_states(inp, det, merge_rois, settings)
            n_on = sum(1 for a, b in zip(["normal"] + st_cm, st_cm)
                       if b == "critical" and a != "critical")
            arcs = check_archives(ev, cm.PRE_EVENT_SECONDS, cm.POST_EVENT_SECONDS)
            jpgs = glob.glob(str(ev / "**" / "*.jpg"), recursive=True)
            n_listed = sum(len(a["onsets"]) for a in arcs)
            print(f"      {name}: {len(st_cm)} frames in {wall:.0f} s, states identical to the "
                  f"evaluated node: {st_cm == st_ref}, CRITICAL onsets {n_on} (listed in "
                  f"archives {n_listed}), archives {len(arcs)} (ok {sum(a['ok'] for a in arcs)}), "
                  f"server posts {len(posts)}, JPEGs {len(jpgs)}")
            assert len(st_cm) == len(st_ref) > 200
            assert st_cm == st_ref
            assert np.max(np.abs(np.array(sc_cm) - np.array(sc_ref))) == 0.0
            # coalesced archives: every onset listed once, its window verified
            assert n_on >= 1 and n_listed == n_on == len(posts) and 1 <= len(arcs) <= n_on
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
