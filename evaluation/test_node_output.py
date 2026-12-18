#!/usr/bin/env python3
"""Tests for what a node sends, stores and deletes: the single stream
(encoder_output), file numbers and the disk limit (hold_recorder), messages to
the server (server_link), cameras that drop out (camera_source) and a clean stop
(camera_manager, SIGTERM).

Run: python3 evaluation/test_node_output.py      (pytest also works)
Needs ffmpeg with libx265 and libx264; the GPU case is skipped without a graphics
device, the last test without models/. Uses a temp dir; ~1 min.
"""
import http.server
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "edge-node"))

import camera_source  # noqa: E402
import event_archive as ea  # noqa: E402
import server_link  # noqa: E402
from encoder_output import udp_url  # noqa: E402
from hold_recorder import HoldRecorder  # noqa: E402
from temporal_policy import POLICIES  # noqa: E402

W, H, FPS = 320, 240, 10


class Receiver:
    """Keeps every datagram sent to a free UDP port of this machine."""

    def __init__(self):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        self.s.bind(("127.0.0.1", 0))
        self.s.settimeout(0.3)
        self.port, self.data, self.on = self.s.getsockname()[1], bytearray(), True
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while self.on:
            try:
                self.data += self.s.recv(65536)
            except socket.timeout:
                continue

    def stop(self, path):
        time.sleep(0.5)
        self.on = False
        self.t.join()
        self.s.close()
        Path(path).write_bytes(self.data)
        return path


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _scene(n, size=(W, H), seed=1):
    w, h = size
    rng = np.random.default_rng(seed)
    bg = cv2.GaussianBlur((rng.random((h, w, 3)) * 255).astype(np.uint8), (0, 0), 3)
    out = []
    for i in range(n):
        f = bg.copy()
        x = (7 * i) % (w - 40)
        f[60:140, x:x + 40] = (30, 60, 200)
        out.append(f)
    return out


def _pictures(path):
    """MD5 of every decoded picture."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v", "-pix_fmt", "yuv420p", "-f", "framemd5",
                          "-"], capture_output=True, text=True, check=True).stdout
    return [x.split(",")[-1].strip() for x in out.splitlines() if x and x[0] != "#"]


def _lines(d):
    return [json.loads(x) for x in open(os.path.join(d, "segments.jsonl"))]


def _record(d, frames, state="alert", **kw):
    rec = HoldRecorder(str(d), FPS, (W, H), **kw)
    for i, f in enumerate(frames):
        rec.frame(state, f, t=100.0 + i / FPS, frame_id=i, whole=True)
    rec.close()
    assert not rec.errors, rec.errors
    return _lines(d)


def _archive(d, frames, **kw):
    arc = ea.EventArchive(str(d), {"event_id": "event_1", "camera_id": "c"}, fps=FPS, size=(W, H), **kw)
    for i, f in enumerate(frames):
        arc.add(f, {"frame_id": i, "t": 100.0 + i / FPS, "rois": []}, "post")
    arc.close()
    assert arc.join(120) and arc.status == "complete", (arc.status, arc.error)
    return arc


# ── one stream ───────────────────────────────────────────────────────────
def test_the_sent_stream_is_the_stored_one():
    """The recorder's and the clips' packets arrive at the UDP port as they are in
    the file, and the file is the one that is written without a receiver."""
    tmp, frames = Path(tempfile.mkdtemp(prefix="one_stream_")), _scene(45)

    plain = tmp / "plain"
    rx, sent = Receiver(), tmp / "sent"
    a, b = _record(plain, frames)[0], _record(sent, frames, send_to=udp_url(rx.port))[0]
    ts = rx.stop(tmp / "recorder.ts")
    want = _pictures(plain / a["file"])
    assert len(want) == 45 and _pictures(sent / b["file"]) == want and _pictures(ts) == want
    assert abs(a["bytes"] - b["bytes"]) < 200, (a["bytes"], b["bytes"])

    encoders = {"x264": None, "v2": ea.ARCHIVE_ENCODERS["x264"]}
    if os.path.exists(ea.ARCHIVE_ENCODERS["gpu"]["device"]):
        encoders["gpu"] = ea.ARCHIVE_ENCODERS["gpu"]
    for name, enc in encoders.items():
        rx = Receiver()
        one = _archive(tmp / f"{name}_plain", frames, encoder=enc)
        two = _archive(tmp / f"{name}_sent", frames, encoder=enc, send_to=udp_url(rx.port))
        ts = rx.stop(tmp / f"{name}.ts")
        want = _pictures(Path(one.dir) / ea.CLIP)
        assert len(want) == 45 and _pictures(Path(two.dir) / ea.CLIP) == want, name
        assert _pictures(ts) == want, f"{name}: received {len(_pictures(ts))} pictures"
        assert two.fell_back == one.fell_back and ea.verify_archive(two.dir)[0], name


def test_little_is_sent_beside_the_video():
    """A quiet camera (2 fps, nothing moves): the container must not cost more than
    the video. A receiver that joins late starts at the next key frame."""
    tmp, f = Path(tempfile.mkdtemp(prefix="one_stream_")), _scene(1)[0]
    rx = Receiver()
    rec = HoldRecorder(str(tmp / "rec"), 15, (W, H), policy={**POLICIES["v2"], "gop_s": {"normal": 4.0}}, send_to=udp_url(rx.port))
    for i in range(15 * 20):
        rec.frame("normal", f, t=100.0 + i / 15, frame_id=i)
    rec.close()
    ts = rx.stop(tmp / "x.ts")
    video = sum(s["bytes"] for s in _lines(tmp / "rec"))
    frames = sum(s["frames"] for s in _lines(tmp / "rec"))
    assert len(rx.data) < video + frames * 2 * 188 + 8000, (len(rx.data), video, frames)
    late = tmp / "late.ts"
    late.write_bytes(bytes(rx.data[len(rx.data) // 2 // 188 * 188:]))
    assert 0 < len(_pictures(late)) < len(_pictures(ts)) <= frames


def test_a_receiver_that_is_not_there_costs_nothing():
    """Nobody listens, or the address does not exist: the file is complete."""
    tmp, frames = Path(tempfile.mkdtemp(prefix="one_stream_")), _scene(20)
    for k, url in enumerate((udp_url(_free_port()), "udp://no-such-host.invalid:1234?pkt_size=1316")):
        line = _record(tmp / f"rec{k}", frames, send_to=url)[0]
        assert line["frames"] == 20 and len(_pictures(tmp / f"rec{k}" / line["file"])) == 20, url
        arc = _archive(tmp / f"arc{k}", frames, encoder=ea.ARCHIVE_ENCODERS["x264"], send_to=url)
        assert len(_pictures(Path(arc.dir) / ea.CLIP)) == 20 and ea.verify_archive(arc.dir)[0], url


def test_clips_are_not_sent_in_a_privacy_mode():
    """A clip holds the original pixels. With `private` set it is stored and not
    sent; a clip that is being sent ends at that frame and goes on in a new one."""
    tmp, frames = Path(tempfile.mkdtemp(prefix="private_")), _scene(60)
    rx = Receiver()
    rec = ea.EvidenceRecorder(str(tmp / "ev"), "c", 1.0, 3.0, FPS, encoder=ea.ARCHIVE_ENCODERS["x264"], send_to=udp_url(rx.port))
    recording = []
    for i, f in enumerate(frames):
        rec.private = 20 <= i < 40                              # switched on while the first clip is sent
        if i in (5, 45):
            rec.onset({"event_id": f"event_{i}", "onset_frame_id": i, "onset_t": i / FPS}, [], (W, H), i / FPS)
        rec.frame(f, {"frame_id": i, "t": i / FPS, "rois": []}, i / FPS)
        recording.append(rec.recording)
    rec.close()
    assert not rec.join(60)
    ts = rx.stop(tmp / "x.ts")
    clips = sorted((tmp / "ev").glob("*/" + ea.CLIP))
    ids = [[x["frame_id"] for x in ea.read_frames(str(c.parent))] for c in clips]
    assert [c.parent.name for c in clips] == ["event_45", "event_5", "event_5_part2"], clips
    assert ids == [list(range(45, 60)), list(range(5, 20)), list(range(20, 36))], ids
    assert recording[5:20] == ["event_5"] * 15 and recording[20:45] == [None] * 25 and recording[45] == "event_45"
    sent = [p for c in (clips[1], clips[0]) for p in _pictures(c)]
    got = _pictures(ts)
    assert set(got) <= set(sent) and not set(got) & set(_pictures(clips[2])), "original pixels were sent"
    assert len(got) >= 15


def test_directory_names_with_special_characters():
    """The file name is part of ffmpeg's list of outputs, where | [ ] ' \\ mean something."""
    tmp, frames = Path(tempfile.mkdtemp(prefix="one_stream_")), _scene(12)
    for k, name in enumerate(("it's a [gate] | 2", "back\\slash:colon,comma;", "%d %03d")):
        line = _record(tmp / name, frames, send_to=udp_url(_free_port()))[0]
        assert len(_pictures(tmp / name / line["file"])) == 12, name


# ── file numbers and disk limit ──────────────────────────────────────────
def test_a_restarted_node_goes_on_with_the_next_number():
    d = Path(tempfile.mkdtemp(prefix="numbers_"))
    for run in range(3):
        _record(d, _scene(12, seed=run))
    files = [x["file"] for x in _lines(d)]
    assert files == ["seg_000000_alert.mp4", "seg_000001_alert.mp4", "seg_000002_alert.mp4"], files
    assert len(set(x["sha256"] for x in _lines(d))) == 3 and all((d / f).exists() for f in files)
    for f in files:                              # deleted files keep their numbers
        (d / f).unlink()
    assert _record(d, _scene(12))[-1]["file"] == "seg_000003_alert.mp4"


def test_the_disk_limit_deletes_the_oldest_files_and_nothing_else():
    d = Path(tempfile.mkdtemp(prefix="limit_"))
    other = [d / "notes.txt", d / "event_1_clip.mp4", d / "2026-12-01" / "frames" / "frame_1.jpg"]
    for f in other:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 50_000)
    size = _record(d, _scene(12))[0]["bytes"]
    for k in range(4):                           # room for about three files
        _record(d, _scene(12), keep_gb=3.5 * size / 1e9)
    left = sorted(f.name for f in d.glob("seg_*.mp4"))
    assert left == [f"seg_{k:06d}_alert.mp4" for k in (2, 3, 4)], left
    gone = [n for x in _lines(d) for n in x.get("deleted", [])]
    assert gone == ["seg_000000_alert.mp4", "seg_000001_alert.mp4"], gone
    assert all(f.exists() for f in other)
    _record(d, _scene(12), keep_gb=1e-9)         # less than one file: the newest stays
    assert [f.name for f in d.glob("seg_*.mp4")] == ["seg_000005_alert.mp4"]


# ── messages to the server ───────────────────────────────────────────────
class Server:
    """An HTTP server that can be slow or refuse; keeps what it accepted."""

    def __init__(self, delay=0.0, port=0):
        me = self
        self.got, self.delay = [], delay

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                time.sleep(me.delay)
                me.got.append((self.path, body))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *a):
                pass
        self.http = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def stop(self):
        self.http.shutdown()
        self.http.server_close()


def test_a_slow_server_does_not_hold_the_loop():
    srv = Server(delay=0.3)
    link, t0 = server_link.ServerLink(srv.url + "/"), time.perf_counter()
    for i in range(5):
        link.post("/heatmap", {"i": i})
    assert time.perf_counter() - t0 < 0.05
    assert link.flush(10) and srv.got == [("/heatmap", {"i": i}) for i in range(5)], srv.got
    srv.stop()


def test_waiting_messages_are_bounded_and_events_are_kept():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    old, server_link.RETRY_S = server_link.RETRY_S, 0.2
    try:
        link = server_link.ServerLink(f"http://127.0.0.1:{port}")          # nobody there yet
        link.post("/event", {"event": 0}, keep=True)
        time.sleep(0.5)                                                    # it is being tried
        for i in range(200):
            link.post("/heatmap", {"i": i})
        for k in range(1, 4):
            link.post("/event", {"event": k}, keep=True)
        assert len(link._q) <= server_link.MAX_WAITING and link.dropped >= 150, (len(link._q), link.dropped)
        srv = Server(port=port)                                            # the server comes back
        end = time.time() + 20
        while time.time() < end and sum(p == "/event" for p, _ in srv.got) < 4:
            time.sleep(0.1)
        assert [b["event"] for p, b in srv.got if p == "/event"] == [0, 1, 2, 3], srv.got
        maps = [b["i"] for p, b in srv.got if p == "/heatmap"]
        assert maps == sorted(maps) and maps and maps[-1] == 199           # the newest ones are kept
        srv.stop()
    finally:
        server_link.RETRY_S = old


def test_shutdown_does_not_wait_for_a_missing_server():
    link = server_link.ServerLink("http://127.0.0.1:9")
    link.post("/event", {"event": 1}, keep=True)
    t0 = time.time()
    link.flush(1.0)
    assert time.time() - t0 < 3


# ── cameras that drop out ─────────────────────────────────────────────────
class Capture:
    """A camera whose pictures come from a list; None = no picture."""

    def __init__(self, pictures):
        self.pictures, self.released = list(pictures), False

    def isOpened(self):
        return bool(self.pictures)

    def read(self):
        f = self.pictures.pop(0) if self.pictures else None
        return f is not None, f

    def release(self):
        self.released = True


def _camera(source, captures):
    opened = []

    def open_(src):
        opened.append(Capture(captures.pop(0) if captures else []))
        return opened[-1]
    return camera_source.CameraSource(source, open_, "gate"), opened


def test_a_camera_that_drops_out_is_opened_again():
    old = camera_source.LOST_S, camera_source.RETRY_S, camera_source.RETRY_MAX_S
    camera_source.LOST_S, camera_source.RETRY_S, camera_source.RETRY_MAX_S = 0.2, 0.1, 0.2
    try:
        a, turned = np.full((24, 32, 3), 50, np.uint8), np.full((32, 24, 3), 90, np.uint8)
        # one missing picture is nothing; then it is gone, twice in vain, and back, turned
        cam, opened = _camera("http://phone/video", [[a, None, a], [], [], [turned] * 3])
        assert cam.is_open() and cam.read() is a and cam.read() is None and cam.read() is a and len(opened) == 1
        t0 = time.time()
        f = cam.first(lambda: time.time() - t0 < 5)
        assert f is not None and f.shape == a.shape and f.mean() == 90, "back, in the size of before"
        assert len(opened) == 4 and all(c.released for c in opened[:3]) and not opened[3].released
        assert time.time() - t0 > 0.4
        # off at the start
        cam, opened = _camera("http://phone/video", [[], [], [a]])
        assert not cam.is_open() and cam.first(lambda: True) is a and len(opened) == 3
        cam, opened = _camera("0", [])
        assert cam.source == 0 and cam.live and cam.first(lambda: False) is None
        # a file that has ended, or is not there
        for src in (__file__, "no_such_file.mp4"):
            cam, opened = _camera(src, [[a]])
            assert cam.first(lambda: True) is a and cam.first(lambda: True) is None
            time.sleep(0.3)
            assert cam.read() is None and len(opened) == 1
    finally:
        camera_source.LOST_S, camera_source.RETRY_S, camera_source.RETRY_MAX_S = old


# ── clean stop ───────────────────────────────────────────────────────────
NODE = """
import sys, types
sys.path.insert(0, {node!r})
import camera_manager as cm
cm.sio = types.SimpleNamespace(connect=lambda *a, **k: None, emit=lambda *a, **k: None, disconnect=lambda: None)
box = [{{"bbox": [100, 60, 160, 200], "priority": "high", "class": 0, "conf": 0.9}}]
cm.audio_term = lambda a: 0.30                  # person + loud sound: CRITICAL at any hour
_init = cm.CameraThread.__init__
def _loud(self, *a, **k):                       # the sound counts only while it is heard
    _init(self, *a, **k)
    self.audio_risk, self.audio_until = 1.0, float("inf")
cm.CameraThread.__init__ = _loud
cm.Detector = lambda **k: types.SimpleNamespace(detect=lambda f, conf=0.3: [dict(b) for b in box])
sys.argv = ["camera_manager.py"] + {args!r}
cm.main()
"""


def test_a_stop_signal_finishes_the_files():
    """SIGTERM (stop.sh, a shutdown) while an event clip is open: the clip gets its
    manifest, the recording its last line, and the process ends by itself."""
    tmp = Path(tempfile.mkdtemp(prefix="stop_"))
    clip = tmp / "clip.mp4"
    out = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))
    for f in _scene(900):
        out.write(f)
    out.release()
    (tmp / "cameras.yaml").write_text(json.dumps({"cameras": [
        {"id": "gate", "source": str(clip), "fps": 15, "udp_port": _free_port(), "enabled": True}]}))
    args = ["--config", str(tmp / "cameras.yaml"), "--record-dir", str(tmp / "rec"),
            "--server", "http://127.0.0.1:9", "--risk-model", "original"]
    log = open(tmp / "log.txt", "w")
    p = subprocess.Popen([sys.executable, "-u", "-c", NODE.format(node=str(ROOT / "edge-node"), args=args)], stdout=log,
                         stderr=subprocess.STDOUT, env={**os.environ, "CCTV_EVENT_DIR": str(tmp / "events")})
    try:
        end = time.time() + 60
        while time.time() < end and not list((tmp / "events").glob("*/archive.mp4")):
            time.sleep(0.2)
            assert p.poll() is None, (tmp / "log.txt").read_text()[-800:]
        time.sleep(3)
        p.send_signal(signal.SIGTERM)
        time.sleep(0.3)
        p.send_signal(signal.SIGTERM)                # a second one must not cut it short
        code, text = p.wait(60), (tmp / "log.txt").read_text()
        # the second signal may meet a process that has finished and is leaving
        assert code == 0 or (code == -signal.SIGTERM and text.endswith("Camera manager stopped.\n")), (code, text[-500:])
    finally:
        p.kill()
    evs = list((tmp / "events").iterdir())
    assert len(evs) == 1
    doc = json.load(open(evs[0] / ea.EVENT))
    assert doc["status"] == "complete" and doc["post_truncated"] and ea.verify_archive(str(evs[0]))[0], doc
    frames = ea.read_frames(str(evs[0]))
    assert len(_pictures(evs[0] / ea.CLIP)) == len(frames) > 15
    last = _lines(tmp / "rec" / "gate")[-1]
    assert last["archive"] == evs[0].name and last["last_frame_id"] == frames[-1]["frame_id"], last
    assert "Camera manager stopped" in text


if __name__ == "__main__":
    only = sys.argv[1:]
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn) and (not only or any(o in name for o in only)):
            t0 = time.time()
            try:
                fn()
                print(f"PASS {name} ({time.time() - t0:.1f}s)", flush=True)
            except Exception as e:                       # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {str(e)[:600]}", flush=True)
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
