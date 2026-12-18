#!/usr/bin/env python3
"""
Edge-node real-time benchmark (tasks 4.4 / 4.5 / 4.6).

Runs the real per-camera node (camera_manager.CameraThread: the evaluated
per-frame logic of capture_stream.py through the shared modules) on recorded
clips, with the server, clock and camera stubbed, and measures:

  4.4  per-stage time per analysed frame (detection, risk model, ROI merge,
       background composition, preview JPEG, stream write, archive enqueue),
       achieved analysis FPS, process CPU (% of one core) and peak RSS;
       --unpaced removes the node's 15 fps pacing to measure the maximum rate
  4.6  N cameras (one shared detector, one thread per camera): FPS per camera,
       CPU, RSS; a camera below its target rate is falling behind
  4.5  package energy per analysed frame from Intel RAPL when readable
       (/sys/class/powercap/intel-rapl:0/energy_uj; root-only by default);
       otherwise reported as unavailable (CPU-seconds per frame instead)

Measure on an idle machine: background jobs distort every number here.

Stages also include the rate optimiser (compute_allocation) and frame decode,
which the first version (C61) left in the unaccounted remainder.

What the node stores (2026-12-16): until then every run here timed the node
with its UDP stream only (rate allocator, composed frame, bitrate-controlled
x265), not with the encoder-native ROI recorder that the paper describes.
  (default)              UDP stream only, as in C61 / C62 / C65 / C72 / C77
  --record               UDP stream and ROI recorder
  --record --no-stream   ROI recorder only: the node as described in the paper
--policy v2 (2026-12-17, default) records with hold_recorder and stores events
once, in the clips; --policy v1 is the node of every earlier run. The motion
analysis of v2 is the stage "motion".
recorder_held_s is the time the loops waited for a recorder that was behind
(its raw frames are bounded, roi_recorder.MAX_PENDING_MB).
fps_loop_per_camera counts the time until the loop ends; fps_per_camera (the
older field) also includes the shutdown, when archives and segments finish.
cpu_s_per_frame and cpu_pct_of_one_core cover the node's own process only;
cpu_encoders_s_per_frame adds all ffmpeg children (RUSAGE_CHILDREN).

Usage:
  python3 evaluation/node_benchmark.py --out experiments/node_bench_<date> \
      --clip data/thesis_clips/crowd.mp4 --cameras 1,2,4 --duration 60 [--unpaced] \
      [--risk-model risk_model_learned.json] [--detector yolo-onnx] [--preview-every 3] \
      [--record [--no-stream]] [--policy v1] [--archive-encoder gpu]
"""

import argparse
import datetime
import json
import os
import resource
import shutil
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np
import psutil
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(ROOT / "evaluation"))

RAPL = Path("/sys/class/powercap/intel-rapl:0/energy_uj")


def rapl_uj():
    try:
        return int(RAPL.read_text())
    except (OSError, ValueError):
        return None


def load_cm():
    old = sys.argv
    sys.argv = ["camera_manager"]
    try:
        import camera_manager
    finally:
        sys.argv = old
    return camera_manager


class StageTimer:
    """Wraps callables and sums their wall time per stage (thread-safe)."""

    def __init__(self):
        self.t, self.n, self.lock = {}, {}, threading.Lock()

    def wrap(self, name, fn):
        def inner(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                dt = time.perf_counter() - t0
                with self.lock:
                    self.t[name] = self.t.get(name, 0.0) + dt
                    self.n[name] = self.n.get(name, 0) + 1
        return inner


def recorder_stats(rec_dir):
    """What the ROI recorder wrote: per state, segments, frames, seconds of
    stored video and encode time (one encode at a time per camera)."""
    out = {}
    for f in sorted(Path(rec_dir).glob("*/segments.jsonl")):
        for line in f.read_text().splitlines():
            s = json.loads(line)
            for k in (s["state"],) if s["state"] == "event" else (s["state"], "all"):
                d = out.setdefault(k, {"segments": 0, "frames": 0, "video_s": 0.0, "encode_s": 0.0, "bytes": 0})
                d["segments"] += 1
                d["frames"] += s["frames"]
                d["video_s"] += s["frames"] / s["fps"]
                d["encode_s"] += s.get("encode_s", 0.0)     # v2 encodes as the frames come
                d["bytes"] += s.get("bytes", 0)             # an event's bytes are its clip's
    return {k: {a: round(v, 2) for a, v in d.items()} for k, d in out.items()}


def children_cpu_s():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def run(cm, clip, n_cams, duration, unpaced, settings, det, preview_every=1, record=False, stream=True,
        policy="v2", archive_encoder=None):
    import hold_recorder
    import roi_recorder
    from event_archive import ARCHIVE_ENCODERS
    real_cv2 = cm.cv2
    stop_at = [None]
    threads = []
    ends, pending, cpu_at_end = [], [], []

    class LoopCam:
        """The clip, looped until the measurement ends."""
        def __init__(self, src):
            self.src = src
            self.cap = real_cv2.VideoCapture(str(src))

        def isOpened(self):
            return self.cap.isOpened()

        def read(self):
            t0 = time.perf_counter()
            try:
                return self._read()
            finally:
                dt = time.perf_counter() - t0
                with timer.lock:
                    timer.t["decode"] = timer.t.get("decode", 0.0) + dt
                    timer.n["decode"] = timer.n.get("decode", 0) + 1

        def _read(self):
            if stop_at[0] is not None and time.time() >= stop_at[0]:
                if not ends:
                    ct = proc.cpu_times()
                    cpu_at_end.append(ct.user + ct.system)
                    pending.extend(t.recorder.pending() for t in threads if t.recorder is not None)
                ends.append(time.time())
                for t in threads:
                    t.running = False
                return False, None
            ok, f = self.cap.read()
            if not ok:
                self.cap.release()
                self.cap = real_cv2.VideoCapture(str(self.src))
                ok, f = self.cap.read()
            return ok, f

        def release(self):
            self.cap.release()

    class CV2Proxy:
        VideoCapture = LoopCam

        def __getattr__(self, name):
            return getattr(real_cv2, name)

    class PinnedDT(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 7, 14, 0, 0)

    timer = StageTimer()
    saved = dict(cv2=cm.cv2, datetime=cm.datetime, EVENT_DIR=cm.EVENT_DIR, post=requests.post,
                 preview=cm.preview_b64, recon=cm.reconstruct_background_with_rois,
                 merge=cm.merge_rois, sleep=cm.time.sleep,
                 alloc=cm.AdaptiveRateAllocator.compute_allocation,
                 record=roi_recorder.RoiSegmentRecorder.record, hold=hold_recorder.HoldRecorder.frame,
                 motion=cm.MotionRegions.update, control=dict(cm.control))
    tmp = tempfile.mkdtemp(prefix="node_bench_")
    cm.cv2, cm.EVENT_DIR = CV2Proxy(), tmp
    cm.datetime = types.SimpleNamespace(datetime=PinnedDT)
    requests.post = lambda *a, **k: None
    cm.preview_b64 = timer.wrap("preview", saved["preview"])
    cm.reconstruct_background_with_rois = timer.wrap("compose", saved["recon"])
    cm.merge_rois = timer.wrap("roi_merge", saved["merge"])
    cm.AdaptiveRateAllocator.compute_allocation = timer.wrap("optimizer", saved["alloc"])
    cm.control["PREVIEW_EVERY_N"] = preview_every
    cm.control["STREAM"] = stream
    if record:
        cm.control["RECORD_DIR"] = os.path.join(tmp, "rec")
    cm.control["POLICY"] = policy
    cm.control["ARCHIVE_ENCODER"] = ARCHIVE_ENCODERS[archive_encoder] if archive_encoder else None
    roi_recorder.RoiSegmentRecorder.record = timer.wrap("record", saved["record"])
    hold_recorder.HoldRecorder.frame = timer.wrap("record", saved["hold"])
    cm.MotionRegions.update = timer.wrap("motion", saved["motion"])
    if unpaced:
        cm.time = types.SimpleNamespace(**{k: getattr(time, k) for k in ("time", "perf_counter", "monotonic")},
                                        sleep=lambda s: None)
    det_wrapped = types.SimpleNamespace(detect=timer.wrap("detect", det.detect))
    try:
        for i in range(n_cams):
            t = cm.CameraThread({"id": f"bench{i}", "source": str(clip), "fps": 15,
                                 "udp_port": 46000 + i}, det_wrapped, "http://127.0.0.1:9",
                                use_optimizer=True, risk_settings=settings)
            t._no_audio = True
            t.risk_model.step = timer.wrap("risk_model", t.risk_model.step)
            t.encoder.write = timer.wrap("stream_write", t.encoder.write)
            threads.append(t)
        proc = psutil.Process()
        proc.cpu_percent(None)
        ct = proc.cpu_times()
        cpu0, child0 = ct.user + ct.system, children_cpu_s()
        e0, t0 = rapl_uj(), time.time()
        stop_at[0] = t0 + duration
        for t in threads:
            t.start()
        rss = 0
        while any(t.is_alive() for t in threads):
            rss = max(rss, proc.memory_info().rss)
            time.sleep(0.5)
        wall = time.time() - t0
        cpu = proc.cpu_percent(None)
        e1 = rapl_uj()
        child_cpu = children_cpu_s() - child0
        frames = [t.frame_id for t in threads]
        rec_errors = [e for t in threads if t.recorder is not None for e in t.recorder.errors]
        rec = recorder_stats(os.path.join(tmp, "rec")) if record else None
        clips = list(Path(tmp).glob("*/archive.mp4"))
        clips = {"clips": len(clips), "bytes": sum(c.stat().st_size for c in clips)}
    finally:
        cm.cv2, cm.datetime, cm.EVENT_DIR, requests.post = (saved["cv2"], saved["datetime"],
                                                               saved["EVENT_DIR"], saved["post"])
        cm.preview_b64, cm.reconstruct_background_with_rois = saved["preview"], saved["recon"]
        cm.merge_rois = saved["merge"]
        cm.AdaptiveRateAllocator.compute_allocation = saved["alloc"]
        cm.control.clear()
        cm.control.update(saved["control"])
        roi_recorder.RoiSegmentRecorder.record = saved["record"]
        hold_recorder.HoldRecorder.frame, cm.MotionRegions.update = saved["hold"], saved["motion"]
        cm.time = time
        shutil.rmtree(tmp, ignore_errors=True)      # clips and archives of this run only
    total = sum(frames)
    stages = sum(timer.t.values()) / max(total, 1)
    res = {"cameras": n_cams, "unpaced": unpaced, "wall_s": round(wall, 1),
           "detector": getattr(det, "name", type(det).__name__), "preview_every_n": preview_every,
           "frames": frames, "fps_per_camera": [round(f / wall, 2) for f in frames],
           "cpu_pct_of_one_core": round(cpu, 1), "cpu_s_per_frame": round(cpu / 100 * wall / max(total, 1), 4),
           "rss_peak_mb": round(rss / 2 ** 20, 1),
           "stage_ms_per_frame": {k: round(1e3 * v / max(total, 1), 2) for k, v in sorted(timer.t.items())},
           "unaccounted_ms_per_frame": round(1e3 * (n_cams * wall / max(total, 1) - stages), 2),
           "energy_j_per_frame": round((e1 - e0) / 1e6 / max(total, 1), 4)
           if e0 is not None and e1 is not None and e1 >= e0 else "unavailable (RAPL not readable)",
           "risk_model": threads[0].risk_model.name if threads else None,
           "stores": ("stream + recorder" if stream else "recorder") if record else "stream",
           "policy": policy, "archive_encoder": archive_encoder or ("x264" if policy == "v2" else "x264 CRF 18"),
           "event_clips": clips,
           "loop_s": round(max(ends) - t0, 2),
           "fps_loop_per_camera": [round(f / (max(ends) - t0), 2) for f in frames],
           "cpu_node_s_per_frame": round((cpu_at_end[0] - cpu0) / max(total, 1), 4),
           "cpu_encoders_s_per_frame": round(child_cpu / max(total, 1), 4),
           "shutdown_s": round(wall - (max(ends) - t0), 2),
           "recorder": rec, "recorder_pending_at_stop": pending, "recorder_errors": rec_errors,
           "recorder_held_s": [round(t.recorder.held_s, 2) for t in threads if t.recorder is not None]}
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--cameras", default="1")
    p.add_argument("--duration", type=float, default=60)
    p.add_argument("--unpaced", action="store_true")
    p.add_argument("--risk-model", default=None, help="settings file or 'original'; default: the policy's rule")
    p.add_argument("--detector", choices=["yolo", "yolo-onnx"], default="yolo",
                   help="yolo: PyTorch (as evaluated); yolo-onnx: ONNX Runtime")
    p.add_argument("--preview-every", type=int, default=1,
                   help="dashboard preview on every N-th analysed frame (node default 1)")
    p.add_argument("--record", action="store_true", help="run the encoder-native ROI recorder")
    p.add_argument("--no-stream", action="store_true", help="no UDP stream (needs --record)")
    p.add_argument("--policy", choices=["v1", "v2"], default="v2", help="recording policy of the node")
    p.add_argument("--archive-encoder", choices=["x264", "gpu"], default=None, help="event clips (policy v2)")
    a = p.parse_args()
    if a.no_stream and not a.record:
        p.error("--no-stream needs --record")
    cm = load_cm()
    from detector import Detector
    from risk_model import settings_for
    det = Detector(model_type=a.detector, model_path=str(ROOT / "models" / "yolov8n.pt"))
    det.detect(np.zeros((480, 640, 3), np.uint8), conf=0.3)     # model warm-up, not timed
    settings = settings_for(a.risk_model, a.policy, 15)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for n in [int(x) for x in a.cameras.split(",")]:
        r = run(cm, Path(a.clip), n, a.duration, a.unpaced, settings, det, max(1, a.preview_every),
                record=a.record, stream=not a.no_stream, policy=a.policy, archive_encoder=a.archive_encoder)
        r["clip"] = a.clip
        results.append(r)
        print(json.dumps(r), flush=True)
    load = os.getloadavg()
    (out / "results.json").write_text(json.dumps({"results": results, "loadavg_at_end": load,
                                                  "cpu_count": os.cpu_count()}, indent=1))


if __name__ == "__main__":
    main()
