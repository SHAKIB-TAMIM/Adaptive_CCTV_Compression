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

Usage:
  python3 evaluation/node_benchmark.py --out experiments/node_bench_<date> \
      --clip data/thesis_clips/crowd.mp4 --cameras 1,2,4 --duration 60 [--unpaced] \
      [--risk-model risk_model_learned.json] [--detector yolo-onnx] [--preview-every 3]
"""

import argparse
import datetime
import json
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np
import psutil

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


def run(cm, clip, n_cams, duration, unpaced, settings, det, preview_every=1):
    real_cv2 = cm.cv2
    stop_at = [None]
    threads = []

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
    saved = dict(cv2=cm.cv2, datetime=cm.datetime, EVENT_DIR=cm.EVENT_DIR, post=cm.requests.post,
                 jpeg=cm.jpeg_encode_b64, recon=cm.reconstruct_background_with_rois,
                 merge=cm.merge_rois, sleep=cm.time.sleep,
                 alloc=cm.AdaptiveRateAllocator.compute_allocation,
                 preview_n=cm.control.get("PREVIEW_EVERY_N", 1))
    tmp = tempfile.mkdtemp(prefix="node_bench_")
    cm.cv2, cm.EVENT_DIR = CV2Proxy(), tmp
    cm.datetime = types.SimpleNamespace(datetime=PinnedDT)
    cm.requests.post = lambda *a, **k: None
    cm.jpeg_encode_b64 = timer.wrap("preview_jpeg", saved["jpeg"])
    cm.reconstruct_background_with_rois = timer.wrap("compose", saved["recon"])
    cm.merge_rois = timer.wrap("roi_merge", saved["merge"])
    cm.AdaptiveRateAllocator.compute_allocation = timer.wrap("optimizer", saved["alloc"])
    cm.control["PREVIEW_EVERY_N"] = preview_every
    if unpaced:
        cm.time = types.SimpleNamespace(**{k: getattr(time, k) for k in ("time", "perf_counter", "monotonic")},
                                        sleep=lambda s: None)
    det_wrapped = types.SimpleNamespace(detect=timer.wrap("detect", det.detect))
    try:
        for i in range(n_cams):
            t = cm.CameraThread({"id": f"bench{i}", "source": str(clip), "fps": 15,
                                 "udp_port": 46000 + i}, det_wrapped, "http://127.0.0.1:9",
                                reid_tracker=None, use_optimizer=True, risk_settings=settings)
            t._no_audio = True
            t.risk_model.step = timer.wrap("risk_model", t.risk_model.step)
            t.encoder.write = timer.wrap("stream_write", t.encoder.write)
            threads.append(t)
        proc = psutil.Process()
        proc.cpu_percent(None)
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
        frames = [t.frame_id for t in threads]
    finally:
        cm.cv2, cm.datetime, cm.EVENT_DIR, cm.requests.post = (saved["cv2"], saved["datetime"],
                                                               saved["EVENT_DIR"], saved["post"])
        cm.jpeg_encode_b64, cm.reconstruct_background_with_rois = saved["jpeg"], saved["recon"]
        cm.merge_rois = saved["merge"]
        cm.AdaptiveRateAllocator.compute_allocation = saved["alloc"]
        cm.control["PREVIEW_EVERY_N"] = saved["preview_n"]
        cm.time = time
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
           "risk_model": threads[0].risk_model.name if threads else None}
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--cameras", default="1")
    p.add_argument("--duration", type=float, default=60)
    p.add_argument("--unpaced", action="store_true")
    p.add_argument("--risk-model", default=None)
    p.add_argument("--detector", choices=["yolo", "yolo-onnx"], default="yolo",
                   help="yolo: PyTorch (as evaluated); yolo-onnx: ONNX Runtime")
    p.add_argument("--preview-every", type=int, default=1,
                   help="dashboard preview on every N-th analysed frame (node default 1)")
    a = p.parse_args()
    cm = load_cm()
    from detector import Detector
    from risk_model import load_settings
    det = Detector(model_type=a.detector, model_path=str(ROOT / "models" / "yolov8n.pt"))
    det.detect(np.zeros((480, 640, 3), np.uint8), conf=0.3)     # model warm-up, not timed
    settings = load_settings(a.risk_model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for n in [int(x) for x in a.cameras.split(",")]:
        r = run(cm, Path(a.clip), n, a.duration, a.unpaced, settings, det, max(1, a.preview_every))
        r["clip"] = a.clip
        results.append(r)
        print(json.dumps(r), flush=True)
    load = os.getloadavg()
    (out / "results.json").write_text(json.dumps({"results": results, "loadavg_at_end": load,
                                                  "cpu_count": os.cpu_count()}, indent=1))


if __name__ == "__main__":
    main()
