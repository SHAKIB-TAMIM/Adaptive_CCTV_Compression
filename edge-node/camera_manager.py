#!/usr/bin/env python3
"""
camera_manager.py — Multi-camera capture manager (the node start.sh launches).
Manages N concurrent camera capture threads, each with its own:
  - Video capture (USB, RTSP or IP-webcam URL)
  - YOLOv8 object detector (shared model)
  - Risk model: risk score + NORMAL/ALERT/CRITICAL state machine
    (risk_model.RiskModel; original model, or a calibrated one with
    --risk-model), plus the camera's audio risk (YAMNet)
  - FFmpeg H.265 encoder (unique UDP port), decimated per state (W3)
  - Time-based pre-event buffer and video archives of CRITICAL events,
    coalesced when windows overlap (event_archive.EvidenceRecorder,
    hash-chained)

Per camera, the analysis (scene change, CLAHE + detection every 3rd frame,
ROI merge/TTL, motion fallback), risk model, event evidence and stored-
stream policy are those of the single-camera node edge-node/capture_stream.py
(the node all evaluations use), through the same shared modules
(risk_model, temporal_policy, event_archive); evaluation/test_camera_manager.py
checks that the two give the same states. On top: audio risk, cross-camera
ReID, PTZ tracking, dashboard preview and heatmap.

Single Socket.IO connection to server, frames tagged with camera_id.
Usage:
  python camera_manager.py --config ../configs/cameras.yaml [--risk-model risk_model_learned.json]
"""
import cv2
import time
import base64
import socketio
from io import BytesIO
from PIL import Image
import numpy as np
import requests
import argparse
import sys
import os
import subprocess
import yaml
import datetime
import collections
import json
import re
import threading
from detector import LOW_LIGHT_MEAN, Detector, low_light_enhance
from event_archive import EvidenceRecorder
from risk_model import RiskModel, load_settings
from temporal_policy import (STATE_NORMAL, STATE_ALERT, STATE_CRITICAL,
                             LoopPacer, StateFrameDecimator, TimeWindowBuffer,
                             state_gop, state_output_fps, state_size)
from reid_tracker import ReidTracker
from ptz_controller import PtzController

try:
    from audio_monitor import AudioMonitor
    _HAVE_AUDIO = True
except ImportError:
    _HAVE_AUDIO = False
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluation.rate_allocator import RateAllocator, RegionOfInterest

_camera_threads = []  # Global list of CameraThread instances (for Socket.IO handlers)


class AdaptiveRateAllocator:
    def __init__(self, total_budget_kbps=2000, fps=15, resolution=(640, 480)):
        self.budget = total_budget_kbps
        self.fps = fps
        self.resolution = resolution
        self.allocator = RateAllocator(
            total_budget_kbps=total_budget_kbps,
            fps=fps,
            resolution=resolution,
        )

    def update_budget(self, new_budget_kbps):
        if abs(new_budget_kbps - self.budget) > 10:
            self.budget = new_budget_kbps
            self.allocator = RateAllocator(
                total_budget_kbps=new_budget_kbps,
                fps=self.fps,
                resolution=self.resolution,
            )

    def compute_allocation(self, rois, frame, risk_state):
        region_rois = []
        for r in rois:
            region_rois.append(RegionOfInterest(
                bbox=r["bbox"],
                priority=r.get("priority", "medium"),
                track_id=r.get("track_id"),
            ))
        result = self.allocator.allocate(region_rois, frame, risk_state)
        return {
            "target_bitrate": result["total_kbps"],
            "bg_scale": result["bg_scale"],
            "bg_quality": result["bg_quality"],
            "roi_quality": self._aggregate_roi_quality(result["rois"]),
            "lambda": result["lambda"],
            "efficiency": result["efficiency"],
            "rois": result["rois"],
        }

    def _aggregate_roi_quality(self, roi_allocations):
        if not roi_allocations:
            return 90
        qualities = [r["quality"] for r in roi_allocations]
        return int(max(qualities))

    def update_resolution(self, w, h):
        self.resolution = (w, h)
        self.allocator = RateAllocator(
            total_budget_kbps=self.budget,
            fps=self.fps,
            resolution=(w, h),
        )

DEFAULT_SERVER = "http://127.0.0.1:5000"
NAMESPACE = "/stream"

sio = socketio.Client(reconnection=True, reconnection_attempts=0, reconnection_delay=1)

control = {
    "BG_SCALE": 0.5,
    "BG_QUALITY": 20,
    "ROI_QUALITY": 90,
    "DETECT_EVERY_N": 3,
    "PRIVACY_BLUR": False,
    "ETHICAL_MODE": False,
    "MASK_FACES": False,
    "CODEC": "libx265",
    "BITRATE": 2000,
    "PREVIEW_EVERY_N": 1,
    "STREAM": True,          # False (--no-stream): record only; no UDP stream, rate allocator
                             # or composed frame (the prototype's pixel-domain path)
}

# ── Risk / Event constants ──
# STATE_* names, risk thresholds, state machine and stored-stream policy come
# from the shared modules (temporal_policy, risk_model), as in capture_stream.
# The risk score is no longer EMA-smoothed (it was alpha 0.3 here only): the
# evaluated node, the thesis and the calibration all use the raw score, and
# hysteresis / calibrated debounce handle jitter.
AUDIO_RISK_WEIGHT = 0.30   # audio (YAMNet) adds up to 0.30 to the original risk

STATE_COMPRESSION = {
    STATE_NORMAL:   {"BG_SCALE": None,  "BG_QUALITY": None, "ROI_QUALITY": None},
    STATE_ALERT:    {"BG_SCALE": 0.75,  "BG_QUALITY": 45,   "ROI_QUALITY": 95},
    STATE_CRITICAL: {"BG_SCALE": 1.0,   "BG_QUALITY": 88,   "ROI_QUALITY": 100},
}

PRE_EVENT_SECONDS = 15   # seconds of original frames before a CRITICAL onset
POST_EVENT_SECONDS = 10  # seconds after it

EVENT_DIR = os.path.join(os.path.dirname(__file__), "..", "server", "events")


class CodecEncoder:
    """Per-camera FFmpeg encoder of the streamed video (UDP, MPEG-TS)."""
    def __init__(self, camera_id, udp_port):
        self.camera_id = camera_id
        self.udp_port = udp_port
        self.process = None
        self.enabled = True        # False: keep the state's size / fps / GOP, start no encoder
        self.current_state = None
        self.src_size = None
        self.current_w = 0
        self.current_h = 0
        self.current_gop = 120
        self.current_fps = 15
        self.current_codec = "libx265"
        self.current_bitrate = 2000
        self.current_x265_params = None
        self.lock = threading.Lock()

    def start(self, w, h, fps, codec, bitrate, gop_size=None, x265_params=None):
        self.stop()
        with self.lock:
            self.current_w = w
            self.current_h = h
            self.current_fps = fps
            self.current_codec = codec
            self.current_bitrate = bitrate
            self.current_x265_params = x265_params
            if gop_size is None:
                gop_size = fps * 2
            self.current_gop = gop_size

            if not self.enabled or codec in ('vvc_test', 'neural_test'):
                return

            preset = 'fast' if codec in ['libx265', 'libx264', 'libsvtav1'] else 'p1'
            keyint_min = max(1, gop_size // 2)
            cmd = [
                'ffmpeg', '-y',
                '-f', 'rawvideo', '-vcodec', 'rawvideo',
                '-s', f"{w}x{h}", '-pix_fmt', 'bgr24',
                '-r', str(fps), '-i', '-',
                '-c:v', codec,
                '-preset', preset,
                '-b:v', f"{bitrate}k",
                '-maxrate', f"{int(bitrate*1.5)}k",
                '-bufsize', f"{bitrate*2}k",
                '-g', str(gop_size),
                '-keyint_min', str(keyint_min),
                *(['-x265-params', x265_params] if x265_params and codec == 'libx265' else []),
                '-f', 'mpegts',
                f'udp://127.0.0.1:{self.udp_port}'
            ]
            print(f"[{self.camera_id}] FFmpeg start: port={self.udp_port}")
            self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def apply_state(self, state, native_fps, src_size=None):
        """W3, as capture_stream's CodecManager.apply_state: one encoder restart
        per state change, with the state's stored size (source aspect, never
        upscaled), output frame rate (native / integer stride) and GOP in
        seconds (NORMAL ~10 s with scenecut off). Frames are decimated to that
        rate by the caller (StateFrameDecimator)."""
        if src_size:
            self.src_size = src_size
        w, h = state_size(state, *self.src_size)
        fps = state_output_fps(native_fps, state)
        gop = state_gop(native_fps, state)
        x265 = "scenecut=0" if state == STATE_NORMAL else None
        if (state == self.current_state and w == self.current_w and h == self.current_h
                and gop == self.current_gop and abs(fps - self.current_fps) < 1e-6):
            return
        print(f"[{self.camera_id}] state={state}: {w}x{h} @ {fps:.2f} fps, GOP {gop}")
        self.current_state = state
        self.start(w, h, fps, self.current_codec, self.current_bitrate,
                   gop_size=gop, x265_params=x265)

    def write(self, frame_bytes):
        if self.process and self.process.poll() is None:
            try:
                with self.lock:
                    self.process.stdin.write(frame_bytes)
            except Exception:
                pass

    def stop(self):
        with self.lock:
            if self.process is not None:
                try:
                    self.process.stdin.close()
                    self.process.wait(timeout=2)
                except Exception:
                    try:
                        self.process.kill()
                    except Exception:
                        pass
                self.process = None


def audio_term(audio_risk):
    """The audio contribution to a camera's original risk (0 .. 0.30)."""
    return AUDIO_RISK_WEIGHT * min(max(float(audio_risk), 0.0), 1.0)


def post_event(server_url, payload):
    """Notify the server of a CRITICAL event. A failed post must not stop
    the camera loop (it used to end the camera thread)."""
    try:
        requests.post(f"{server_url.rstrip('/')}/event", json=payload, timeout=2)
    except Exception as e:
        print(f"[{payload.get('camera_id', '?')}] event post error: {e}")


class CameraThread(threading.Thread):
    """Manages a single camera: capture, detect, risk, evidence, compress, stream.

    Per frame, as capture_stream.main: scene change, CLAHE + detection, ROI
    merge/TTL, motion fallback, RiskModel step, event archives, W3 stream
    decimation. Extra here: audio risk, ReID, PTZ, dashboard preview."""
    def __init__(self, cam_cfg, detector, server_url, reid_tracker=None, use_optimizer=True,
                 risk_settings=None):
        super().__init__(daemon=True)
        self.cam_cfg = cam_cfg
        self.camera_id = cam_cfg["id"]
        self.server_url = server_url
        self.detector = detector
        self.reid_tracker = reid_tracker
        self.encoder = CodecEncoder(self.camera_id, cam_cfg.get("udp_port", 1234))
        self.target_fps = cam_cfg.get("fps", 15)
        self.running = True
        self.use_optimizer = use_optimizer

        # PTZ controller (optional)
        ptz_config = cam_cfg.get("ptz")
        self.ptz = PtzController(ptz_config) if ptz_config and ptz_config.get("protocol") != "none" else None

        # Risk score + state machine (original unless calibrated settings are given)
        self.risk_model = RiskModel(risk_settings, fps=self.target_fps)
        self.surveillance_state = STATE_NORMAL
        # W3: analysis runs at the full loop rate; only the streamed video is
        # decimated per state
        self.decimator = StateFrameDecimator(self.target_fps)
        # time-bounded, full-rate pre-event buffer of original frames; frame
        # cap = 2x nominal as a memory guard
        self.pre_event_buffer = TimeWindowBuffer(PRE_EVENT_SECONDS,
                                                 max_frames=2 * PRE_EVENT_SECONDS * self.target_fps)
        # one archive open at a time; a re-trigger extends it, never truncates
        self.evidence = None      # EvidenceRecorder (coalesced event archives), set in run()
        self.recorder = None      # RoiSegmentRecorder (--record-dir), set in run()
        self._event_tag = re.sub(r"[^A-Za-z0-9_-]", "_", str(self.camera_id))
        self.prev_frame_gray = None
        self.temporal_rois = []
        self.roi_ttl = 30

        self.frame_id = 0
        self.audio_risk = 0.0  # Updated by AudioMonitor
        self.audio_monitor = None

    def run(self):
        source = self.cam_cfg["source"]
        try:
            src_int = int(source)
        except ValueError:
            src_int = None
        src_actual = src_int if src_int is not None else source

        cap = cv2.VideoCapture(src_actual)
        if not cap.isOpened():
            print(f"[{self.camera_id}] ✗ Cannot open camera source: {source}")
            if src_int is not None:
                print(f"  → Check if camera device {src_int} exists: ls /dev/video*")
                print(f"  → Check if camera is in use by another app")
            else:
                print(f"  → Check if URL is reachable: curl -s {source}")
                print(f"  → Ensure IP Webcam app is running on the phone")
            return

        ret, frame = cap.read()
        if not ret:
            print(f"[{self.camera_id}] ✗ Camera opened but cannot read frames from: {source}")
            print(f"  → Camera may be initializing, try again in a few seconds")
            cap.release()
            return

        h, w = frame.shape[:2]
        self.encoder.current_codec = control['CODEC']
        self.encoder.current_bitrate = control['BITRATE']
        stream = bool(control.get('STREAM', True))
        self.encoder.enabled = stream
        self.encoder.apply_state(STATE_NORMAL, self.target_fps, src_size=(w, h))
        # 2.6, as capture_stream: the stored stream as encoder-native ROI segments
        if control.get('RECORD_DIR'):
            from roi_recorder import RoiSegmentRecorder
            self.recorder = RoiSegmentRecorder(os.path.join(control['RECORD_DIR'], self._event_tag))
            self.recorder.set_state(STATE_NORMAL, self.encoder.current_w, self.encoder.current_h,
                                    self.encoder.current_fps, self.encoder.current_gop)
        print(f"[{self.camera_id}] Started: {source} -> UDP port {self.encoder.udp_port} "
              f"| risk model: {self.risk_model.describe()}")

        # Start audio monitor (if available and not disabled)
        if _HAVE_AUDIO and not getattr(self, '_no_audio', False):
            try:
                yamnet_path = None
                for p in ["/tmp/yamnet_model/1.tflite",
                          os.path.join(os.path.dirname(__file__), "models", "yamnet.tflite")]:
                    if os.path.exists(p):
                        yamnet_path = p
                        break
                self.audio_monitor = AudioMonitor(
                    self.server_url, self.camera_id,
                    yamnet_model_path=yamnet_path
                )
                audio_thread = threading.Thread(target=self.audio_monitor.run, daemon=True)
                audio_thread.start()
                print(f"[{self.camera_id}] Audio monitor started")
            except Exception as e:
                print(f"[{self.camera_id}] Audio monitor failed: {e}")
                self.audio_monitor = None

        optimizer = AdaptiveRateAllocator(
            total_budget_kbps=control['BITRATE'],
            fps=self.target_fps,
            resolution=(w, h),
        )
        os.makedirs(EVENT_DIR, exist_ok=True)
        self.evidence = EvidenceRecorder(EVENT_DIR, self.camera_id, PRE_EVENT_SECONDS,
                                         POST_EVENT_SECONDS, self.target_fps,
                                         encoder=control.get('ARCHIVE_ENCODER'))

        pacer = LoopPacer(self.target_fps, sleep=lambda s: time.sleep(s))
        try:
            while self.running:
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.05)
                    continue

                self.frame_id += 1
                frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # Scene change (diff only when a previous frame of the same size exists)
                diff = None
                scene_change_score = 0.0
                if self.prev_frame_gray is not None and self.prev_frame_gray.shape == frame_gray.shape:
                    diff = cv2.absdiff(frame_gray, self.prev_frame_gray)
                    # exact integer sum: the value of np.mean(diff), 20 times faster at 1080p
                    scene_change_score = cv2.sumElems(diff)[0] / diff.size / 128.0
                self.prev_frame_gray = frame_gray

                # Detection. Dark frames are enhanced for the detector, and get a
                # lower confidence so weak detections survive
                frame_mean = float(cv2.mean(frame_gray)[0])
                is_low_light = frame_mean < LOW_LIGHT_MEAN
                detect_n = control.get('DETECT_EVERY_N', 3)
                if self.frame_id % max(1, int(detect_n)) == 0:
                    new_rois = self.detector.detect(
                        low_light_enhance(frame, frame_mean) if is_low_light else frame,
                        conf=0.20 if is_low_light else 0.30)
                    self.temporal_rois = merge_rois(self.temporal_rois, new_rois, self.roi_ttl)
                else:
                    self.temporal_rois = [tr for tr in self.temporal_rois if tr["ttl"] > 0]
                    for tr in self.temporal_rois:
                        tr["ttl"] -= 1

                # ── Motion fallback (night/low-light compensation) ──
                if diff is not None and len(self.temporal_rois) == 0 and scene_change_score > 0.10:
                    _, motion_mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                    motion_mask = cv2.erode(motion_mask, None, iterations=1)
                    motion_mask = cv2.dilate(motion_mask, None, iterations=3)
                    contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    motion_rois = []
                    for cnt in contours:
                        if cv2.contourArea(cnt) < 400:
                            continue
                        x, y, cw, ch = cv2.boundingRect(cnt)
                        motion_rois.append({
                            "bbox": [x, y, x + cw, y + ch],
                            "priority": "low",
                            "class": -1,
                        })
                    if motion_rois:
                        self.temporal_rois = merge_rois(self.temporal_rois, motion_rois, self.roi_ttl)

                rois = self.temporal_rois

                # ── Re-ID matching for high-priority ROIs ──
                if self.reid_tracker and len(rois) > 0:
                    now = time.time()
                    for roi in rois:
                        if roi.get("priority") == "high" or roi.get("class") == 0:
                            x1, y1, x2, y2 = roi["bbox"]
                            person_crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                            if person_crop.size > 0:
                                track_id, conf, is_new = self.reid_tracker.match(
                                    self.camera_id, roi["bbox"], person_crop, now
                                )
                                roi["track_id"] = track_id
                                roi["reid_conf"] = round(conf, 3)
                    self.reid_tracker.prune_expired(now)

                # ── PTZ auto-tracking (follow highest-priority person) ──
                if self.ptz:
                    high_rois = [r for r in rois if r.get("priority") == "high"]
                    if high_rois:
                        target = high_rois[0]
                        pan, tilt = self.ptz.center_on_bbox(target["bbox"], w, h)
                        if abs(pan) > 0.05 or abs(tilt) > 0.05:
                            self.ptz.relative_move(pan, tilt, speed=0.3)

                # ── Risk: score + state (risk_model), audio adds to the original risk ──
                frame_area = max(h * w, 1)
                roi_pixels = sum(
                    max(0, r["bbox"][2] - r["bbox"][0]) * max(0, r["bbox"][3] - r["bbox"][1])
                    for r in rois
                )
                motion_area_frac = min(roi_pixels / frame_area, 1.0)
                hour_now = datetime.datetime.now().hour
                audio = audio_term(self.audio_risk)
                self.surveillance_state, prev_state = self.risk_model.step(
                    rois, motion_area_frac, hour_now, scene_change_score, frame_gray, extra_risk=audio)
                risk = self.risk_model.risk
                now_t = time.time()

                # one encoder restart per state change (size, stored fps, GOP)
                if self.surveillance_state != prev_state:
                    self.encoder.current_bitrate = control['BITRATE']
                    self.encoder.apply_state(self.surveillance_state, self.target_fps)
                    if self.recorder:
                        self.recorder.set_state(self.surveillance_state, self.encoder.current_w,
                                                self.encoder.current_h, self.encoder.current_fps,
                                                self.encoder.current_gop)

                # One copy of the original frame per loop, shared by the
                # pre-event buffer and every open event archive.
                frame_keep = frame.copy()
                frame_meta = {"frame_id": self.frame_id, "t": now_t,
                              "rois": [{"bbox": list(r["bbox"]), "priority": r.get("priority")}
                                       for r in rois],
                              "risk": round(risk, 4)}
                if self.risk_model.name != "original":
                    frame_meta["score"] = round(self.risk_model.score, 4)   # CRITICAL score
                if audio:
                    frame_meta["audio_risk"] = round(float(self.audio_risk), 4)

                # Critical event trigger: the onset's pre-event buffer and post
                # window go to the open evidence archive or a new one (coalesced,
                # event_archive.EvidenceRecorder); notify the server
                if prev_state != STATE_CRITICAL and self.surveillance_state == STATE_CRITICAL:
                    event_id = f"event_{int(time.time() * 1000)}_{self._event_tag}"
                    print(f"[{self.camera_id}] CRITICAL: {event_id} risk={risk:.3f}"
                          + ("" if self.risk_model.name == "original"
                             else f" {self.risk_model.name} score={self.risk_model.score:.3f}"))
                    archive_id = self.evidence.onset(
                        {"event_id": event_id, "camera_id": self.camera_id,
                         "onset_frame_id": self.frame_id, "onset_t": now_t, "risk": round(risk, 4),
                         "hour": hour_now, "risk_model": self.risk_model.name,
                         **({} if self.risk_model.name == "original"
                            else {"score": round(self.risk_model.score, 4)}),
                         **({"audio_risk": round(float(self.audio_risk), 4)} if audio else {})},
                        self.pre_event_buffer, (w, h), now_t)
                    post_event(self.server_url, {
                        "camera_id": self.camera_id,
                        "event_id": event_id,
                        "archive_id": archive_id,
                        "risk": round(risk, 4),
                        "state": STATE_CRITICAL,
                        "frame_id": self.frame_id,
                        "hour": hour_now,
                        "num_rois": len(rois),
                        "rois": [{"bbox": r["bbox"], "priority": r.get("priority")} for r in rois]
                    })

                # Post-event frames (time-based, every analysed frame) go to the open archive
                self.evidence.frame(frame_keep, frame_meta, now_t)

                # Compress and encode
                if not stream:
                    eff_bg_scale = 1.0      # no UDP stream to budget
                elif self.use_optimizer:
                    optimizer.update_budget(control['BITRATE'])
                    opt = optimizer.compute_allocation(rois, frame, self.surveillance_state)
                    eff_bg_scale = opt["bg_scale"]
                    control['BITRATE'] = int(opt["target_bitrate"])
                    if self.frame_id % 30 == 0:
                        print(f"[{self.camera_id}] optimizer λ={opt['lambda']:.4f} "
                              f"bitrate={opt['target_bitrate']:.0f}kbps "
                              f"bg_s={eff_bg_scale:.2f} state={self.surveillance_state}")
                else:
                    profile = STATE_COMPRESSION[self.surveillance_state]
                    eff_bg_scale = profile["BG_SCALE"] if profile["BG_SCALE"] is not None else control['BG_SCALE']
                # Composed frame: only the UDP stream and the privacy modes need it
                private = control['PRIVACY_BLUR'] or control['ETHICAL_MODE'] or control['MASK_FACES']
                if stream or private:
                    recon_frame = reconstruct_background_with_rois(
                        frame, rois, eff_bg_scale,
                        control['PRIVACY_BLUR'], control['ETHICAL_MODE'], control['MASK_FACES']
                    )
                else:
                    recon_frame = frame

                # W3: the streamed and the recorded video are decimated per state;
                # analysis is not
                if self.decimator.keep(self.surveillance_state):
                    if stream:
                        out_w = self.encoder.current_w or w
                        out_h = self.encoder.current_h or h
                        if out_w != w or out_h != h:
                            out_frame = cv2.resize(recon_frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                        else:
                            out_frame = recon_frame
                        self.encoder.write(out_frame.tobytes())
                    if self.recorder:
                        # original pixels: region quality is the encoder's job
                        self.recorder.record(recon_frame if private else frame, rois)

                # Rolling pre-event buffer: original frames, every analysed frame,
                # bounded by PRE_EVENT_SECONDS
                self.pre_event_buffer.append(now_t, {"frame": frame_keep, **frame_meta})

                # Dashboard preview, on every PREVIEW_EVERY_N-th analysed frame
                # (default 1: every frame; dashboard only, never stored)
                if self.frame_id % max(1, int(control.get('PREVIEW_EVERY_N', 1))) == 0:
                    vis_frame = recon_frame.copy()
                    for r in rois:
                        x1, y1, x2, y2 = r["bbox"]
                        color = (0, 0, 255) if r.get("priority") == "high" else (0, 255, 0)
                        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(vis_frame, r.get("priority", "ROI"), (x1, y1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    badge_color = {STATE_NORMAL: (0, 180, 0), STATE_ALERT: (0, 165, 255), STATE_CRITICAL: (0, 0, 220)}
                    cv2.rectangle(vis_frame, (8, 8), (180, 34), badge_color[self.surveillance_state], -1)
                    cv2.putText(vis_frame, f"{self.surveillance_state.upper()} risk={risk:.2f}",
                                (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

                    prev_w = max(w * 3 // 4, 640)
                    prev_h = max(h * 3 // 4, 480)
                    vis_b64 = jpeg_encode_b64(cv2.resize(vis_frame, (prev_w, prev_h)), quality=82)

                    msg = {
                        "camera_id": self.camera_id,
                        "frame_id": self.frame_id,
                        "timestamp": time.time(),
                        "frame_mean": round(float(frame_mean), 1),
                        "orig_w": w,
                        "orig_h": h,
                        "vis_frame": vis_b64,
                        "rois": [{"bbox": r["bbox"], "priority": r.get("priority"),
                                  "track_id": r.get("track_id"), "reid_conf": r.get("reid_conf")} for r in rois],
                        "risk": round(risk, 4),
                        "state": self.surveillance_state,
                        "gop_size": self.encoder.current_gop,
                        "res_w": self.encoder.current_w,
                        "res_h": self.encoder.current_h,
                    }
                    try:
                        sio.emit('frame', msg, namespace=NAMESPACE)
                    except Exception:
                        pass

                # Post heatmap data periodically (every 5 frames for smoother heatmap)
                if self.frame_id % 5 == 0:
                    try:
                        # Send up to 50 ROIs for better heatmap coverage
                        hm_rois = [{"bbox": r["bbox"], "priority": r.get("priority")} for r in rois[:50]] if rois else []
                        if hm_rois or self.frame_id % 15 == 0:
                            requests.post(f"{self.server_url.rstrip('/')}/heatmap", json={
                                "camera_id": self.camera_id,
                                "rois": hm_rois,
                                "orig_w": w, "orig_h": h,
                            }, timeout=1)
                    except Exception:
                        pass

                # Loop pacing: analysis always runs at target_fps (W3). The old
                # halving in NORMAL with no ROI also slowed detection and the
                # pre-event buffer (it delayed or missed events in the W3 replay,
                # task 2.15); quiet periods now save on the streamed video only.
                pacer.wait()

        except Exception as e:
            print(f"[{self.camera_id}] Error: {e}")
        finally:
            cap.release()
            self.encoder.stop()
            if self.recorder is not None:
                self.recorder.close()
            # Evidence first: close the open archive (marked truncated) and
            # let every event archive finish encoding.
            if self.evidence is not None:
                self.evidence.close(truncated=True)
                for arc in self.evidence.join(timeout=300):
                    print(f"[{self.camera_id}] event archive {arc.dir}: encode still running at shutdown")

    def request_audio_scan(self, spatial_x, spatial_y):
        """Audio-triggered PTZ pre-positioning (ptz_audio_trigger): turn toward
        the sound's normalised position (0..1, 0 = left / top), with the same
        convention as visual tracking (PtzController.center_on_bbox). Called
        from the Socket.IO thread; a camera without PTZ ignores it."""
        if not self.ptz:
            return
        x = min(max(float(spatial_x), 0.0), 1.0)
        y = min(max(float(spatial_y), 0.0), 1.0)
        pan, tilt = self.ptz.center_on_bbox([x, y, x, y], 1.0, 1.0)
        if pan or tilt:
            self.ptz.relative_move(pan, tilt, speed=0.5)

    def stop(self):
        self.running = False


# ── Shared utility functions ──

def jpeg_encode_b64(bgr_img, quality=80):
    if bgr_img is None or bgr_img.size == 0:
        return ""
    try:
        img_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(img_rgb)
        buff = BytesIO()
        pil.save(buff, format='JPEG', quality=int(quality))
        return base64.b64encode(buff.getvalue()).decode('ascii')
    except Exception:
        return ""


def reconstruct_background_with_rois(frame, rois, bg_scale, apply_blur, ethical_mode, mask_faces):
    h, w = frame.shape[:2]
    if ethical_mode and len(rois) == 0:
        return np.zeros_like(frame)
    # Same output as before; the full-frame copy is made only where it is kept
    if apply_blur and not mask_faces:
        recon = cv2.GaussianBlur(frame, (99, 99), 30)
    elif not mask_faces:
        bg_w = max(1, int(w * float(bg_scale)))
        bg_h = max(1, int(h * float(bg_scale)))
        try:
            bg_small = cv2.resize(frame, (bg_w, bg_h), interpolation=cv2.INTER_AREA)
            recon = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        except Exception:
            recon = frame.copy()
    else:
        recon = frame.copy()
    for roi_dict in rois:
        r = roi_dict["bbox"]
        priority = roi_dict.get("priority", "medium")
        x1, y1, x2, y2 = [int(x) for x in r]
        try:
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            if priority == "medium":
                mw = max(1, int((x2 - x1) * 0.7))
                mh = max(1, int((y2 - y1) * 0.7))
                c_small = cv2.resize(crop, (mw, mh), interpolation=cv2.INTER_AREA)
                crop = cv2.resize(c_small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
            elif priority == "high" and mask_faces:
                crop = cv2.GaussianBlur(crop, (99, 99), 30)
            recon[y1:y2, x1:x2] = crop
        except Exception:
            continue
    return recon


def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / float(areaA + areaB - inter)


def merge_rois(existing, new_detections, ttl):
    IOU_THRESH = 0.3
    SMOOTH = 0.4
    updated = [dict(r) for r in existing]
    matched_existing = set()
    for nd in new_detections:
        nb = nd["bbox"]
        best_iou = 0.0
        best_idx = -1
        for i, er in enumerate(updated):
            v = iou(er["bbox"], nb)
            if v > best_iou:
                best_iou = v
                best_idx = i
        if best_iou >= IOU_THRESH and best_idx >= 0:
            eb = updated[best_idx]["bbox"]
            blended = [int(eb[j] * (1 - SMOOTH) + nb[j] * SMOOTH) for j in range(4)]
            updated[best_idx]["bbox"] = blended
            updated[best_idx]["ttl"] = ttl
            updated[best_idx]["priority"] = nd.get("priority", updated[best_idx].get("priority", "medium"))
            matched_existing.add(best_idx)
        else:
            updated.append({"bbox": list(nb), "priority": nd.get("priority", "medium"), "ttl": ttl})
    return updated


# The risk score (with the audio term) is risk_model.RiskModel's: risk_score
# plus audio_term(audio_risk), capped at 1.0, as computed here before.


# ── Socket.IO handlers ──

@sio.event(namespace=NAMESPACE)
def connect():
    print("[camera_manager] Connected to server")

@sio.event(namespace=NAMESPACE)
def disconnect():
    print("[camera_manager] Disconnected from server")


# ── Audio event handler ──
_audio_risk_map = {}  # camera_id -> last audio risk value

@sio.on('audio_event', namespace=NAMESPACE)
def on_audio_event(msg):
    """Receive audio events from AudioMonitor and update camera risk."""
    if not isinstance(msg, dict):
        return
    cam_id = msg.get("camera_id", "")
    confidence = msg.get("confidence", 0.0)
    event_type = msg.get("event_type", "")
    # Map confidence to risk: gunshot/explosion/alarm = high, others = medium
    high_risk_events = {"gunshot", "explosion", "alarm", "siren", "glass_break"}
    if event_type in high_risk_events:
        risk = min(confidence * 1.0, 1.0)
    else:
        risk = min(confidence * 0.5, 0.5)
    _audio_risk_map[cam_id] = risk
    # Update the matching CameraThread
    for t in _camera_threads:
        if t.camera_id == cam_id:
            t.audio_risk = risk
            break


@sio.on('control', namespace=NAMESPACE)
def on_control(msg):
    global control
    if not isinstance(msg, dict):
        return
    # If control targets a specific camera, apply to all (threads check camera_id themselves)
    mapping = {
        'bg_scale': 'BG_SCALE', 'bg_quality': 'BG_QUALITY', 'roi_quality': 'ROI_QUALITY',
        'detect_every_n': 'DETECT_EVERY_N', 'privacy_blur': 'PRIVACY_BLUR',
        'ethical_mode': 'ETHICAL_MODE', 'mask_faces': 'MASK_FACES',
        'codec': 'CODEC', 'bitrate': 'BITRATE',
    }
    for k, dest in mapping.items():
        if k in msg:
            if dest in ['PRIVACY_BLUR', 'ETHICAL_MODE', 'MASK_FACES']:
                control[dest] = bool(msg[k])
            elif dest in ['CODEC']:
                control[dest] = str(msg[k])
            else:
                try:
                    control[dest] = type(control[dest])(msg[k])
                except Exception:
                    control[dest] = int(msg[k])
    print(f"[camera_manager] control updated: bg_scale={control['BG_SCALE']}, codec={control['CODEC']}")


@sio.on('ptz_audio_trigger', namespace=NAMESPACE)
def on_ptz_audio_trigger(msg):
    """
    Handle audio-triggered PTZ pre-positioning.
    Receives: { camera_id, action, event_type, confidence, spatial_x, spatial_y, zoom_out }
    Instructs the matching CameraThread to execute an audio-scan PTZ move.
    """
    if not isinstance(msg, dict):
        return
    target_cam = msg.get('camera_id')
    spatial_x  = float(msg.get('spatial_x', 0.5))
    spatial_y  = float(msg.get('spatial_y', 0.5))
    event_type = msg.get('event_type', 'unknown')
    confidence = msg.get('confidence', 0.0)

    print(f"[PTZ] Audio scan trigger: {event_type} conf={confidence:.2f} "
          f"x={spatial_x:.2f} y={spatial_y:.2f} cam={target_cam}")

    # Find and notify matching camera threads (stored in global _camera_threads)
    for t in _camera_threads:
        if target_cam is None or t.camera_id == target_cam:
            t.request_audio_scan(spatial_x, spatial_y)


def discover_ip_webcam_cameras(port=8080, timeout=0.3):
    """Scan local subnet for IP Webcam servers running on phones (parallel for speed)."""
    import socket
    import concurrent.futures
    discovered = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        subnet = ".".join(local_ip.split(".")[:3])
    except Exception:
        subnet = "192.168.1"

    print(f"[discover] Scanning {subnet}.x:{port}...")

    def check_ip(i):
        ip = f"{subnet}.{i}"
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect((ip, port))
            return {"ip": ip, "port": port, "url": f"http://{ip}:{port}/video"}
        except Exception:
            return None
        finally:
            sock.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=50) as executor:
        results = executor.map(check_ip, range(1, 255))
        for r in results:
            if r:
                discovered.append(r)
                print(f"  ✓ Found: {r['ip']}:{r['port']}")

    if not discovered:
        print(f"  No IP Webcam found on {subnet}.x:{port}")
    return discovered


def main():
    parser = argparse.ArgumentParser(description="Multi-camera edge-node manager")
    parser.add_argument("--server", type=str, default=DEFAULT_SERVER)
    parser.add_argument("--config", type=str, default="../configs/cameras.yaml",
                        help="Path to cameras YAML config")
    parser.add_argument("--use-optimizer", action="store_true", default=True,
                        help="Enable Lagrangian RD optimizer (default: enabled)")
    parser.add_argument("--no-optimizer", dest="use_optimizer", action="store_false",
                        help="Disable optimizer, use heuristic STATE_COMPRESSION profiles")
    parser.add_argument("--discover", action="store_true",
                        help="Auto-scan network for IP Webcam cameras and add them")
    parser.add_argument("--no-audio", action="store_true",
                        help="Disable audio monitoring (YAMNet + energy detection)")
    parser.add_argument("--risk-model", type=str, default=None,
                        help="calibrated risk-model settings (risk_model_<name>.json from "
                             "evaluation/risk_calibration.py) for every camera; a camera's "
                             "'risk_model' entry in the config overrides it; default: original")
    parser.add_argument("--detector", choices=["yolo", "yolo-onnx"], default="yolo",
                        help="detector backend: yolo (PyTorch, as evaluated) or yolo-onnx "
                             "(ONNX Runtime, same detections, ~2x faster on CPU; "
                             "evaluation/test_onnx_detector.py)")
    parser.add_argument("--preview-every", type=int, default=1,
                        help="send the dashboard preview on every N-th analysed frame (default 1)")
    parser.add_argument("--record-dir", type=str, default=None,
                        help="also record every camera's stored stream as encoder-native ROI "
                             "segments (closed GOPs) under <dir>/<camera-id>/, as capture_stream")
    parser.add_argument("--no-stream", action="store_true",
                        help="record only (needs --record-dir): no UDP stream, and none of the "
                             "rate allocation and frame composition that serve it")
    args = parser.parse_args()
    control['PREVIEW_EVERY_N'] = max(1, args.preview_every)
    if args.record_dir:
        control['RECORD_DIR'] = args.record_dir
    if args.no_stream:
        if not args.record_dir:
            parser.error("--no-stream needs --record-dir (nothing would be stored)")
        control['STREAM'] = False

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    cameras_cfg = cfg.get("cameras", [])
    enabled = [c for c in cameras_cfg if c.get("enabled", True)]

    # Auto-discover IP Webcam cameras on the network
    if args.discover:
        found = discover_ip_webcam_cameras()
        found_urls = {c["url"] for c in found}
        next_port = 1236 + len(cameras_cfg)

        # Update existing phone cameras with new IPs if they moved
        for cam in cameras_cfg:
            src = cam.get("source", "")
            if "8080/video" in src or "8080" in src:
                # This looks like a phone camera — check if its IP was found
                for f in found:
                    if f["url"] != src:
                        old_ip = src.split("//")[1].split(":")[0] if "//" in src else "?"
                        cam["source"] = f["url"]
                        print(f"  ✓ Updated {cam['id']}: {old_ip} -> {f['ip']}")
                        break

        # Add new cameras not already in config
        existing_sources = {c.get("source") for c in cameras_cfg}
        for cam in found:
            if cam["url"] not in existing_sources:
                new_cam = {
                    "id": f"phone_{cam['ip'].replace('.', '_')}",
                    "name": f"Phone ({cam['ip']})",
                    "source": cam["url"],
                    "udp_port": next_port,
                    "fps": 15,
                    "enabled": True,
                }
                cameras_cfg.append(new_cam)
                enabled.append(new_cam)
                next_port += 1
                print(f"  ✓ Added: {new_cam['id']} -> {cam['url']}")

        # Rebuild enabled list after updates
        enabled = [c for c in cameras_cfg if c.get("enabled", True)]
        if not found:
            print("  No IP Webcam found. Existing cameras will still start.")

    if not enabled:
        print("✗ No enabled cameras found in config!")
        print(f"  → Edit {args.config} and set 'enabled: true' for at least one camera")
        return

    print(f"Connecting to server: {args.server}")
    while True:
        try:
            sio.connect(args.server, namespaces=[NAMESPACE])
            break
        except Exception as e:
            print(f"  ⚠ Cannot connect to server at {args.server}: {e}")
            print(f"  → Make sure server is running: cd server && node server.js")
            time.sleep(3)

    print(f"Loading YOLO detector...")
    detector = Detector(model_type=args.detector, model_path='../models/yolov8n.pt')

    print(f"Initializing cross-camera re-ID tracker...")
    reid_tracker = ReidTracker(similarity_threshold=0.55)

    threads = []
    for cam_cfg in enabled:
        print(f"Starting camera: {cam_cfg['id']} ({cam_cfg.get('name', cam_cfg['id'])})")
        settings = load_settings(cam_cfg.get("risk_model") or args.risk_model)
        t = CameraThread(cam_cfg, detector, args.server, reid_tracker, args.use_optimizer,
                         risk_settings=settings)
        t._no_audio = args.no_audio
        t.start()
        threads.append(t)

    # Expose threads globally for Socket.IO handlers
    global _camera_threads
    _camera_threads = threads

    audio_status = "disabled" if args.no_audio else ("active" if _HAVE_AUDIO else "pyaudio not installed")
    print(f"\nAll {len(threads)} camera(s) running. Audio: {audio_status}. Press Ctrl+C to stop.")
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        print("\nShutting down...")
        for t in threads:
            t.stop()
        for t in threads:        # long enough for open event archives to finish encoding
            t.join(timeout=330)
        sio.disconnect()
        print("Camera manager stopped.")


if __name__ == "__main__":
    main()
