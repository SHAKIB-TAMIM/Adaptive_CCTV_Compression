#!/usr/bin/env python3
"""
capture_stream.py - edge node sending ROI-aware compressed frames via FFmpeg
Features:
 - YOLOv8 based ROI detection
 - Real-time background blurring for privacy
 - FFmpeg subprocess for H.265/HEVC streaming via UDP
 - Dynamic adaptive bitrate and FPS
 - Socket.IO for control and sending metadata/preview frames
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
import threading
import yaml
import datetime
import collections
import json
from detector import LOW_LIGHT_MEAN, Detector, low_light_enhance
from temporal_policy import (  # W3: risk-state temporal adaptation
    DEFAULT_POLICY, POLICIES, STATE_NORMAL, STATE_ALERT, STATE_CRITICAL,
    RISK_NORMAL_THRESHOLD, RISK_ALERT_THRESHOLD, RISK_CRITICAL_EXIT_THRESHOLD,
    HYSTERESIS_FRAMES, LoopPacer, StateFrameDecimator, StorageState, TimeWindowBuffer,
    state_output_fps, state_gop, STATE_WIDTH, state_size as policy_state_size)
# Risk score + state machine (original, or calibrated with --risk-model).
# risk_score stays importable from here for the evaluation scripts.
from risk_model import RiskModel, risk_score, settings_for, small_size  # noqa: F401
from camera_source import CameraSource
from encoder_output import udp_url
from hold_recorder import MAX_WAIT_S, HoldRecorder
from motion_regions import MotionRegions
from preview import preview_b64
from server_link import ServerLink
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluation.rate_allocator import RateAllocator, RegionOfInterest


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
CAM_INDEX = 0
CAMERA_ID = "camera_0"
UDP_PORT = 1234
TARGET_FPS = 15

# Socket.IO client with auto-reconnect
sio = socketio.Client(reconnection=True, reconnection_attempts=0, reconnection_delay=1)

# Default control parameters
control = {
    "BG_SCALE": 0.5,
    "BG_QUALITY": 20,
    "ROI_QUALITY": 90,
    "DETECT_EVERY_N": 3,
    "SAVE_SAMPLE": False,
    "EXPERIMENT_ID": "",
    "PRIVACY_BLUR": False,
    "ETHICAL_MODE": False,
    "MASK_FACES": False,
    "CODEC": "libx265",  # hevc_nvenc or libx265 or libx264
    "BITRATE": 2000,     # kbps
    "PREVIEW_EVERY_N": 1,  # dashboard preview on every N-th analysed frame
    "DETECTOR": "yolo",    # yolo (PyTorch, as evaluated) or yolo-onnx (ONNX Runtime)
    "POLICY": DEFAULT_POLICY,  # how the states are stored (temporal_policy.POLICIES; --policy)
    "ARCHIVE_ENCODER": None,   # event clips: a dict as event_archive.ARCHIVE_ENCODERS; None = the policy's
    "STREAM": True,        # False (--no-stream): record only; no UDP stream, rate allocator
                           # or composed frame (the prototype's pixel-domain path)
}

# -------------------- Risk / Event-State Constants --------------------
# STATE_* names, risk thresholds and the transition logic now live in
# temporal_policy.py (shared with the offline recall simulator).

# Compression profiles per surveillance state (None = use live user control value)
STATE_COMPRESSION = {
    STATE_NORMAL:   {"BG_SCALE": None,  "BG_QUALITY": None, "ROI_QUALITY": None},
    STATE_ALERT:    {"BG_SCALE": 0.75,  "BG_QUALITY": 45,   "ROI_QUALITY": 95},
    STATE_CRITICAL: {"BG_SCALE": 1.0,   "BG_QUALITY": 88,   "ROI_QUALITY": 100},
}

PRE_EVENT_SECONDS  = 15   # seconds of frames to keep in the rolling pre-event buffer
POST_EVENT_SECONDS = 10   # seconds of frames to save after a critical event

# Live (UDP) encoder restarts. Every restart costs an ffmpeg start-up and an
# I-frame. The optimizer rewrites control['BITRATE'] every frame with ~1 kbps
# jitter, and restarting on every change re-spawned the encoder ~160 times in
# 332 CRITICAL frames (task 2.6 live check, 2026-11-27). Optimizer-driven
# restarts therefore need a material change and are rate-limited; operator
# (dashboard) codec/bitrate changes still restart at once, and each state
# change restarts once, already at the new state's bitrate.
BITRATE_RESTART_FRAC  = 0.20   # restart only on a >20 % bitrate change ...
BITRATE_RESTART_MIN_S = 2.0    # ... and at most once per 2 s
_encoder_restart = {}          # {"requested": True} set by the dashboard handler

# Directory where event archives are stored
EVENT_DIR = os.environ.get("CCTV_EVENT_DIR") or os.path.join(os.path.dirname(__file__), "..", "server", "events")

class CodecManager:
    GOP_CONFIG = {
        STATE_NORMAL:   {"gop_size": 120, "keyint_min": 60},
        STATE_ALERT:    {"gop_size": 30,  "keyint_min": 15},
        STATE_CRITICAL: {"gop_size": 10,  "keyint_min": 5},
    }

    RES_CONFIG = {               # legacy fixed sizes (set_resolution only)
        STATE_NORMAL:   (640, 480),
        STATE_ALERT:    (854, 480),
        STATE_CRITICAL: (1920, 1080),
    }
    # W3/2.6: stored width per state; height follows the source aspect and
    # the source is never upscaled (None = native, CRITICAL = full res).
    # Defined in temporal_policy, shared with camera_manager.
    STATE_WIDTH = STATE_WIDTH

    @classmethod
    def state_size(cls, state, src_w, src_h):
        return policy_state_size(state, src_w, src_h, cls.STATE_WIDTH)

    def __init__(self):
        self.process = None
        self.enabled = True        # False: keep the state's size / fps / GOP, start no encoder
        self.current_state = None
        self.native_fps = 15
        self.current_w = 0
        self.current_h = 0
        self.current_gop = 120
        self.current_fps = 15
        self.current_codec = "libx265"
        self.current_bitrate = 2000

    def start(self, w, h, fps, codec, bitrate, gop_size=None, udp_port=1234,
              x265_params=None):
        self.stop()
        self.current_x265_params = x265_params

        self.current_w = w
        self.current_h = h
        self.current_fps = fps
        self.current_codec = codec
        self.current_bitrate = bitrate
        self.current_udp_port = udp_port

        if gop_size is None:
            gop_size = fps * 2
        self.current_gop = gop_size

        if not self.enabled:
            return
        if codec == 'vvc_test' or codec == 'neural_test':
            print(f"[CodecManager] Stubbing experimental codec: {codec}")
            return

        # Codec-specific preset / quality flags
        if codec in ['libx265', 'libx264']:
            extra = ['-preset', 'fast']
        elif codec in ['hevc_nvenc', 'h264_nvenc']:
            extra = ['-preset', 'p1']
        elif codec == 'libsvtav1':
            # SVT-AV1: -preset 8 = fast (0=slowest/best, 12=fastest)
            extra = ['-preset', '8', '-crf', '35']
        elif codec == 'libvpx-vp9':
            extra = ['-deadline', 'realtime', '-cpu-used', '8']
        else:
            extra = ['-preset', 'fast']

        keyint_min = max(1, gop_size // 2)
        cmd = [
            'ffmpeg', '-y',
            '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-s', f"{w}x{h}", '-pix_fmt', 'bgr24',
            '-r', str(fps), '-i', '-',
            '-c:v', codec,
            *extra,
            '-b:v', f"{bitrate}k",
            '-maxrate', f"{int(bitrate*1.5)}k",
            '-bufsize', f"{bitrate*2}k",
            '-g', str(gop_size),
            '-keyint_min', str(keyint_min),
            *(['-x265-params', x265_params] if x265_params and codec == 'libx265' else []),
            '-f', 'mpegts',
            f'udp://127.0.0.1:{udp_port}'
        ]

        print(f"[CodecManager] Starting: {' '.join(cmd)}")
        self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def apply_state(self, state, native_fps, src_size=None):
        """W3: one encoder restart per state change applying resolution,
        output frame rate (native / integer stride) and a GOP defined in
        seconds (NORMAL ~10 s background refresh with scenecut off).
        src_size=(w, h) keeps the source aspect ratio and never upscales."""
        self.native_fps = native_fps
        if src_size:
            self.src_size = src_size
        if getattr(self, "src_size", None):
            w, h = self.state_size(state, *self.src_size)
        else:
            w, h = self.RES_CONFIG[state]
        fps = state_output_fps(native_fps, state)
        gop = state_gop(native_fps, state)
        x265 = "scenecut=0" if state == STATE_NORMAL else None
        if (state == self.current_state and w == self.current_w and
                h == self.current_h and gop == self.current_gop and
                abs(fps - self.current_fps) < 1e-6):
            return
        print(f"[CodecManager] state={state}: {w}x{h} @ {fps:.2f} fps, GOP {gop}")
        self.current_state = state
        self.start(w, h, fps, self.current_codec, self.current_bitrate,
                   gop_size=gop, udp_port=getattr(self, "current_udp_port", 1234),
                   x265_params=x265)

    def set_gop(self, state):
        config = self.GOP_CONFIG.get(state)
        if not config:
            return
        gop = config["gop_size"]
        if gop == self.current_gop:
            return
        print(f"[CodecManager] GOP {self.current_gop} -> {gop} ({state})")
        self.start(self.current_w, self.current_h, self.current_fps,
                   self.current_codec, self.current_bitrate, gop_size=gop)

    def set_resolution(self, state):
        config = self.RES_CONFIG.get(state)
        if not config:
            return
        w, h = config
        if w == self.current_w and h == self.current_h:
            return
        print(f"[CodecManager] Resolution {self.current_w}x{self.current_h} -> {w}x{h} ({state})")
        self.start(w, h, self.current_fps, self.current_codec, self.current_bitrate,
                   gop_size=self.current_gop)

    def write(self, frame_bytes):
        if self.process and self.process.poll() is None:
            try:
                self.process.stdin.write(frame_bytes)
            except Exception as e:
                print(f"[CodecManager] write error: {e}")

    def stop(self):
        if self.process is not None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=2)
            except:
                self.process.kill()
            self.process = None

codec_manager = CodecManager()

def jpeg_encode_b64(bgr_img, quality=80):
    if bgr_img is None or bgr_img.size == 0:
        return ""
    try:
        img_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(img_rgb)
        buff = BytesIO()
        pil.save(buff, format='JPEG', quality=int(quality))
        return base64.b64encode(buff.getvalue()).decode('ascii')
    except Exception as e:
        print("JPEG encode error:", e)
        return ""

@sio.event(namespace=NAMESPACE)
def connect():
    print("[socketio] Connected to server")

@sio.event(namespace=NAMESPACE)
def disconnect():
    print("[socketio] Disconnected from server")

@sio.on('control', namespace=NAMESPACE)
def on_control(msg):
    global control
    try:
        # Skip controls not meant for this camera
        if 'camera_id' in msg and msg['camera_id'] != control.get('CAMERA_ID', CAMERA_ID):
            return
        mapping = {
            'bg_scale': 'BG_SCALE',
            'bg_quality': 'BG_QUALITY',
            'roi_quality': 'ROI_QUALITY',
            'detect_every_n': 'DETECT_EVERY_N',
            'save_sample': 'SAVE_SAMPLE',
            'experiment_id': 'EXPERIMENT_ID',
            'privacy_blur': 'PRIVACY_BLUR',
            'ethical_mode': 'ETHICAL_MODE',
            'mask_faces': 'MASK_FACES',
            'codec': 'CODEC',
            'bitrate': 'BITRATE'
        }
        changed = False
        restart_ffmpeg = False
        
        if not isinstance(msg, dict):
            return
            
        for k, dest in mapping.items():
            if k in msg:
                old_val = control[dest]
                new_val = msg[k]
                if dest in ['PRIVACY_BLUR', 'SAVE_SAMPLE', 'ETHICAL_MODE', 'MASK_FACES']:
                    control[dest] = bool(new_val)
                elif dest in ['CODEC', 'EXPERIMENT_ID']:
                    control[dest] = str(new_val)
                else:
                    try:
                        control[dest] = type(control[dest])(new_val)
                    except:
                        control[dest] = int(new_val)
                
                if old_val != control[dest]:
                    changed = True
                    if dest in ['CODEC', 'BITRATE']:
                        restart_ffmpeg = True

        if changed:
            print("[control] updated:", control)

        # codec/bitrate changed from the dashboard: the main loop restarts the
        # encoder on its next frame, whatever the size of the change
        if restart_ffmpeg:
            _encoder_restart["requested"] = True
    except Exception as e:
        print("[control] parse error:", e)

def post_sample_to_server(server_base, experiment_id, frame_id, orig_img, recon_img, rois, meta, camera_id="camera_0"):
    url = server_base.rstrip('/') + "/sample"
    try:
        orig_b64 = jpeg_encode_b64(orig_img, quality=95)
        recon_b64 = jpeg_encode_b64(recon_img, quality=90)
        payload = {
            "camera_id": camera_id,
            "experiment_id": experiment_id,
            "frame_id": frame_id,
            "timestamp": time.time(),
            "orig_b64": orig_b64,
            "recon_b64": recon_b64,
            "rois": [{"bbox": r} for r in rois],
            "meta": meta
        }
        requests.post(url, json=payload, timeout=5)
        print("[sample] posted to server:", experiment_id, frame_id)
    except Exception as e:
        print("[sample] post error:", e)

def reconstruct_background_with_rois(frame, rois, bg_scale, apply_blur, ethical_mode, mask_faces):
    h, w = frame.shape[:2]
    
    if ethical_mode and len(rois) == 0:
        # Ethical mode: return empty black frame if no ROIs
        return np.zeros_like(frame)

    # Same output as before; the full-frame copy is made only where it is kept
    if apply_blur and not mask_faces:
        # Heavy blur for privacy over entire background
        recon = cv2.GaussianBlur(frame, (99, 99), 30)
    elif not mask_faces:
        # Original logic: downscale then upscale
        bg_w = max(1, int(w * float(bg_scale)))
        bg_h = max(1, int(h * float(bg_scale)))
        try:
            bg_small = cv2.resize(frame, (bg_w, bg_h), interpolation=cv2.INTER_AREA)
            recon = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        except Exception:
            recon = frame.copy()
    else:
        recon = frame.copy()

    # Restore ROIs based on priority
    for roi_dict in rois:
        r = roi_dict["bbox"]
        priority = roi_dict.get("priority", "medium")
        x1, y1, x2, y2 = [int(x) for x in r]
        try:
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            
            if priority == "medium":
                # slightly compress medium priority (e.g. vehicles) before placing back
                mw = max(1, int((x2 - x1) * 0.7))
                mh = max(1, int((y2 - y1) * 0.7))
                c_small = cv2.resize(crop, (mw, mh), interpolation=cv2.INTER_AREA)
                crop = cv2.resize(c_small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
            elif priority == "high" and mask_faces:
                # Black out high priority objects (faces/people) if face masking is enabled
                crop = cv2.GaussianBlur(crop, (99, 99), 30)

            recon[y1:y2, x1:x2] = crop
        except:
            continue
    return recon

def iou(boxA, boxB):
    """Compute Intersection-over-Union between two [x1,y1,x2,y2] boxes."""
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
    """
    Merge new detections into the existing temporal ROI list.
    - If a new detection overlaps an existing ROI (IoU > 0.3), refresh its TTL
      and update its position smoothly (blend bboxes) instead of hard-replacing.
    - New detections with no overlap are added fresh.
    - Existing ROIs with no matching new detection keep their current TTL (decay handled outside).
    """
    IOU_THRESH = 0.3
    SMOOTH = 0.4  # how much to move bbox toward new detection each frame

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
            # Smooth the bounding box toward the new detection
            eb = updated[best_idx]["bbox"]
            blended = [
                int(eb[j] * (1 - SMOOTH) + nb[j] * SMOOTH) for j in range(4)
            ]
            updated[best_idx]["bbox"] = blended
            updated[best_idx]["ttl"] = ttl          # refresh TTL
            updated[best_idx]["priority"] = nd.get("priority", updated[best_idx].get("priority", "medium"))
            matched_existing.add(best_idx)
        else:
            # Genuinely new detection — add it
            updated.append({"bbox": list(nb), "priority": nd.get("priority", "medium"), "ttl": ttl})

    return updated


# risk_score moved to risk_model.py (imported above, unchanged).


def main(server_url, cam_source, target_fps, config_path=None, camera_id="camera_0", udp_port=1234, use_optimizer=True,
         stop=None):
    stop = stop or threading.Event()        # set: finish the files and return (event_archive.stop_event)
    control['CAMERA_ID'] = camera_id
    control['UDP_PORT'] = udp_port
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)
            if 'edge_node' in cfg:
                ecfg = cfg['edge_node']
                if 'encoder' in ecfg:
                    control['CODEC'] = ecfg['encoder'].get('codec', control['CODEC'])
                    control['BITRATE'] = int(str(ecfg['encoder'].get('bitrate', control['BITRATE'])).replace('k',''))
                if 'privacy' in ecfg:
                    control['PRIVACY_BLUR'] = ecfg['privacy'].get('blur_background', control['PRIVACY_BLUR'])
                if 'base_fps' in ecfg:
                    target_fps = ecfg['base_fps']
        print(f"[config] Loaded configuration from {config_path}")

    while not stop.is_set():
        try:
            sio.connect(server_url, namespaces=[NAMESPACE])
            break
        except Exception as e:
            print("[socketio] connect error, retrying in 2s:", e)
            time.sleep(2)

    model_path = control.get('model_path', '../models/yolov8n.pt')
    print(f"Initializing YOLO Detector with {model_path}...")
    try:
        detector = Detector(model_type=control.get('DETECTOR', 'yolo'), model_path=model_path)
    except Exception as e:
        print(f"Error loading detector: {e}")
        return

    cap = CameraSource(cam_source, lambda src: cv2.VideoCapture(src), camera_id)
    if not cap.is_open():
        print(f"[camera] cannot open camera source: {cam_source}"
              + (" (it is tried again until it answers)" if cap.live else ""))

    frame_id = 0
    last_codec = control['CODEC']
    last_bitrate = control['BITRATE']
    last_restart = time.monotonic()
    temporal_rois = []
    roi_ttl = 30  # Keep ROIs for 30 frames (~2s at 15fps) — prevents pulsing flicker

    # ── Risk / Event State Machine ──
    surveillance_state   = STATE_NORMAL
    # the named settings file, else the policy's own rule (--risk-model)
    risk_model           = RiskModel(settings_for(control.get('RISK_MODEL'), control.get('POLICY', DEFAULT_POLICY),
                                                  target_fps), fps=target_fps)
    print(f"[risk-model] {risk_model.describe()}")
    # W3: time-bounded, full-rate pre-event buffer (independent of the
    # stored frame rate); frame cap = 2x nominal as a memory guard.
    pre_event_buffer     = TimeWindowBuffer(PRE_EVENT_SECONDS,
                                            max_frames=2 * PRE_EVENT_SECONDS * target_fps)
    storage_decimator    = StateFrameDecimator(target_fps)
    event_id             = None
    prev_frame_gray      = None
    os.makedirs(EVENT_DIR, exist_ok=True)
    # 2.17: event evidence is encoded as video in the background
    # (event_archive.py) instead of per-frame JPEGs in the loop. Onsets whose
    # windows overlap share one archive (coalesced, 2026-12-07); a re-trigger
    # inside an open window extends it instead of truncating anything.
    from event_archive import ARCHIVE_ENCODERS, EvidenceRecorder, stop_event
    policy = control.get('POLICY') or DEFAULT_POLICY
    hold = POLICIES[policy]["recorder"] == "hold"
    # policy v2: what moves in the picture, for the state and the recorder
    motion = MotionRegions(target_fps) if hold else None
    # the live stream follows the state as the recorder does: up at once, down only
    # after the policy's linger_s, or a flickering state restarts the encoder each time
    stream_linger, stream_state = StorageState(POLICIES[policy]["linger_s"]), STATE_NORMAL

    # Read first frame to get dimensions
    frame = cap.first(lambda: not stop.is_set())
    if frame is None:
        print("Failed to read from camera")
        cap.release()
        return

    h, w = frame.shape[:2]
    codec_manager.current_codec = control['CODEC']
    codec_manager.current_bitrate = control['BITRATE']
    codec_manager.current_udp_port = udp_port
    stream = bool(control.get('STREAM', True))
    # policy v2 with a recorder: sent is what is stored, so no second encoder
    send_to = udp_url(udp_port) if stream and hold and control.get('RECORD_DIR') else None
    stream = stream and not send_to
    codec_manager.enabled = stream
    codec_manager.apply_state(STATE_NORMAL, target_fps, src_size=(w, h))
    evidence = EvidenceRecorder(EVENT_DIR, camera_id, PRE_EVENT_SECONDS, POST_EVENT_SECONDS, target_fps,
                                encoder=control.get('ARCHIVE_ENCODER')
                                or (ARCHIVE_ENCODERS["x264"] if hold else None),
                                max_wait_s=MAX_WAIT_S if hold else None, send_to=send_to)
    link = ServerLink(server_url)       # posts must not hold the loop
    # 2.6: optional recording of the stored stream. Policy v2: still areas held,
    # events stored once (hold_recorder); v1: encoder-native ROI segments
    recorder = None
    if control.get('RECORD_DIR'):
        rec_dir = os.path.join(control['RECORD_DIR'], camera_id)
        if hold:
            recorder = HoldRecorder(rec_dir, target_fps, (w, h), policy, send_to=send_to,
                                    keep_gb=control.get('KEEP_GB'))
        else:
            from roi_recorder import RoiSegmentRecorder
            recorder = RoiSegmentRecorder(rec_dir)
            recorder.set_state(STATE_NORMAL, codec_manager.current_w, codec_manager.current_h,
                               codec_manager.current_fps, codec_manager.current_gop)

    optimizer = AdaptiveRateAllocator(
        total_budget_kbps=control['BITRATE'],
        fps=target_fps,
        resolution=(w, h),
    )

    private_t = float("-inf")        # last frame in a privacy mode
    pacer = LoopPacer(target_fps, sleep=lambda s: time.sleep(s))
    try:
        rois = []
        while not stop.is_set():
            frame = cap.read()
            if frame is None:
                time.sleep(0.05)
                continue

            frame_id += 1

            # ── Codec hot-swap (preserve adapted resolution & GOP) ──
            # Operator changes restart at once; optimizer-driven bitrate
            # changes only when material and rate-limited (see
            # BITRATE_RESTART_FRAC). State changes restart in apply_state.
            now_mono = time.monotonic()
            operator_req = _encoder_restart.pop("requested", False)
            material = (abs(control['BITRATE'] - last_bitrate)
                        > BITRATE_RESTART_FRAC * max(last_bitrate, 1)
                        and now_mono - last_restart >= BITRATE_RESTART_MIN_S)
            if operator_req or last_codec != control['CODEC'] or material:
                codec_manager.start(
                    codec_manager.current_w or w,
                    codec_manager.current_h or h,
                    codec_manager.current_fps, control['CODEC'], control['BITRATE'],
                    gop_size=codec_manager.current_gop,
                    udp_port=udp_port,
                    x265_params=codec_manager.current_x265_params
                )
                last_codec   = control['CODEC']
                last_bitrate = control['BITRATE']
                last_restart = now_mono

            # ── Scene-change score (frame-to-frame diff) ──
            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            diff = None  # reset each frame; only set when prev exists
            if prev_frame_gray is not None and prev_frame_gray.shape == frame_gray.shape:
                diff = cv2.absdiff(frame_gray, prev_frame_gray)
                # exact integer sum: the value of np.mean(diff), 20 times faster at 1080p
                scene_change_score = cv2.sumElems(diff)[0] / diff.size / 128.0
            else:
                scene_change_score = 0.0
            prev_frame_gray = frame_gray

            # ── YOLO Detection ──
            # Dark frames are enhanced for the detector, and get a lower
            # confidence threshold so weak detections aren't dropped
            frame_mean = float(cv2.mean(frame_gray)[0])
            is_low_light = frame_mean < LOW_LIGHT_MEAN
            if frame_id % max(1, int(control['DETECT_EVERY_N'])) == 0:
                new_rois = detector.detect(
                    low_light_enhance(frame, frame_mean) if is_low_light else frame,
                    conf=0.20 if is_low_light else 0.30)
                temporal_rois = merge_rois(temporal_rois, new_rois, roi_ttl)
            else:
                temporal_rois = [tr for tr in temporal_rois if tr["ttl"] > 0]
                for tr in temporal_rois:
                    tr["ttl"] -= 1

            # ── Motion fallback (night/low-light compensation) ──
            # Guard: diff is only available after the second frame
            if diff is not None and len(temporal_rois) == 0 and scene_change_score > 0.10:
                _, motion_mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                motion_mask = cv2.erode(motion_mask, None, iterations=1)
                motion_mask = cv2.dilate(motion_mask, None, iterations=3)
                contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                motion_rois = []
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < 400:  # lower threshold catches smaller dark-room movement
                        continue
                    x, y, cw, ch = cv2.boundingRect(cnt)
                    motion_rois.append({
                        "bbox": [x, y, x + cw, y + ch],
                        "priority": "low",
                        "class": -1,
                    })
                if motion_rois:
                    temporal_rois = merge_rois(temporal_rois, motion_rois, roi_ttl)
                    print(f"[motion-fallback] {len(motion_rois)} motion ROI(s) (low-light={is_low_light}, mean={frame_mean:.0f})")

            rois = temporal_rois

            # ── Motion area fraction ──
            frame_area = max(h * w, 1)
            roi_pixels = sum(
                max(0, r["bbox"][2] - r["bbox"][0]) * max(0, r["bbox"][3] - r["bbox"][1])
                for r in rois
            )
            motion_area_frac = min(roi_pixels / frame_area, 1.0)

            # ── Risk Engine ──
            # Score + state transition (risk_model; original = risk_score +
            # RiskStateMachine with hysteresis, as before)
            hour_now = datetime.datetime.now().hour
            # Policy v2: an object that travels without a detection, or a camera
            # that moves itself, is worth the full frame rate: at least ALERT
            small, moving = None, False
            if motion is not None:
                small = cv2.resize(frame_gray, small_size(w, h), interpolation=cv2.INTER_AREA)
                motion.update(frame_gray, rois, small)
                moving = bool(motion.movers) or motion.view.moving
            surveillance_state, prev_state = risk_model.step(
                rois, motion_area_frac, hour_now, scene_change_score, frame_gray,
                moving=moving, small=small)
            risk = risk_model.risk
            now_t = time.time()

            # ── Risk-aware compression profile ──
            # (computed before the state-change restart below, so a new
            # state's encoder starts at that state's target bitrate)
            if not stream:
                eff_bg_scale = 1.0      # no UDP stream to budget
            elif use_optimizer:
                optimizer.update_budget(control['BITRATE'])
                opt = optimizer.compute_allocation(rois, frame, surveillance_state)
                eff_bg_scale = opt["bg_scale"]
                eff_bg_quality = opt["bg_quality"]
                eff_roi_quality = opt["roi_quality"]
                control['BITRATE'] = int(opt["target_bitrate"])
                if frame_id % 30 == 0:
                    print(f"[optimizer] λ={opt['lambda']:.4f} bitrate={opt['target_bitrate']:.0f}kbps "
                          f"bg_q={eff_bg_quality} bg_s={eff_bg_scale:.2f} roi_q={eff_roi_quality} "
                          f"eff={opt['efficiency']:.2f} state={surveillance_state}")
            else:
                profile = STATE_COMPRESSION[surveillance_state]
                eff_bg_scale    = profile["BG_SCALE"]    if profile["BG_SCALE"]    is not None else control['BG_SCALE']
                eff_bg_quality  = profile["BG_QUALITY"]  if profile["BG_QUALITY"]  is not None else control['BG_QUALITY']
                eff_roi_quality = profile["ROI_QUALITY"] if profile["ROI_QUALITY"] is not None else control['ROI_QUALITY']

            # ── Adaptive GOP, resolution & stored frame rate on transition ──
            # One encoder restart per change of the streamed state, at its bitrate.
            lingering = stream_linger.step(surveillance_state, now_t)
            if lingering != stream_state:
                stream_state = lingering
                codec_manager.current_bitrate = control['BITRATE']
                codec_manager.apply_state(stream_state, target_fps)
                last_bitrate, last_restart = control['BITRATE'], time.monotonic()
                if recorder and not hold:
                    recorder.set_state(stream_state, codec_manager.current_w,
                                       codec_manager.current_h, codec_manager.current_fps,
                                       codec_manager.current_gop)

            # The original frame is shared by the pre-event buffer, any open event
            # archive and the recorder: from here on nothing may write to it.
            frame.flags.writeable = False
            frame_keep = frame
            frame_meta = {"frame_id": frame_id, "t": now_t,
                          "rois": [{"bbox": list(r["bbox"]), "priority": r.get("priority")}
                                   for r in rois],
                          "risk": round(risk, 4)}
            if risk_model.name != "original":
                frame_meta["score"] = round(risk_model.score, 4)   # CRITICAL score
            if moving:
                frame_meta["moving"] = True

            # Clips hold the original pixels: they are stored, but not sent in a privacy
            # mode, nor while the pre-event buffer still has frames from one
            private = control['PRIVACY_BLUR'] or control['ETHICAL_MODE'] or control['MASK_FACES']
            if private:
                private_t = now_t
            evidence.private = now_t - private_t <= PRE_EVENT_SECONDS

            # Trigger actions on transition into CRITICAL
            if prev_state != STATE_CRITICAL and surveillance_state == STATE_CRITICAL:
                event_id = f"event_{int(time.time() * 1000)}"
                print(f"[RISK] \u26a0 CRITICAL EVENT: {event_id} | risk={risk:.3f} | hour={hour_now}"
                      + ("" if risk_model.name == "original"
                         else f" | {risk_model.name} score={risk_model.score:.3f}"))

                # The rolling pre-event buffer (full-rate, original frames)
                # goes to the open evidence archive or a new one, encoded
                # in the background.
                archive_id = evidence.onset(
                    {"event_id": event_id, "camera_id": camera_id,
                     "onset_frame_id": frame_id, "onset_t": now_t, "risk": round(risk, 4),
                     "hour": hour_now, "risk_model": risk_model.name,
                     **({} if risk_model.name == "original"
                        else {"score": round(risk_model.score, 4)})},
                    pre_event_buffer, (w, h), now_t)

                # Notify server
                link.post("/event", {
                    "camera_id": camera_id,
                    "event_id": event_id,
                    "t": now_t,
                    "archive_id": archive_id,
                    "risk": round(risk_model.alarm_score, 4),
                    "state": STATE_CRITICAL,
                    "frame_id": frame_id,
                    "hour": hour_now,
                    "num_rois": len(rois),
                    "rois": [{"bbox": r["bbox"], "priority": r.get("priority")} for r in rois]
                }, keep=True)

            # Post-event frames go to the open evidence archive (time-based
            # window, every analysed frame - not subject to storage
            # decimation). Closing a window only signals the encoder; the
            # clip, event.json and the U6 tamper-evident manifest (not a
            # lossless/admissibility proof) finish in the background.
            evidence.frame(frame_keep, frame_meta, now_t,
                           critical=hold and surveillance_state == STATE_CRITICAL)

            # ── Compose frame with effective parameters ──
            # (only the UDP stream and the privacy modes need it)
            if stream or private:
                recon_frame = reconstruct_background_with_rois(
                    frame, rois, eff_bg_scale,
                    control['PRIVACY_BLUR'], control['ETHICAL_MODE'], control['MASK_FACES']
                )
            else:
                recon_frame = frame

            # W3: stored stream is decimated per state; analysis is not.
            if storage_decimator.keep(stream_state):
                if stream:
                    # Resize to the state's resolution, then push to the H.265 UDP stream
                    out_w = codec_manager.current_w or w
                    out_h = codec_manager.current_h or h
                    if out_w != w or out_h != h:
                        out_frame = cv2.resize(recon_frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    else:
                        out_frame = recon_frame
                    codec_manager.write(out_frame.tobytes())
                if recorder and not hold:
                    # original pixels: region quality is the encoder's job
                    recorder.record(recon_frame if private else frame, rois)
            if recorder and hold:
                # rate and size are the recorder's decision. Clips hold the original
                # pixels, so in a privacy mode the masked stream goes on beside them
                recorder.frame(surveillance_state, recon_frame if private else frame_keep,
                               rois, now_t, frame_id, motion.mask, motion.whole,
                               clip=None if private else evidence.recording)

            # Maintain rolling pre-event buffer (original full-res frames,
            # every analysed frame, bounded by PRE_EVENT_SECONDS)
            pre_event_buffer.append(now_t, {"frame": frame_keep, **frame_meta})

            # ── Dashboard preview with ROI boxes + risk overlay, on every
            # PREVIEW_EVERY_N-th analysed frame (default 1; dashboard only) ──
            if frame_id % max(1, int(control.get('PREVIEW_EVERY_N', 1))) == 0:
                vis_b64 = preview_b64(recon_frame, rois, surveillance_state, risk_model.alarm_score)
                if recorder and hold:
                    res_w, res_h, gop = (w, h, 2 * target_fps) if recorder.archive \
                        else recorder.format(recorder.state or STATE_NORMAL)
                else:
                    res_w, res_h, gop = codec_manager.current_w, codec_manager.current_h, codec_manager.current_gop

                msg = {
                    "camera_id": camera_id,
                    "frame_id":  frame_id,
                    "timestamp": time.time(),
                    "frame_mean": round(float(frame_mean), 1),
                    "orig_w":    w,
                    "orig_h":    h,
                    "vis_frame": vis_b64,
                    "rois":      [{"bbox": r["bbox"], "priority": r.get("priority")} for r in rois],
                    "risk": round(risk_model.alarm_score, 4),      # the number that decides the alarm
                    "alarm_at": round(risk_model.threshold, 4),
                    "state":     surveillance_state,
                    "gop_size":  gop,
                    "res_w":     res_w,
                    "res_h":     res_h,
                    "clips_in_stream": bool(send_to) and not private,   # the server must not count them again
                    "fixed_quality": bool(send_to),     # the dashboard's quality settings do not apply
                    "recorded": recorder is not None,    # the server need not save previews
                }
                try:
                    sio.emit('frame', msg, namespace=NAMESPACE)
                except:
                    pass

            # Post heatmap data periodically (every 5 frames for smoother heatmap)
            if frame_id % 5 == 0:
                # Send up to 50 ROIs for better heatmap coverage
                hm_rois = [{"bbox": r["bbox"], "priority": r.get("priority")} for r in rois[:50]] if rois else []
                if hm_rois or frame_id % 15 == 0:  # Always keep alive every 15 frames
                    link.post("/heatmap", {"camera_id": camera_id, "rois": hm_rois, "orig_w": w, "orig_h": h})

            # Post motion log periodically
            if len(rois) > 0 and frame_id % max(1, int(control['DETECT_EVERY_N'])) == 0:
                link.post("/motion", {"camera_id": camera_id, "experiment_id": control.get('EXPERIMENT_ID', ''),
                                      "frame_id": frame_id, "motion_percent": round(float(motion_area_frac * 100), 4),
                                      "rois": [{"bbox": r["bbox"]} for r in rois]})

            if control.get('SAVE_SAMPLE', False):
                try:
                    meta = {
                        "bg_scale":     eff_bg_scale,
                        "privacy_blur": control['PRIVACY_BLUR'],
                        "num_rois":     len(rois),
                        "risk":         round(risk, 4),
                        "state":        surveillance_state,
                    }
                    post_sample_to_server(server_url, control.get('EXPERIMENT_ID', ''), frame_id,
                                          frame, recon_frame, [r["bbox"] for r in rois], meta, camera_id)
                finally:
                    control['SAVE_SAMPLE'] = False

            # ── Loop pacing: analysis always runs at target_fps (W3). The
            # old NORMAL-state loop slow-down also slowed detection and the
            # pre-event buffer; temporal savings now come from decimating
            # the stored stream only (storage_decimator above).
            pacer.wait()

    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        cap.release()
        codec_manager.stop()
        if recorder:
            recorder.close()
        # Evidence first: finish every event archive (the open window is
        # cut short and marked truncated) before shutting down.
        evidence.close(truncated=True)
        for arc in evidence.join(timeout=300):
            print(f"[event-archive] {arc.dir}: encode still running at shutdown")
        link.flush()
        sio.disconnect()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=str, default=DEFAULT_SERVER)
    parser.add_argument("--cam", type=str, default=str(CAM_INDEX),
                        help="Camera source: integer index (0) or RTSP URL (rtsp://...)")
    parser.add_argument("--camera-id", type=str, default=CAMERA_ID,
                        help="Unique identifier for this camera (e.g. camera_0, gate_1)")
    parser.add_argument("--udp-port", type=int, default=UDP_PORT,
                        help="UDP port for H.265 stream (default: 1234)")
    parser.add_argument("--fps", type=int, default=TARGET_FPS)
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config profile")
    parser.add_argument("--record-dir", type=str, default=None,
                        help="2.6: also record the stored stream under <dir>/<camera-id>/ (--policy)")
    parser.add_argument("--policy", choices=sorted(POLICIES), default=DEFAULT_POLICY,
                        help="how the states are stored: v2 (default) holds still areas and stores an "
                             "event once; v1 is the policy of the results before 2026-12-17")
    parser.add_argument("--archive-encoder", choices=["gpu", "x264"], default=None,
                        help="event clips: x264 (default) or gpu (VA-API, faster, about a fifth larger)")
    parser.add_argument("--no-stream", action="store_true",
                        help="record only (needs --record-dir): nothing is sent over UDP. Without it, "
                             "v2 with --record-dir sends what it stores, everything else runs an "
                             "encoder of its own for the stream")
    parser.add_argument("--keep-gb", type=float, default=None,
                        help="delete the oldest recorded files beyond this many GB (v2; event clips are "
                             "never deleted; default: no limit)")
    parser.add_argument("--risk-model", type=str, default=None,
                        help="alarm-rule settings file, or 'original' for the hand-set rule; "
                             "default: the policy's rule (v2: configs/alarm_rule_v2.json)")
    parser.add_argument("--use-optimizer", action="store_true", default=True,
                        help="Enable Lagrangian RD optimizer (default: enabled)")
    parser.add_argument("--no-optimizer", dest="use_optimizer", action="store_false",
                        help="Disable optimizer, use heuristic STATE_COMPRESSION profiles")
    parser.add_argument("--detector", choices=["yolo", "yolo-onnx"], default=None,
                        help="detector backend: yolo (PyTorch, as evaluated; default) or "
                             "yolo-onnx (ONNX Runtime, same detections, ~2x faster on CPU)")
    parser.add_argument("--preview-every", type=int, default=None,
                        help="send the dashboard preview on every N-th analysed frame (default 1)")
    args = parser.parse_args()
    if args.detector:
        control['DETECTOR'] = args.detector
    if args.preview_every:
        control['PREVIEW_EVERY_N'] = max(1, args.preview_every)
    control['POLICY'] = args.policy
    if args.archive_encoder:
        from event_archive import ARCHIVE_ENCODERS
        control['ARCHIVE_ENCODER'] = ARCHIVE_ENCODERS[args.archive_encoder]
    control['KEEP_GB'] = args.keep_gb
    if args.record_dir:
        control['RECORD_DIR'] = args.record_dir
    if args.no_stream:
        if not args.record_dir:
            parser.error("--no-stream needs --record-dir (nothing would be stored)")
        control['STREAM'] = False
    if args.risk_model:
        control['RISK_MODEL'] = args.risk_model
    main(args.server, args.cam, args.fps, args.config, args.camera_id, args.udp_port, args.use_optimizer,
         stop=stop_event())