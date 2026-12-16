#!/usr/bin/env python3
"""
Live encoder-native ROI recorder (task 2.6).

ffmpeg's `addroi` regions are fixed per filter graph and the filter has no
runtime-command support, so a single long-running encoder cannot change its
ROI per frame. The recorder therefore writes the STORED stream as closed-GOP
segments: frames kept by the temporal policy are buffered for one GOP, the
union of that GOP's ROI boxes becomes the segment's addroi regions, and the
segment is encoded in a background thread. This is the same scheme as the
evaluated Method E (native_roi_encoder chunked mode), so live recording and
evaluation share their ROI semantics. The UDP live preview is unaffected.

Per state:
  NORMAL    ROI offsets + background offset (W2 static config, scenecut off)
  ALERT     ROI offsets, neutral background
  CRITICAL  no ROI offsets (full quality); neutral full-frame region
A neutral full-frame region is always attached: frames with and without
ROI side data in one session segfaulted ffmpeg 6.1 libx265.

Both nodes hand over the ORIGINAL frame through record() (since 2026-12-16;
before, the recorder got the frame composed for the UDP stream, whose
background had been down- and upscaled): region quality is set in the encoder
only, as in the offline evaluation. In a privacy mode the node passes its
masked frame instead.

At most MAX_PENDING_MB of raw frames wait for the encoder. When it is slower
than the scene (1080p CRITICAL on a 2-core CPU), the capture loop waits for it,
as it does for the UDP stream's encoder: no stored frame is dropped, and the
memory stays bounded (it grew by 5 GB in a minute before 2026-12-16).

Each closed segment is appended to <out_dir>/segments.jsonl with its state,
frame count, regions and SHA-256, ready for the forensic chain.
"""

import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evaluation"))

from temporal_policy import STATE_NORMAL, STATE_CRITICAL  # noqa: E402

DEFAULT_OFFSETS = {"q_high": -0.10, "q_med": -0.05, "q_bg": 0.10}
MAX_PENDING_MB = 256


def _merge(boxes, w, h, max_regions=8, pad=8, min_size=64):
    from native_roi_encoder import merge_boxes
    return merge_boxes(boxes, max_regions, pad, w, h, min_size) if boxes else []


class RoiSegmentRecorder:
    def __init__(self, out_dir, codec="libx265", crf=28, preset="veryfast",
                 offsets=None, max_pending_mb=MAX_PENDING_MB):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.codec, self.crf, self.preset = codec, crf, preset
        self.off = dict(DEFAULT_OFFSETS, **(offsets or {}))
        self._buf, self._boxes = [], []
        self._t = [None, None]          # wall-clock time of the segment's first / last frame
        self._room = threading.Condition()
        self._pending_bytes, self._max_pending = 0, int(max_pending_mb * 2 ** 20)
        self.held_s = 0.0               # time flush() waited for the encoder
        self.state = None
        self.w = self.h = self.fps = self.gop = None
        self._seq = 0
        self._q = queue.Queue()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()
        self.errors = []

    # ── public API ──────────────────────────────────────────────────────
    def set_state(self, state, w, h, fps, gop):
        """Call on every state change (same moment the encoder restarts)."""
        self.flush()
        self.state, self.w, self.h, self.fps, self.gop = state, w, h, fps, max(1, gop)

    def push(self, frame, rois):
        """frame: BGR uint8 at (self.w, self.h); rois: [{bbox, priority}] in
        frame coordinates. Call only for frames the decimator keeps."""
        if self.state is None:
            raise RuntimeError("set_state() must be called before push()")
        now = time.time()
        self._t = [now if not self._buf else self._t[0], now]
        self._buf.append(frame.tobytes())
        self._boxes.extend({"bbox": list(r["bbox"]), "priority": r.get("priority", "low")}
                           for r in rois)
        if len(self._buf) >= self.gop:
            self.flush()

    def record(self, frame, rois):
        """One kept frame as analysed (any size), with its ROIs in the same
        coordinates: scaled to the state's stored size, then push()."""
        h, w = frame.shape[:2]
        if (w, h) != (self.w, self.h):
            frame = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
        sx, sy = self.w / w, self.h / h
        self.push(frame, [{"bbox": [int(r["bbox"][0] * sx), int(r["bbox"][1] * sy),
                                    int(r["bbox"][2] * sx), int(r["bbox"][3] * sy)],
                           "priority": r.get("priority", "low")} for r in rois])

    def pending(self):
        """Segments handed over but not yet picked up by the encoder thread."""
        return self._q.qsize()

    def flush(self):
        if self._buf:
            size = sum(map(len, self._buf))
            t0 = time.monotonic()
            with self._room:
                while self._pending_bytes and self._pending_bytes + size > self._max_pending:
                    self._room.wait()
                self._pending_bytes += size
            self.held_s += time.monotonic() - t0
            self._q.put((self._seq, self.state, self.w, self.h, self.fps, self.gop,
                         self._buf, self._boxes, self._t))
            self._seq += 1
        self._buf, self._boxes = [], []

    def close(self, timeout=120):
        self.flush()
        self._q.put(None)
        self._worker.join(timeout)

    # ── worker ──────────────────────────────────────────────────────────
    def _chain(self, state, rects):
        f = []
        if state != STATE_CRITICAL:
            for x1, y1, x2, y2, pr in rects:
                q = self.off["q_high"] if pr == "high" else self.off["q_med"]
                f.append(f"addroi=x={x1}:y={y1}:w={x2 - x1}:h={y2 - y1}:qoffset={q}")
        qbg = self.off["q_bg"] if state == STATE_NORMAL else 0
        f.append(f"addroi=x=0:y=0:w=iw:h=ih:qoffset={qbg}")
        return ",".join(f)

    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            seq, state, w, h, fps, gop, frames, boxes, t = item
            size = sum(map(len, frames))
            try:
                self._encode(seq, state, w, h, fps, gop, frames, boxes, t)
            except Exception as e:      # never take the capture loop down
                self.errors.append(f"segment {seq}: {e}")
                print(f"[roi-recorder] segment {seq} failed: {e}")
            finally:
                del item, frames
                with self._room:
                    self._pending_bytes -= size
                    self._room.notify_all()

    def _encode(self, seq, state, w, h, fps, gop, frames, boxes, t=(None, None)):
        rects = _merge(boxes, w, h) if state != STATE_CRITICAL else []
        name = f"seg_{seq:06d}_{state}.mp4"
        path = os.path.join(self.out_dir, name)
        x265 = "log-level=error:open-gop=0" + (":scenecut=0" if state == STATE_NORMAL else "")
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", f"{fps:.6f}", "-i", "-", "-vf", self._chain(state, rects),
               "-an", "-c:v", self.codec, "-preset", self.preset, "-crf", str(self.crf),
               "-g", str(gop), "-keyint_min", str(max(1, gop // 2)), "-pix_fmt", "yuv420p"]
        if self.codec == "libx265":
            cmd += ["-x265-params", x265]
        cmd.append(path)
        t0 = time.time()
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        _, err = p.communicate(b"".join(frames))
        if p.returncode != 0:
            raise RuntimeError(f"ffmpeg rc={p.returncode}: {err.decode()[-300:]}")
        sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
        with open(os.path.join(self.out_dir, "segments.jsonl"), "a") as fh:
            fh.write(json.dumps({"seq": seq, "file": name, "state": state,
                                 "frames": len(frames), "fps": round(fps, 4),
                                 "size": [w, h], "bytes": os.path.getsize(path),
                                 "t_first": t[0], "t_last": t[1],
                                 "regions": [list(r) for r in rects],
                                 "offsets": self.off, "sha256": sha,
                                 "encode_s": round(time.time() - t0, 3)}) + "\n")
