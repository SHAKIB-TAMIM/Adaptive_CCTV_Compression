#!/usr/bin/env python3
"""
The stored stream of one camera, recording policy v2 (temporal_policy.POLICIES).

Every analysed frame goes in with its state; the recorder decides what is kept:

  size and rate   follow the state (NORMAL 640 px at 2 fps, ALERT 854 px at the
                  full rate), kept for linger_s after ALERT (StorageState).
  still areas     are not sent again (still_hold): detections, what moves and
                  every visible change are live, the rest repeats the pixels
                  last sent. All of it has one quality, so there are no region
                  offsets and any encoder can be used.
  events          are stored once. While an event clip is being recorded (the
                  `clip` argument) the clip holds every frame at full size, and
                  the stream writes one line that refers to it. When the clip
                  ends or fails the stream goes on with that frame.

Frames are streamed into a running encoder (one file per key-frame interval,
20 s) instead of being collected for a whole GOP and encoded at its end
(roi_recorder, policy v1): memory stays small, and a power cut loses a few
seconds, because the file is written in fragments of FRAGMENT_S.

Scaling, holding and encoding run in their own thread. At most MAX_WAIT_S of
frames wait for it; then the capture loop waits too, so no frame is lost.

send_to: the encoder's packets also go to that URL (encoder_output), so the live
stream is the stored one. keep_gb: the oldest files of this camera are deleted
when its stream takes more room than that (event clips are not its files); a
restarted node goes on with the next file number.

<out_dir>/segments.jsonl gets one line per file (state, frames, size, times,
share of live blocks, SHA-256), one per event clip ("archive": id) and one per
deletion ("deleted": names), in the order of time.
"""

import collections
import glob
import hashlib
import json
import os
import re
import subprocess
import threading
import time

from encoder_output import output_args
from i420 import I420
from still_hold import StillHold
from temporal_policy import (POLICIES, StateFrameDecimator, StorageState, state_gop,
                             state_output_fps, state_size)

MAX_WAIT_S = 4.0
FRAGMENT_S = 5.0
# info=0: x265 otherwise writes 2 KB about itself into every file, a tenth of
# a quiet 20 s
X265 = "log-level=error:open-gop=0:scenecut=0:info=0"


class HoldRecorder:
    """frame(...) with every analysed frame, close() at the end."""

    def __init__(self, out_dir, fps, src_size, policy="v2", codec="libx265", crf=28, preset="veryfast",
                 max_wait_s=MAX_WAIT_S, send_to=None, keep_gb=None):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.send_to, self.keep = send_to, keep_gb * 1e9 if keep_gb else None
        old = sorted(glob.glob(os.path.join(glob.escape(out_dir), "seg_*.mp4")))
        self._files = collections.deque((os.path.basename(f), os.path.getsize(f)) for f in old)
        self.fps, self.src = float(fps), (int(src_size[0]), int(src_size[1]))
        self.p = policy if isinstance(policy, dict) else POLICIES[policy]
        self.codec, self.crf, self.preset = codec, crf, preset
        self.storage = StorageState(self.p["linger_s"])
        self.decimator = StateFrameDecimator(self.fps, self.p["state_fps"])
        self.state = None               # stored state of the last frame
        self.archive = None             # id of the event clip that records instead
        self.errors, self.held_s = [], 0.0
        self._seq, self._seg, self._ref = self._next_number(), None, None
        self._max = max(2, int(round(max_wait_s * self.fps)))
        self._q, self._room = collections.deque(), threading.Condition()
        self._done = False
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def _next_number(self):
        """After the last file ever written here, deleted ones included."""
        names = [f for f, _ in self._files]
        try:
            with open(os.path.join(self.out_dir, "segments.jsonl")) as fh:
                names += re.findall(r'"file": "(seg_\d+)', fh.read())
        except OSError:
            pass
        return 1 + max((int(n.split("_")[1]) for n in names), default=-1)

    def format(self, state):
        """(width, height, frames per key-frame interval) a state is stored in."""
        w, h = state_size(state, *self.src, self.p["width"])
        return w - w % 2, h - h % 2, state_gop(self.fps, state, self.p["state_fps"], self.p["gop_s"])

    # ── capture loop ────────────────────────────────────────────────────
    def frame(self, state, frame, rois=(), t=None, frame_id=None, new=None, whole=False, clip=None):
        """One analysed frame. frame: BGR at the camera's size, not modified
        afterwards; rois: [{"bbox": ...}] in its coordinates; new / whole:
        MotionRegions.mask / .whole of this frame; clip: id of the event clip
        that holds this frame (EvidenceRecorder.recording), None if none does."""
        t = time.time() if t is None else t
        state = self.storage.step(state, t)
        if clip != self.archive:
            self._hand_over(clip, t, frame_id)
        if self.archive is not None:
            self._ref["frames"] += 1
            self._ref["t_last"], self._ref["last_frame_id"] = t, frame_id
            return
        if state != self.state:
            self.state = state
            self._put(("cut",))
        if not self.decimator.keep(state):
            return
        self._put(("frame", state, frame, [list(r["bbox"]) for r in rois], t, frame_id,
                   new, bool(whole)))

    def _hand_over(self, clip, t=None, frame_id=None):
        """From this frame on the event clip `clip` records; None: the stream."""
        if self.archive is None:
            self._put(("cut",))
        else:
            self._put(("ref", self._ref))
        self.archive, self._ref = clip, None
        if clip is None:
            self.state = None
            self.decimator.restart()
        else:
            self._ref = {"archive": clip, "frames": 0, "t_first": t, "t_last": t,
                         "first_frame_id": frame_id, "last_frame_id": frame_id}

    def pending(self):
        """Frames handed over and not yet taken by the encoder thread."""
        return sum(x[0] == "frame" for x in list(self._q))

    def close(self, timeout=120):
        if self.archive is not None:
            self._hand_over(None)
        with self._room:
            self._q.append(("cut",))
            self._done = True
            self._room.notify_all()
        self._worker.join(timeout)

    def _put(self, item):
        with self._room:
            if item[0] == "frame" and len(self._q) >= self._max:
                t0 = time.monotonic()
                while len(self._q) >= self._max and not self._done:
                    self._room.wait(1.0)
                self.held_s += time.monotonic() - t0
            self._q.append(item)
            self._room.notify_all()

    # ── encoder thread ──────────────────────────────────────────────────
    def _run(self):
        while True:
            with self._room:
                while not self._q and not self._done:
                    self._room.wait()
                if not self._q:
                    return
                item = self._q.popleft()
                self._room.notify_all()
            try:
                if item[0] == "frame":
                    self._write(*item[1:])
                else:
                    self._end_segment()
                    if item[0] == "ref":
                        self._log({"seq": None, "file": None, "state": "event", "fps": round(self.fps, 4), **item[1]})
            except Exception as e:      # never take the capture loop down
                self.errors.append(str(e))
                print(f"[hold-recorder] {e}")
                self._drop_segment()

    def _write(self, state, frame, boxes, t, frame_id, new, whole):
        s = self._seg
        if s is None or s["frames"] >= s["gop"]:
            self._end_segment()             # the next file of the same stream goes on holding
            s = self._start_segment(state, s)
        fx, fy = s["w"] / frame.shape[1], s["h"] / frame.shape[0]
        out = s["hold"].apply(s["i420"](frame), new,
                              [[b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy] for b in boxes], whole)
        s["p"].stdin.write(out.data)
        s["live"] += s["hold"].live
        if not s["frames"]:
            s["t"][0], s["ids"][0] = t, frame_id
        s["t"][1], s["ids"][1] = t, frame_id
        s["frames"] += 1

    def _start_segment(self, state, before=None):
        w, h, gop = self.format(state)
        fps = state_output_fps(self.fps, state, self.p["state_fps"])
        name = f"seg_{self._seq:06d}_{state}.mp4"
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
               "-an", "-c:v", self.codec, "-preset", self.preset, "-crf", str(self.crf),
               "-g", str(gop), "-keyint_min", str(gop), "-pix_fmt", "yuv420p"]
        cmd += ["-x265-params", X265] if self.codec == "libx265" else ["-sc_threshold", "0"]
        cmd += output_args(os.path.join(self.out_dir, name), "+empty_moov+default_base_moof", self.send_to, FRAGMENT_S)
        # its own session: Ctrl+C in the node's terminal must not end it before its last frame
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        if before is None:
            hold, i420 = StillHold(w, h, fps), I420(w, h)
        else:
            hold, i420 = before["hold"], before["i420"]
            hold.reset()
        self._seg = {"p": p, "seq": self._seq, "name": name, "state": state, "w": w, "h": h, "fps": fps, "gop": gop,
                     "hold": hold, "i420": i420, "frames": 0, "live": 0.0, "t": [None, None], "ids": [None, None]}
        self._seq += 1
        return self._seg

    def _end_segment(self):
        s, self._seg = self._seg, None
        if s is None:
            return
        p = s["p"]
        p.stdin.close()
        err = p.stderr.read()
        p.stderr.close()
        if p.wait() != 0:
            raise RuntimeError(f"segment {s['seq']}: ffmpeg rc={p.returncode}: {err.decode(errors='replace')[-300:]}")
        path = os.path.join(self.out_dir, s["name"])
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        self._log({"seq": s["seq"], "file": s["name"], "state": s["state"], "frames": s["frames"],
                   "fps": round(s["fps"], 4), "size": [s["w"], s["h"]], "bytes": os.path.getsize(path),
                   "t_first": s["t"][0], "t_last": s["t"][1],
                   "first_frame_id": s["ids"][0], "last_frame_id": s["ids"][1],
                   "live": round(s["live"] / max(1, s["frames"]), 4), "sha256": sha})
        self._files.append((s["name"], os.path.getsize(path)))
        self._make_room()

    def _make_room(self):
        """keep_gb: delete the oldest files, never the newest one."""
        gone, total = [], sum(n for _, n in self._files)
        while self.keep and total > self.keep and len(self._files) > 1:
            name, n = self._files.popleft()
            total -= n
            try:
                os.remove(os.path.join(self.out_dir, name))
            except FileNotFoundError:
                continue
            gone.append(name)
        if gone:
            self._log({"seq": None, "file": None, "state": "deleted", "deleted": gone, "t_first": time.time()})

    def _drop_segment(self):
        s, self._seg = self._seg, None
        if s is not None:
            s["p"].kill()
            s["p"].wait()

    def _log(self, line):
        with open(os.path.join(self.out_dir, "segments.jsonl"), "a") as fh:
            fh.write(json.dumps(line) + "\n")
