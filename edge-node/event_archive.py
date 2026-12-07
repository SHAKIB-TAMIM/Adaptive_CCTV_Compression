#!/usr/bin/env python3
"""
Event archives as video (task 2.17).

The live node used to write each CRITICAL onset's evidence (the 15 s
pre-event buffer and the 10 s post window: original full-resolution frames,
every analysed frame) as q95 JPEGs, synchronously inside the capture loop.
That is ~0.8 MB per 1080p frame, ~300 MB per onset, and a multi-second
stall of the loop at the moment the event starts.

An EventArchive pipes those frames to one background ffmpeg encode per
event instead. Per event directory:

  archive.mp4    pre + post frames in capture order. H.264 (libx264 CRF 18,
                 preset veryfast), closed 2 s GOPs, fragmented MP4, so a
                 crash or power loss leaves a decodable clip up to the last
                 complete fragment.
  frames.jsonl   one line per encoded frame: k (index in the clip), part
                 (pre/post), frame_id, wall-clock t, ROIs, risk.
  event.json     event metadata, encoder settings, frame counts, status:
                 "recording" while open, then "complete" or "failed".
  manifest.json  forensic_chain hash chain over the three files above,
                 written only after the encode has finished.

Measured on 25 s of MEVA 1080p footage (G299, 375 frames at 15 fps):
12.1 MB per onset vs 297.9 MB as q95 JPEG (24.6x smaller), 40.5 dB PSNR to
the decoded source, encoded at ~45 fps on a 4-core CPU (faster than the
15 fps loop). The capture loop only enqueues frame references.

Memory: queued frames stay referenced until encoded, so the worst case is
the pre-buffer's frames plus the post frames not yet encoded (bounded by
the 25 s window per open event).
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evaluation"))

FORMAT = "video-v1"
ARCHIVE_ENCODER = {"codec": "libx264", "crf": 18, "preset": "veryfast", "gop_s": 2.0}
CLIP, FRAMES, EVENT = "archive.mp4", "frames.jsonl", "event.json"


class EventArchive:
    """One CRITICAL event: add() frames in order, close() once; the encode,
    event.json and the hash-chain manifest finish in a background thread."""

    def __init__(self, ev_dir, event, fps, size, encoder=None):
        self.dir = ev_dir
        os.makedirs(ev_dir, exist_ok=True)
        self.event = dict(event)
        self.fps = float(fps)
        self.w, self.h = int(size[0]), int(size[1])
        self.enc = dict(ARCHIVE_ENCODER, **(encoder or {}))
        self.status, self.error = "recording", None
        self.written = {"pre": 0, "post": 0}
        self.truncated = False
        self.encode_s = None
        self.manifest = None
        self._closed = False
        self._q = queue.Queue()
        self._write_event_json()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # ── capture-loop API (cheap, never blocks on encoding) ──────────────────
    def add(self, frame, meta, part):
        """frame: BGR uint8 (resized to the archive size if it differs);
        meta: {frame_id, t, rois, risk}; part: "pre" or "post". The caller
        must not modify `frame` afterwards."""
        if self._closed:
            raise RuntimeError("archive already closed")
        if part not in self.written:
            raise ValueError(f"part must be 'pre' or 'post', not {part!r}")
        self._q.put((frame, part, meta))

    def close(self, truncated=False):
        """End of the post window (truncated=True: cut short at shutdown)."""
        if not self._closed:
            self._closed = True
            self.truncated = bool(truncated)
            self._q.put(None)

    def join(self, timeout=None):
        """Wait for the encode and manifest; True when finished."""
        self._thread.join(timeout)
        return not self._thread.is_alive()

    @property
    def done(self):
        return not self._thread.is_alive()

    # ── worker ───────────────────────────────────────────────────────────────
    def _cmd(self, path):
        gop = max(1, int(round(self.enc["gop_s"] * self.fps)))
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.w}x{self.h}",
               "-r", f"{self.fps:.6f}", "-i", "-", "-an",
               "-c:v", self.enc["codec"], "-preset", str(self.enc["preset"]),
               "-crf", str(self.enc["crf"]), "-g", str(gop), "-keyint_min", str(gop),
               "-pix_fmt", "yuv420p",
               # fragment at every keyframe and flush it to disk at once:
               # without -flush_packets ffmpeg 6.1 holds all fragments in its
               # output buffer until exit, so a crash would lose the event
               "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
               "-flush_packets", "1"]
        if self.enc["codec"] == "libx265":
            cmd += ["-x265-params", "log-level=error:open-gop=0"]
        return cmd + [path]

    def _run(self):
        t0 = time.time()
        got_end = False
        err = []
        try:
            p = subprocess.Popen(self._cmd(os.path.join(self.dir, CLIP)),
                                 stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            drain = threading.Thread(target=lambda: err.append(p.stderr.read()), daemon=True)
            drain.start()
            k = 0
            with open(os.path.join(self.dir, FRAMES), "w") as fj:
                while True:
                    item = self._q.get()
                    if item is None:
                        got_end = True
                        break
                    frame, part, meta = item
                    if frame.shape[1] != self.w or frame.shape[0] != self.h:
                        frame = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
                    p.stdin.write(frame.tobytes())
                    fj.write(json.dumps({"k": k, "part": part, **meta}) + "\n")
                    self.written[part] += 1
                    k += 1
            p.stdin.close()
            rc = p.wait()
            drain.join(5)
            if rc != 0:
                raise RuntimeError(f"ffmpeg rc={rc}: {b''.join(err).decode(errors='replace')[-300:]}")
            self.status = "complete"
        except Exception as e:          # never take the capture loop down
            self.status, self.error = "failed", str(e)
            print(f"[event-archive] {os.path.basename(self.dir)} failed: {e}")
            while not got_end:          # release queued frames
                got_end = self._q.get() is None
        finally:
            self.encode_s = round(time.time() - t0, 3)
            self._write_event_json()
        if self.status == "complete":
            try:
                from forensic_chain import write_manifest
                self.manifest = write_manifest(self.dir)
                print(f"[forensic-chain] {os.path.basename(self.dir)}: {self.manifest['files']} files "
                      f"tip={self.manifest['tip'][:12]}...")
            except Exception as e:
                self.status, self.error = "failed", f"manifest: {e}"
                self._write_event_json()
                print(f"[forensic-chain] manifest failed: {e}")

    def _write_event_json(self):
        doc = {"format": FORMAT, **self.event, "status": self.status,
               "fps_nominal": self.fps, "size": [self.w, self.h],
               "encoder": self.enc, "frames": dict(self.written),
               "post_truncated": self.truncated, "encode_s": self.encode_s,
               "error": self.error, "files": [CLIP, FRAMES, EVENT]}
        tmp = os.path.join(self.dir, EVENT + ".part")
        with open(tmp, "w") as f:
            json.dump(doc, f, indent=1)
        os.replace(tmp, os.path.join(self.dir, EVENT))


def verify_archive(ev_dir):
    """Hash chain (forensic_chain.verify_event) plus content checks: the clip
    decodes to exactly the frames listed in frames.jsonl, which match the
    counts in event.json. Returns (ok, report)."""
    from forensic_chain import verify_event
    ok, rep = verify_event(ev_dir)
    rep = dict(rep, chain_ok=ok)
    try:
        ev = json.load(open(os.path.join(ev_dir, EVENT)))
        lines = [json.loads(l) for l in open(os.path.join(ev_dir, FRAMES))]
        cap = cv2.VideoCapture(os.path.join(ev_dir, CLIP))
        n = 0
        while cap.read()[0]:
            n += 1
        cap.release()
        parts = {"pre": sum(l["part"] == "pre" for l in lines),
                 "post": sum(l["part"] == "post" for l in lines)}
        rep.update(decoded=n, listed=len(lines), parts=parts, status=ev.get("status"))
        content_ok = (n == len(lines) and parts == ev.get("frames")
                      and [l["k"] for l in lines] == list(range(len(lines)))
                      and ev.get("status") == "complete")
    except Exception as e:
        rep["content_error"] = str(e)
        content_ok = False
    rep["content_ok"] = content_ok
    return ok and content_ok, rep
