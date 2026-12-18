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
                 (pre/post), frame_id, wall-clock t, ROIs, risk, and sig, the
                 frame's perceptual signature (perceptual_hash, task 4.7).
                 With the fine signature (policy v2) it is packed when the
                 event ends: frames.jsonl.gz (read_frames reads both).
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

Encoder (2026-12-17): CRF 18 is recording policy v1. Policy v2 stores the
event only here (hold_recorder pauses meanwhile) and at CRF 23; with "gpu" the
graphics chip encodes (H.264 through VA-API, constant QP 23), which costs about
a fifth more space at the same quality and a fraction of the time. If the chip
refuses, the same frames go to x264 and later archives start there.

Coalescing (2026-12-07, EvidenceRecorder): each onset used to get its own
archive with a copy of the whole pre-event buffer and its own post window,
so onsets less than 25 s apart stored and encoded the same frames two or
more times, with concurrent encodes. The nodes now keep one archive open per
camera: an onset while it is open joins it (window extended, onset listed in
event.json); a new archive stores only the frames no earlier archive holds
and references the rest ("pre_ref"); verify_onset() checks one onset's full
window across archives. Archived time is the union of the onsets' windows,
not their sum (format video-v2; video-v1 archives verify as before).
"""

import gzip
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evaluation"))
import perceptual_hash as ph  # noqa: E402
from encoder_output import output_args  # noqa: E402
from i420 import I420  # noqa: E402

FORMAT = "video-v2"          # v2: coalesced (onsets, pre_ref, continues); v1: one onset
ARCHIVE_ENCODER = {"codec": "libx264", "crf": 18, "preset": "veryfast", "gop_s": 2.0}
ARCHIVE_ENCODERS = {                    # policy v2 (--archive-encoder)
    "x264": {"codec": "libx264", "crf": 23, "preset": "veryfast", "gop_s": 2.0, "signature": ph.FINE},
    "gpu": {"codec": "h264_vaapi", "qp": 23, "device": "/dev/dri/renderD128", "gop_s": 2.0,
            "signature": ph.FINE},
}
REFEED = 30                             # frames kept until the first encoder has proved itself
CLIP, FRAMES, EVENT = "archive.mp4", "frames.jsonl", "event.json"
PACKED = FRAMES + ".gz"


def _vaapi_env(enc):
    """Environment for ffmpeg: Intel's current VA-API driver unless one is set
    (the older one that libva may pick first cannot encode here)."""
    if enc.get("codec") != "h264_vaapi" or "LIBVA_DRIVER_NAME" in os.environ:
        return None
    return dict(os.environ, LIBVA_DRIVER_NAME="iHD")


def frames_file(ev_dir):
    """Name of the archive's list of frames: plain while recording, then packed."""
    return PACKED if not os.path.exists(os.path.join(ev_dir, FRAMES)) \
        and os.path.exists(os.path.join(ev_dir, PACKED)) else FRAMES


def read_frames(path):
    """The lines of an archive (its directory) or of one frames.jsonl[.gz]."""
    if os.path.isdir(path):
        path = os.path.join(path, frames_file(path))
    with open(path, "rb") as f:
        packed = f.read(2) == b"\x1f\x8b"
    with (gzip.open if packed else open)(path, "rt") as f:
        return [json.loads(x) for x in f]


def pack(src, dst):
    """src, gzipped, as dst: no name and no time inside, so equal lines give equal files."""
    with open(src, "rb") as f, open(dst + ".part", "wb") as g, \
            gzip.GzipFile("", "wb", 9, g, mtime=0) as z:
        z.write(f.read())
    os.replace(dst + ".part", dst)


def _finish(p):
    try:
        p.stdin.close()
    except BrokenPipeError:
        pass
    return p.wait()


def stop_event():
    """An Event that Ctrl+C and SIGTERM (stop.sh, a shutdown of the machine) set: a
    node then ends its loop and finishes its files; an open clip has no manifest
    before that. Not an exception: Python 3.12 takes a thread whose join() was
    interrupted by one for finished. A second Ctrl+C ends the process at once."""
    ev = threading.Event()

    def stop(sig, _frame):
        if sig == signal.SIGINT and ev.is_set():
            raise KeyboardInterrupt
        ev.set()
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    return ev


class EventArchive:
    """One CRITICAL event: add() frames in order, close() once; the encode,
    event.json and the hash-chain manifest finish in a background thread.
    send_to: URL that gets the clip's packets too (encoder_output)."""

    def __init__(self, ev_dir, event, fps, size, encoder=None, send_to=None):
        self.dir, self.send_to = ev_dir, send_to
        os.makedirs(ev_dir, exist_ok=True)
        self.event = dict(event)
        self.fps = float(fps)
        self.w, self.h = int(size[0]), int(size[1])
        enc = dict(encoder or {})
        self.signature = enc.pop("signature", ph.VERSION)
        if self.signature != ph.VERSION:       # these archives hold I420 planes: even size
            self.w, self.h = self.w - self.w % 2, self.h - self.h % 2
        self.enc = enc if enc.get("codec") == "h264_vaapi" else dict(ARCHIVE_ENCODER, **enc)
        self.fell_back = None                  # why the first encoder was given up
        self.status, self.error = "recording", None
        self.written = {"pre": 0, "post": 0}
        self.truncated = False
        self.encode_s = None
        self.manifest = None
        self._i420 = self._planes = None
        self._closed = False
        self._q = queue.Queue()
        self._lock = threading.Lock()          # event.json: capture loop and worker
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

    def add_onset(self, onset):
        """A further CRITICAL onset recorded by this (coalesced) archive."""
        with self._lock:
            self.event.setdefault("onsets", []).append(dict(onset))
        self._write_event_json()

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

    def pending(self):
        """Frames added and not yet taken by the encoder thread."""
        return self._q.qsize()

    # ── worker ───────────────────────────────────────────────────────────────
    def _cmd(self, path):
        gop = max(1, int(round(self.enc["gop_s"] * self.fps)))
        gpu = self.enc["codec"] == "h264_vaapi"
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        if gpu:
            cmd += ["-vaapi_device", self.enc["device"]]
        cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24" if self.signature == ph.VERSION else "yuv420p",
                "-s", f"{self.w}x{self.h}", "-r", f"{self.fps:.6f}", "-i", "-", "-an"]
        if gpu:
            cmd += ["-vf", "format=nv12,hwupload", "-c:v", "h264_vaapi", "-rc_mode", "CQP",
                    "-qp", str(self.enc["qp"]), "-g", str(gop)]
        else:
            cmd += ["-c:v", self.enc["codec"], "-preset", str(self.enc["preset"]),
                    "-crf", str(self.enc["crf"]), "-g", str(gop), "-keyint_min", str(gop),
                    "-pix_fmt", "yuv420p"]
        # fragment at every keyframe and flush it to disk at once: without
        # -flush_packets ffmpeg 6.1 holds all fragments in its output buffer
        # until exit, so a crash would lose the event
        if self.enc["codec"] == "libx265":
            cmd += ["-x265-params", "log-level=error:open-gop=0"]
        return cmd + output_args(path, "+frag_keyframe+empty_moov+default_base_moof", self.send_to)

    def _start(self):
        # its own session: Ctrl+C in the node's terminal must not end it before its last frame
        p = subprocess.Popen(self._cmd(os.path.join(self.dir, CLIP)), env=_vaapi_env(self.enc),
                             stdin=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        err = []
        drain = threading.Thread(target=lambda: err.append(p.stderr.read()), daemon=True)
        drain.start()
        return p, drain, err

    def _retry_on_cpu(self, p, drain, err, first):
        """The graphics chip refused the clip: the same frames go to x264."""
        p.kill()
        p.wait()
        drain.join(5)
        self.fell_back = b"".join(err).decode(errors="replace").strip()[-200:] or "encoder stopped"
        print(f"[event-archive] {os.path.basename(self.dir)}: GPU encoder failed ({self.fell_back}); using x264")
        self.enc = {k: v for k, v in dict(ARCHIVE_ENCODERS["x264"], gop_s=self.enc["gop_s"]).items()
                    if k != "signature"}
        p, drain, err = self._start()
        for frame in first:
            p.stdin.write(self._pixels(frame))
        return p, drain, err

    def _pixels(self, frame):
        """The frame as the encoder reads it; with the fine signature its I420
        planes, which the signature is taken from as well."""
        if self.signature == ph.VERSION:
            if frame.shape[1] != self.w or frame.shape[0] != self.h:
                frame = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
            self._planes = frame
        else:
            if self._i420 is None:
                self._i420 = I420(self.w, self.h)
            self._planes = self._i420(frame)
        return np.ascontiguousarray(self._planes).data

    def _run(self):
        t0 = time.time()
        got_end = False
        # the first frames, while a GPU encoder can still be replaced
        first = [] if self.enc["codec"] == "h264_vaapi" else None
        signer = ph.Signer(self.signature)
        try:
            p, drain, err = self._start()
            k = 0
            with open(os.path.join(self.dir, FRAMES), "w") as fj:
                while True:
                    item = self._q.get()
                    if item is None:
                        got_end = True
                        break
                    frame, part, meta = item
                    if first is not None:
                        first.append(frame)
                    try:
                        p.stdin.write(self._pixels(frame))
                        if first is not None and len(first) == REFEED:
                            p.stdin.flush()
                            first = None if p.poll() is None else first
                    except BrokenPipeError:
                        if first is None:
                            raise
                        p, drain, err = self._retry_on_cpu(p, drain, err, first)
                        first = None
                    fj.write(json.dumps({"k": k, "part": part, **meta, "sig": signer(self._planes)}) + "\n")
                    self.written[part] += 1
                    k += 1
            rc = _finish(p)
            if rc != 0 and first is not None:       # a clip shorter than REFEED frames
                p, drain, err = self._retry_on_cpu(p, drain, err, first)
                rc = _finish(p)
            drain.join(5)
            if rc != 0:
                raise RuntimeError(f"ffmpeg rc={rc}: {b''.join(err).decode(errors='replace')[-300:]}")
            if self.signature != ph.VERSION:
                plain = os.path.join(self.dir, FRAMES)
                pack(plain, os.path.join(self.dir, PACKED))
                os.remove(plain)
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
        with self._lock:
            doc = {"format": FORMAT, **self.event, "status": self.status,
                   "fps_nominal": self.fps, "size": [self.w, self.h],
                   "encoder": dict(self.enc, **({"fell_back": self.fell_back} if self.fell_back else {})),
                   "frames": dict(self.written),
                   "post_truncated": self.truncated, "encode_s": self.encode_s,
                   "error": self.error, "signature": self.signature, "files": [CLIP, frames_file(self.dir), EVENT]}
            doc = json.loads(json.dumps(doc))          # a snapshot (onsets may grow)
            tmp = os.path.join(self.dir, EVENT + ".part")
            with open(tmp, "w") as f:
                json.dump(doc, f, indent=1)
            os.replace(tmp, os.path.join(self.dir, EVENT))


class EvidenceRecorder:
    """CRITICAL-event evidence of one camera, with coalesced archives.

    One archive is open at a time. An onset while it is open joins it: the
    window is extended to onset + post_s and the onset is listed in the
    archive's event.json ("onsets"). An onset with no archive open opens one
    holding the pre-event buffer minus the frames that earlier archives
    already hold; those are referenced by archive id and frame-id range
    ("pre_ref"). An archive that has been open for max_s closes and recording
    continues in a new one that references it ("continues"), so manifests
    are never held back for long. Every onset keeps its own event id; the
    archived time is the union of the onsets' [t - pre_s, t + post_s]
    windows, and of the time the state is CRITICAL if the caller says so.
    `private` set while an archive that is being sent is open also closes it. The
    capture loop calls onset() at a CRITICAL onset, then frame() with every
    analysed frame, close() at shutdown."""

    def __init__(self, root, camera_id, pre_s, post_s, fps, encoder=None, max_s=300.0, max_wait_s=None,
                 send_to=None):
        self.root, self.camera_id, self.send_to = root, camera_id, send_to
        self.pre_s, self.post_s, self.fps = float(pre_s), float(post_s), float(fps)
        self.encoder, self.max_s = encoder, float(max_s)
        self.max_wait_s = max_wait_s        # policy v2: bound of the backlog, see _throttle
        self.held_s = 0.0                   # time the capture loop waited for the encoder
        self.private = False     # set by the node: clips hold the original pixels, so none is sent then
        self.cur = None          # the open archive: arc, id, base, part, until, t0, size
        self.held = []           # recent archives' frame-id ranges: [id, first, last]
        self.archives = []       # EventArchive objects whose encode may still run

    @property
    def open_id(self):
        return self.cur["id"] if self.cur else None

    @property
    def recording(self):
        """Id of the open archive while its encoder works, else None: what the
        stored stream may leave out (hold_recorder). Also None for an archive that
        is kept back from the live stream."""
        arc = self.cur["arc"] if self.cur else None
        if arc is None or arc.status != "recording" or (self.send_to and not arc.send_to):
            return None
        return self.cur["id"]

    def onset(self, event, pre_buffer, size, now_t):
        """event: the onset record (event_id, onset_frame_id, onset_t, ...);
        pre_buffer: the pre-event buffer's entries ({"frame", **meta}, oldest
        first). Returns the id of the archive recording the onset's window."""
        event = dict(event)
        if self.cur is not None:
            self.cur["until"] = max(self.cur["until"], now_t + self.post_s)
            self.cur["arc"].add_onset(event)
            return self.cur["id"]
        def holder(fid):
            return next((h[0] for h in self.held if h[1] <= fid <= h[2]), None)

        new, pre_ref = [], []
        for e in pre_buffer:
            arc_id = holder(e["frame_id"])
            if arc_id is None:
                new.append(e)
            elif pre_ref and pre_ref[-1]["archive_id"] == arc_id \
                    and pre_ref[-1]["last_frame_id"] == e["frame_id"] - 1:
                pre_ref[-1]["last_frame_id"] = e["frame_id"]
            else:
                pre_ref.append({"archive_id": arc_id, "first_frame_id": e["frame_id"],
                                "last_frame_id": e["frame_id"]})
        self._open(event["event_id"], event["event_id"], 1, event, size, now_t,
                   now_t + self.post_s, pre_ref=pre_ref)
        for e in new:
            self._add(e["frame"], {k: v for k, v in e.items() if k != "frame"}, "pre")
        return self.cur["id"]

    def frame(self, frame, meta, now_t, critical=False):
        """Every analysed frame (after onset() for an onset frame): recorded
        while an archive is open; the archive closes when its window ends, not
        before the state has left CRITICAL (critical=False)."""
        cur = self.cur
        if cur is None:
            return
        if (now_t - cur["t0"] >= self.max_s and (now_t < cur["until"] or critical)) \
                or (self.private and cur["arc"].send_to):
            cur["arc"].close()
            carry = {k: cur["arc"].event[k] for k in ("risk_model",) if k in cur["arc"].event}
            self._open(f"{cur['base']}_part{cur['part'] + 1}", cur["base"], cur["part"] + 1,
                       {"event_id": None, **carry}, cur["size"], now_t, cur["until"],
                       continues=cur["id"])
        self._add(frame, meta, "post")
        self._throttle()
        if now_t >= self.cur["until"] and not critical:
            self.cur["arc"].close()
            print(f"[evidence] window complete: {self.cur['id']} "
                  f"({len(self.cur['arc'].event.get('onsets', []))} onset(s), encoding in background)")
            self.cur = None

    def _throttle(self):
        """An archive that stays open through a long event must not fill the
        memory when its encoder is slower than the camera: with more than the
        pre-event buffer and max_wait_s of frames waiting, the capture loop
        waits as well. No frame is lost; the loop runs at the encoder's rate."""
        if self.max_wait_s is None:
            return
        limit = int((self.pre_s + self.max_wait_s) * self.fps)
        t0 = time.monotonic()
        while sum(a.pending() for a in self.archives if a.status == "recording") > limit:
            time.sleep(0.01)
            self.held_s += time.monotonic() - t0
            t0 = time.monotonic()

    def close(self, truncated=True):
        """Shutdown: close the open archive (its window cut short)."""
        if self.cur is not None:
            self.cur["arc"].close(truncated=truncated)
            self.cur = None

    def join(self, timeout=None):
        """Wait for the encodes; returns the archives still running."""
        return [a for a in self.archives if not a.join(timeout)]

    def _open(self, arc_id, base, part, event, size, now_t, until, pre_ref=None, continues=None):
        doc = dict(event, archive_id=arc_id, camera_id=self.camera_id,
                   pre_seconds=self.pre_s, post_seconds=self.post_s, max_seconds=self.max_s,
                   onsets=[event] if event.get("event_id") else [],
                   pre_ref=pre_ref or [], continues=continues)
        if any(a.fell_back or (a.status == "failed" and a.enc["codec"] == "h264_vaapi") for a in self.archives):
            self.encoder = ARCHIVE_ENCODERS["x264"]     # do not try the GPU again
        arc = EventArchive(os.path.join(self.root, arc_id), doc, fps=self.fps, size=size,
                           encoder=self.encoder, send_to=None if self.private else self.send_to)
        self.archives = [a for a in self.archives if not a.done] + [arc]
        self.cur = {"arc": arc, "id": arc_id, "base": base, "part": part, "until": until,
                    "t0": now_t, "size": size}

    def _add(self, frame, meta, part):
        self.cur["arc"].add(frame, meta, part)
        fid = meta["frame_id"]
        if self.held and self.held[-1][0] == self.cur["id"]:
            self.held[-1][2] = fid
        else:
            self.held.append([self.cur["id"], fid, fid])
        # ranges older than the pre-event window can never be referenced again
        horizon = fid - int(2 * self.pre_s * self.fps) - 1
        self.held = [h for h in self.held if h[2] >= horizon]


def onset_union_seconds(onset_ts, pre_s, post_s, start_t=None, end_t=None):
    """Archived seconds for a list of onset times: (sum of the windows, as
    one archive per onset; union of the windows, as coalesced archives;
    number of coalesced archives). Windows are clipped to [start_t, end_t]."""
    wins = []
    for t in sorted(onset_ts):
        a, b = t - pre_s, t + post_s
        if start_t is not None:
            a = max(a, start_t)
        if end_t is not None:
            b = min(b, end_t)
        if b > a:
            wins.append((a, b))
    total = sum(b - a for a, b in wins)
    union, groups, cur = 0.0, 0, None
    for a, b in wins:
        if cur is None or a > cur[1]:
            if cur is not None:
                union += cur[1] - cur[0]
            cur, groups = [a, b], groups + 1
        else:
            cur[1] = max(cur[1], b)
    if cur is not None:
        union += cur[1] - cur[0]
    return total, union, groups


def _archives_in(root):
    out = {}
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isfile(os.path.join(d, EVENT)):
            try:
                out[name] = (d, json.load(open(os.path.join(d, EVENT))))
            except Exception:
                continue
    return out


def find_onset(root, event_id):
    """(archive directory, onset record) of an onset: its own archive or the
    coalesced archive that lists it; (None, None) if not found."""
    for name, (d, ev) in _archives_in(root).items():
        for o in ev.get("onsets") or ([ev] if ev.get("event_id") else []):
            if o.get("event_id") == event_id:
                return d, dict(o, pre_seconds=ev.get("pre_seconds"), post_seconds=ev.get("post_seconds"))
    return None, None


def verify_onset(root, event_id, slack_frames=2, slack_s=0.5, margin_s=5.0):
    """One onset's evidence window [t - pre_s, t + post_s], across the archives
    of its camera that hold frames of it (the onset's archive, the ones its
    pre_ref names, continuations): each must verify (verify_archive), and
    their frames must cover the window without frame-id gaps. Coverage runs
    to the recorded frame on either side of the window when there is one
    (the frame that closed the window is usually just after it); frames are
    gathered within margin_s of the window by wall-clock time, as frame ids
    restart with the node. The window may start at the node's first
    analysed frame (id 1) and end early when the archive was truncated at
    shutdown. Returns (ok, report)."""
    d, onset = find_onset(root, event_id)
    if d is None:
        return False, {"event_id": event_id, "error": "onset not found"}
    t_on, pre_s, post_s = onset["onset_t"], onset["pre_seconds"], onset["post_seconds"]
    lo, hi = t_on - pre_s, t_on + post_s
    archives = _archives_in(root)
    own = archives[os.path.basename(d)][1]
    cam = own.get("camera_id")
    fp = 1.0 / max(float(own.get("fps_nominal") or 15.0), 1e-6)
    frames, src = {}, {}            # frame_id -> t, frame_id -> archive name
    for name, (ad, ev) in archives.items():
        if ev.get("camera_id") != cam:
            continue
        try:
            lines = read_frames(ad)
        except OSError:
            continue
        for l in lines:
            if lo - margin_s <= l["t"] <= hi + margin_s:
                frames[l["frame_id"]], src[l["frame_id"]] = l["t"], name
    win = sorted(f for f, t in frames.items() if lo - 1e-6 <= t <= hi + 1e-6)
    rep = {"event_id": event_id, "archive": os.path.basename(d), "frames": len(win)}
    if not win:
        return False, dict(rep, archives=[], error="no frames in the window")
    before, after = win[0] - 1, win[-1] + 1
    cov_lo = frames[before] if before in frames else frames[win[0]]
    cov_hi = frames[after] if after in frames else frames[win[-1]]
    used, truncated = [], False
    for name in sorted({src[f] for f in win + [x for x in (before, after) if x in frames]}):
        ad, ev = archives[name]
        ok, _ = verify_archive(ad)
        used.append({"archive": name, "ok": ok,
                     "frames_in_window": sum(1 for f in win if src[f] == name)})
        truncated |= bool(ev.get("post_truncated"))
    rep["archives"] = used
    rep["no_frame_id_gaps"] = win == list(range(win[0], win[-1] + 1))
    rep["pre_span_s"] = round(min(t_on - cov_lo, pre_s), 2)
    rep["post_span_s"] = round(min(cov_hi - t_on, post_s), 2)
    rep["pre_ok"] = rep["pre_span_s"] >= pre_s - slack_frames * fp - slack_s or win[0] == 1
    rep["post_ok"] = truncated or rep["post_span_s"] >= post_s - slack_frames * fp
    rep["archives_ok"] = all(u["ok"] for u in used)
    ok = rep["no_frame_id_gaps"] and rep["pre_ok"] and rep["post_ok"] and rep["archives_ok"]
    return ok, rep


def verify_archive(ev_dir):
    """Hash chain (forensic_chain.verify_event) plus content checks: the clip
    decodes to exactly the frames listed in frames.jsonl, which match the
    counts in event.json. Returns (ok, report)."""
    from forensic_chain import verify_event
    ok, rep = verify_event(ev_dir)
    rep = dict(rep, chain_ok=ok)
    try:
        ev = json.load(open(os.path.join(ev_dir, EVENT)))
        lines = read_frames(ev_dir)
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


# ── content verification: the perceptual tier (task 4.7) ───────────────────
# Decision rule for a matched frame pair: a cell is changed when its residual
# (perceptual_hash.compare) exceeds tau + k_grad * the recorded cell's edge
# strength; a frame is globally adjusted when gain / offset leave the
# tolerances. Calibrated on DEV archives by evaluation/forensics_v2.py.
CONTENT_RULE = {"tau": 20.0, "k_grad": 0.0, "gain_tol": 0.2, "offset_tol": 25.0,
                "align_scale": 20.0, "align_cap": 4.0, "gap": 2.5, "band": 60}


def decode_frames(path, planes=False):
    """BGR frames of a clip (planes=True: its I420 planes, at an even size),
    decoded by the system ffmpeg (any codec it supports; OpenCV's bundled
    decoder returned no frames for AV1 here)."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height", "-of", "json", str(path)],
                           capture_output=True, text=True)
    st = (json.loads(probe.stdout or "{}").get("streams") or [{}])[0]
    w, h = st.get("width"), st.get("height")
    if not w or not h:
        return
    if planes:
        w, h = w - w % 2, h - h % 2
    p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-map", "0:v:0",
                          *(["-vf", f"scale={w}:{h}"] if planes else []),
                          "-f", "rawvideo", "-pix_fmt", "yuv420p" if planes else "bgr24", "-"],
                         stdout=subprocess.PIPE)
    shape = (h * 3 // 2, w) if planes else (h, w, 3)
    size = int(np.prod(shape))
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(shape)
    finally:
        p.stdout.close()
        p.wait()


def decode_signatures(path, version=ph.VERSION):
    """Perceptual signature of every decodable frame of a clip."""
    if version == ph.VERSION:
        return [ph.frame_signature(f) for f in decode_frames(path)]
    sigs = [ph.fine_signature(f) for f in decode_frames(path, planes=True)]
    return np.stack(sigs) if sigs else np.zeros((0, sum(g * g for g in ph.FINE_CELLS.values())), np.uint8)


def align_signatures(rec, obs, rule=None):
    """Monotonic alignment of recorded vs observed frames (banded dynamic
    programming). Matching costs the frames' largest cell difference after
    removing each frame's mean, in units of align_scale, capped at
    align_cap; skipping a frame on either side costs `gap` (2 * gap >
    align_cap, so frames are matched whenever the counts allow). Returns
    (pairs [(i, j)], deleted [i], inserted [j])."""
    rule = dict(CONTENT_RULE, **(rule or {}))
    n, m = len(rec), len(obs)
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    R = np.stack(rec).reshape(n, -1).astype(np.float32)
    O = np.stack(obs).reshape(m, -1).astype(np.float32)
    R -= R.mean(1, keepdims=True)
    O -= O.mean(1, keepdims=True)
    band = int(rule["band"]) + abs(n - m)
    gap, cap, scale = float(rule["gap"]), float(rule["align_cap"]), float(rule["align_scale"])
    inf = float("inf")
    S = np.full((n + 1, m + 1), inf)
    back = np.zeros((n + 1, m + 1), np.int8)      # 1 match, 2 deletion (skip i), 3 insertion (skip j)
    S[0, 0] = 0.0
    for j in range(1, min(m, band) + 1):
        S[0, j], back[0, j] = S[0, j - 1] + gap, 3
    for i in range(1, n + 1):
        lo, hi = max(1, i - band), min(m, i + band)
        cost = np.minimum(np.abs(R[i - 1][None, :] - O[lo - 1:hi]).max(1) / scale, cap) \
            if hi >= lo else np.zeros(0)
        if i <= band:
            S[i, 0], back[i, 0] = S[i - 1, 0] + gap, 2
        for jj, j in enumerate(range(lo, hi + 1)):
            best, b = S[i - 1, j - 1] + cost[jj], 1
            if S[i - 1, j] + gap < best:
                best, b = S[i - 1, j] + gap, 2
            if S[i, j - 1] + gap < best:
                best, b = S[i, j - 1] + gap, 3
            S[i, j], back[i, j] = best, b
    pairs, deleted, inserted = [], [], []
    i, j = n, m
    while i > 0 or j > 0:
        b = back[i, j]
        if b == 1:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif b == 2:
            deleted.append(i - 1)
            i -= 1
        else:
            inserted.append(j - 1)
            j -= 1
    return pairs[::-1], deleted[::-1], inserted[::-1]


def _ranges(idx):
    out = []
    for x in sorted(idx):
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return out


def content_report(rec, obs, rule=None):
    """Compare recorded signatures with a decoded copy's: alignment, then per
    matched frame the changed cells and the global gain / offset."""
    rule = dict(CONTENT_RULE, **(rule or {}))
    pairs, deleted, inserted = align_signatures(rec, obs, rule)
    altered, adjusted, worst = [], [], 0.0
    for i, j in pairs:
        res, gain, off = ph.compare(rec[i], obs[j])
        thr = rule["tau"] + (rule["k_grad"] * ph.cell_gradient(rec[i]) if rule["k_grad"] else 0.0)
        over = res > thr
        worst = max(worst, float(res.max()))
        if over.any():
            ys, xs = np.nonzero(over)
            altered.append({"k": i, "obs": j, "cells": int(over.sum()),
                            "max_residual": round(float(res.max()), 1),
                            "bbox_cells": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
        if abs(gain - 1) > rule["gain_tol"] or abs(off) > rule["offset_tol"]:
            adjusted.append({"k": i, "obs": j, "gain": round(gain, 3), "offset": round(off, 1)})
    return {"recorded": len(rec), "observed": len(obs), "matched": len(pairs),
            "deleted": _ranges(deleted), "inserted": _ranges(inserted),
            "altered": altered, "globally_adjusted": adjusted,
            "max_residual": round(worst, 1),
            "intact": not (deleted or inserted or altered or adjusted)}


def fine_content_report(rec, obs, rule=None):
    """content_report for yuv-64-v2 signatures (perceptual_hash.fine_report):
    the frames are aligned on their 32 x 32 luma, then every matched frame is
    judged cell by cell against what honest copies do there."""
    rule = rule or ph.load_fine_rule()
    if len(obs):
        pairs, deleted, inserted = align_signatures(list(ph.coarse_luma(rec)), list(ph.coarse_luma(obs)),
                                                    rule.get("align"))
    else:
        pairs, deleted, inserted = [], list(range(len(rec))), []
    altered, adjusted, worst = ph.fine_report(rec, obs, pairs, rule)
    return {"recorded": len(rec), "observed": len(obs), "matched": len(pairs),
            "deleted": _ranges(deleted), "inserted": _ranges(inserted),
            "altered": altered, "globally_adjusted": adjusted, "max_over_limit": round(worst, 2),
            "intact": not (deleted or inserted or altered or adjusted)}


def verify_content(ev_dir, clip=None, overrides=None, rule=None, always_content=False):
    """Two-tier verification of an event archive.
      exact tier     every file against manifest.json (forensic_chain.verify_files);
                     `clip` = a presented copy checked in place of archive.mp4,
                     `overrides` = other files checked in place of listed ones
      content tier   the clip's frames against the authenticated per-frame
                     signatures in frames.jsonl[.gz] (only usable when that
                     file itself is authentic)
    The kind of signature (perceptual_hash) is the one event.json names;
    `rule` replaces its decision rule.
    Verdict: "exact" (bit-exact), "content_intact" (re-encoded / rescaled /
    globally adjusted within tolerance, nothing else changed), "tampered"
    (metadata changed, or frames altered, missing or added; localised), or
    "unverifiable" (no consistent manifest, or no signatures recorded)."""
    from forensic_chain import verify_files
    overrides = dict(overrides or {})
    if clip:
        overrides[CLIP] = clip
    frames = frames_file(ev_dir)
    ex = verify_files(ev_dir, overrides)
    rep = {"exact": ex}
    if ex["manifest"] != "consistent" or not ex["files"]:
        return dict(rep, verdict="unverifiable", reason="no consistent manifest")
    meta_bad = [f for f, s in ex["files"].items() if f != CLIP and s != "ok"]
    if not meta_bad and ex["files"].get(CLIP) == "ok" and not always_content:
        return dict(rep, verdict="exact")
    if ex["files"].get(frames) != "ok":
        return dict(rep, verdict="tampered", reason=f"{frames} not authentic: {meta_bad}")
    lines = read_frames(overrides.get(frames, os.path.join(ev_dir, frames)))
    if not lines or any("sig" not in l for l in lines):
        verdict = "tampered" if meta_bad else (
            "exact" if ex["files"].get(CLIP) == "ok" else "unverifiable")
        return dict(rep, verdict=verdict, reason="no perceptual signatures recorded")
    with open(os.path.join(ev_dir, EVENT)) as f:
        version = json.load(f).get("signature", ph.VERSION)
    rec = ph.recorded([l["sig"] for l in lines], version)
    obs = decode_signatures(overrides.get(CLIP, os.path.join(ev_dir, CLIP)), version)
    content = (content_report if version == ph.VERSION else fine_content_report)(rec, obs, rule)
    rep["content"] = content
    if meta_bad:
        return dict(rep, verdict="tampered", reason=f"metadata changed: {meta_bad}")
    if ex["files"].get(CLIP) == "ok":
        return dict(rep, verdict="exact")
    return dict(rep, verdict="content_intact" if content["intact"] else "tampered")
