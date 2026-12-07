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
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evaluation"))
import perceptual_hash as ph  # noqa: E402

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
                    fj.write(json.dumps({"k": k, "part": part, **meta,
                                         "sig": ph.encode(ph.frame_signature(frame))}) + "\n")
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
               "error": self.error, "signature": ph.VERSION, "files": [CLIP, FRAMES, EVENT]}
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


# ── content verification: the perceptual tier (task 4.7) ───────────────────
# Decision rule for a matched frame pair: a cell is changed when its residual
# (perceptual_hash.compare) exceeds tau + k_grad * the recorded cell's edge
# strength; a frame is globally adjusted when gain / offset leave the
# tolerances. Calibrated on DEV archives by evaluation/forensics_v2.py.
CONTENT_RULE = {"tau": 20.0, "k_grad": 0.0, "gain_tol": 0.2, "offset_tol": 25.0,
                "align_scale": 20.0, "align_cap": 4.0, "gap": 2.5, "band": 60}


def decode_frames(path):
    """BGR frames of a clip, decoded by the system ffmpeg (any codec it
    supports; OpenCV's bundled decoder returned no frames for AV1 here)."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height", "-of", "json", str(path)],
                           capture_output=True, text=True)
    st = (json.loads(probe.stdout or "{}").get("streams") or [{}])[0]
    w, h = st.get("width"), st.get("height")
    if not w or not h:
        return
    p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
                          "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         stdout=subprocess.PIPE)
    size = w * h * 3
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.wait()


def decode_signatures(path):
    """Perceptual signature of every decodable frame of a clip."""
    return [ph.frame_signature(f) for f in decode_frames(path)]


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


def verify_content(ev_dir, clip=None, overrides=None, rule=None, always_content=False):
    """Two-tier verification of an event archive.
      exact tier     every file against manifest.json (forensic_chain.verify_files);
                     `clip` = a presented copy checked in place of archive.mp4,
                     `overrides` = other files checked in place of listed ones
      content tier   the clip's frames against the authenticated per-frame
                     signatures in frames.jsonl (only usable when frames.jsonl
                     itself is authentic)
    Verdict: "exact" (bit-exact), "content_intact" (re-encoded / rescaled /
    globally adjusted within tolerance, nothing else changed), "tampered"
    (metadata changed, or frames altered, missing or added; localised), or
    "unverifiable" (no consistent manifest, or no signatures recorded)."""
    from forensic_chain import verify_files
    overrides = dict(overrides or {})
    if clip:
        overrides[CLIP] = clip
    ex = verify_files(ev_dir, overrides)
    rep = {"exact": ex}
    if ex["manifest"] != "consistent" or not ex["files"]:
        return dict(rep, verdict="unverifiable", reason="no consistent manifest")
    meta_bad = [f for f, s in ex["files"].items() if f != CLIP and s != "ok"]
    if not meta_bad and ex["files"].get(CLIP) == "ok" and not always_content:
        return dict(rep, verdict="exact")
    if ex["files"].get(FRAMES) != "ok":
        return dict(rep, verdict="tampered", reason=f"{FRAMES} not authentic: {meta_bad}")
    with open(overrides.get(FRAMES, os.path.join(ev_dir, FRAMES))) as f:
        lines = [json.loads(l) for l in f]
    if not lines or any("sig" not in l for l in lines):
        verdict = "tampered" if meta_bad else (
            "exact" if ex["files"].get(CLIP) == "ok" else "unverifiable")
        return dict(rep, verdict=verdict, reason="no perceptual signatures recorded")
    rec = [ph.decode(l["sig"]) for l in lines]
    obs = decode_signatures(overrides.get(CLIP, os.path.join(ev_dir, CLIP)))
    content = content_report(rec, obs, rule)
    rep["content"] = content
    if meta_bad:
        return dict(rep, verdict="tampered", reason=f"metadata changed: {meta_bad}")
    if ex["files"].get(CLIP) == "ok":
        return dict(rep, verdict="exact")
    return dict(rep, verdict="content_intact" if content["intact"] else "tampered")
