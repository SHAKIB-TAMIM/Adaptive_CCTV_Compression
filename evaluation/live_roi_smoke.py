#!/usr/bin/env python3
"""
End-to-end check of the REAL live edge node (edge-node/capture_stream.py main
loop: YOLOv8n detector, risk state machine, recording policy, UDP stream,
--record-dir) on a video file: it verifies what the node wrote and sent.

--policy v2 (default, the node's own): still areas held, events stored once;
--policy v1: the check of task 2.6 (region offsets, results before 2026-12-17).

Isolation (nothing outside --out is written):
  * a local python-socketio stub server stands in for server/server.js
    (HTTP posts from the node get 404s, which the node ignores);
  * EVENT_DIR (normally server/events) -> <out>/events;
  * cwd -> <out>; detector weights by absolute path; UDP stream to a local
    port (v2: received and kept, one file per encoder; v1: nobody listens);
  * the node's clock is pinned to 14:00 so the after-hours risk bonus
    (22:00-06:00) cannot depend on when the check is run;
  * the camera is a file reader that, at end of file, ends the node's loop
    through the node's own shutdown path (KeyboardInterrupt -> finally:
    recorder.close()).

A tee sees every set_state/push the node makes and mirrors them into a
second recorder with NEUTRAL offsets (same frames, states and GOPs), so the
ROI effect is measured on identical input. Since 2026-12-16 the node records
the original pixels (C40 / C41 were measured on its composed frames).

Checks of policy v2:
  1. every analysed frame is in the stream (at the state's rate) or in the
     event clip the stream refers to; no moment is stored by both;
  2. every stream file decodes to its recorded frame count, its SHA-256
     matches segments.jsonl, size and fps follow the policy's table;
  3. PSNR of every 3rd stored frame against the camera's picture at the same
     size, in the detected boxes, outside them and where the recorder held
     the block; held blocks are off in brightness by no more than the visible
     step that the holding rule allows (99 % of them, coding loss included);
  4. event clips and risk model: 5. and 6. below, with the policy's own rule;
  5. what was sent is what was stored: every stream file and every clip
     arrived whole, picture for picture, and no other encoder ran.

Checks of policy v1:
  1. every pushed frame is in a segment, in push order;
  2. every segment decodes to its recorded frame count, its SHA-256 matches
     segments.jsonl, and its size/fps match the state policy;
  3. CRITICAL segments carry no ROI regions; NORMAL/ALERT segments carry
     regions exactly when boxes were pushed during them;
  4. ROI-PSNR / background-PSNR / bytes, ROI offsets vs neutral, on every
     3rd pushed frame (ROI = union of the boxes pushed with that frame).
  5. event archives (task 2.17, video format): each verifies (hash chain +
     clip decodes to the frames listed), holds every analysed frame from
     the pre-buffer through the post window without frame_id gaps, the pre
     part spans min(15 s, time since the first frame) and the post part
     10 s (unless cut short at shutdown); bytes per event are reported.
  6. risk model (task 3.5): with --risk-model the node runs that calibrated
     model; every event records the model's name, and with a calibrated
     model every archived frame carries its CRITICAL score.

Usage:
  python3 evaluation/live_roi_smoke.py --out experiments/live_v2_20261217
  python3 evaluation/live_roi_smoke.py --policy v1 --out experiments/phase2_live_roi_20261127
  python3 evaluation/live_roi_smoke.py --policy v1 --out experiments/phase2_live_roi_20261127/pedestrians \
      --input experiments/phase2_w2w3_20261116/sources/cdnet_pedestrians.mp4
"""

import argparse
import datetime
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EDGE = ROOT / "edge-node"
CLIPS = ROOT / "data" / "thesis_clips"
SAMPLE_EVERY = 3
NEUTRAL = {"q_high": 0.0, "q_med": 0.0, "q_bg": 0.0}


def make_input(path, src=None):
    """Default: empty scene -> crowd -> empty scene, 1280x720 @ 15 fps.
    With src: that clip at its native size @ 15 fps. Near-lossless x264."""
    tmp = path.with_suffix(".part.mp4")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if src:
        cmd += ["-i", str(src), "-vf", "fps=15,setsar=1"]
    else:
        parts = [CLIPS / "day_empty.mp4", CLIPS / "crowd.mp4", CLIPS / "day_empty.mp4"]
        fc = "".join(f"[{i}:v]fps=15,scale=1280:720:flags=area,setsar=1[v{i}];"
                     for i in range(3)) + "[v0][v1][v2]concat=n=3:v=1:a=0[v]"
        for p in parts:
            cmd += ["-i", str(p)]
        cmd += ["-filter_complex", fc, "-map", "[v]"]
    cmd += ["-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-g", "15",
            "-pix_fmt", "yuv420p", str(tmp)]
    subprocess.run(cmd, check=True)
    tmp.rename(path)        # an interrupted build never leaves a partial input


def free_port(kind=socket.SOCK_STREAM):
    s = socket.socket(socket.AF_INET, kind)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start_stub_server(port):
    import socketio
    from socketserver import ThreadingMixIn
    from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

    srv = socketio.Server(async_mode="threading")
    stats = {"connects": 0, "events": 0}

    @srv.on("connect", namespace="/stream")
    def _c(sid, environ, auth=None):
        stats["connects"] += 1

    @srv.on("*", namespace="/stream")
    def _any(event, sid, *a):
        stats["events"] += 1

    class TServer(ThreadingMixIn, WSGIServer):
        daemon_threads = True

    class Quiet(WSGIRequestHandler):
        def log_message(self, *a):
            pass

    httpd = make_server("127.0.0.1", port, socketio.WSGIApp(srv),
                        server_class=TServer, handler_class=Quiet)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, stats


def psnr(a, b, mask):
    if not mask.any():
        return None
    e = ((a.astype(np.float64) - b.astype(np.float64)) ** 2)[mask].mean()
    return 99.0 if e == 0 else 10 * np.log10(255 ** 2 / e)


def decode_all(seg_dir, segs, want):
    """Decode every segment in order; keep only frames whose global index is
    in `want` (memory). Returns ({idx: frame}, total decoded)."""
    frames, i = {}, 0
    for s in segs:
        cap = cv2.VideoCapture(str(seg_dir / s["file"]))
        n = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i in want:
                frames[i] = f
            i += 1
            n += 1
        cap.release()
        s["_decoded"] = n
    return frames, i


RECEIVE = """
import signal, socket, sys
port, out = int(sys.argv[1]), sys.argv[2]
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
s.bind(("127.0.0.1", port))
s.settimeout(0.5)
on, files = [True], {}
signal.signal(signal.SIGTERM, lambda *_: on.clear())
while on:
    try:
        data, sender = s.recvfrom(65536)
    except socket.timeout:
        continue
    if sender not in files:                         # every encoder sends from a port of its own
        files[sender] = open(f"{out}/{len(files):03d}.ts", "wb")
    files[sender].write(data)
for f in files.values():
    f.close()
"""


def pictures(path):
    """MD5 of every decoded picture."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v", "-pix_fmt", "yuv420p", "-f",
                          "framemd5", "-"], capture_output=True, text=True).stdout
    return [x.split(",")[-1].strip() for x in out.splitlines() if x and x[0] != "#"]


def check_sent(sent_dir, rec_dir, ev_root):
    """Every stored file against what one encoder sent."""
    got = {p.name: pictures(p) for p in sorted(sent_dir.glob("*.ts"))}
    files = sorted(rec_dir.glob("seg_*.mp4")) + sorted(ev_root.glob("*/archive.mp4"))
    detail, left = [], dict(got)
    for f in files:
        want = pictures(f)
        ts = next((k for k, v in left.items() if v == want), None)
        detail.append({"file": f"{f.parent.name}/{f.name}", "pictures": len(want), "received_as": ts,
                       "bytes": f.stat().st_size, "sent_bytes": (sent_dir / ts).stat().st_size if ts else None})
        left.pop(ts, None)
    both = [d for d in detail if d["received_as"]]
    return {"encoders": len(got), "files": len(files), "files_received_whole": len(both), "unmatched": sorted(left),
            "overhead_pct": round(100 * (sum(d["sent_bytes"] for d in both) / max(1, sum(d["bytes"] for d in both)) - 1), 2),
            "detail": detail}


def check_archives(ev_root, pre_s, post_s):
    """Check 5: the node's event evidence (video archives, 2.17; coalesced,
    format video-v2, 2026-12-07). Per archive: hash chain and content
    (verify_archive), no frame-id gaps, recording starts at its first onset
    (or right after the archive it continues). Per CRITICAL onset listed in
    it: the onset's [t - pre_s, t + post_s] window is covered without gaps by
    verified archives of its camera (event_archive.verify_onset: full pre_s
    less 2 nominal periods + 0.5 s, or back to the node's first analysed
    frame; full post_s unless cut short at shutdown)."""
    from event_archive import read_frames, verify_archive, verify_onset
    out = []
    if not ev_root.exists():
        return out
    for d in sorted(p for p in ev_root.iterdir() if p.is_dir()):
        ok, rep = verify_archive(str(d))
        ev = json.loads((d / "event.json").read_text()) if (d / "event.json").exists() else {}
        lines = read_frames(d) if list(d.glob("frames.jsonl*")) else []
        post = [l for l in lines if l["part"] == "post"]
        ids = [l["frame_id"] for l in lines]
        if ev.get("continues"):
            prev = ev_root / ev["continues"]
            prev_ids = [x["frame_id"] for x in read_frames(prev)] if list(prev.glob("frames.jsonl*")) else []
            starts_ok = bool(ids) and bool(prev_ids) and ids[0] == prev_ids[-1] + 1
        else:
            starts_ok = bool(post) and post[0]["frame_id"] == ev.get("onset_frame_id")
        onsets = ev.get("onsets") or ([ev] if ev.get("event_id") else [])
        onset_checks = []
        for o in onsets:
            o_ok, o_rep = verify_onset(str(ev_root), o["event_id"])
            onset_checks.append({"event_id": o["event_id"], "ok": o_ok,
                                 **{k: o_rep.get(k) for k in ("archives", "frames", "pre_span_s",
                                                               "post_span_s", "no_frame_id_gaps",
                                                               "pre_ok", "post_ok", "error")}})
        c = {"event": d.name, "format": ev.get("format"), "chain_and_content_ok": ok,
             "status": ev.get("status"), "frames": ev.get("frames"), "decoded": rep.get("decoded"),
             "risk_model": ev.get("risk_model"), "lines": len(lines),
             "lines_with_score": sum(1 for l in lines if "score" in l),
             "no_frame_id_gaps": ids == list(range(ids[0], ids[0] + len(ids))) if ids else False,
             "starts_ok": starts_ok, "continues": ev.get("continues"),
             "pre_ref": ev.get("pre_ref") or [],
             "onsets": [o["event_id"] for o in onsets], "onset_checks": onset_checks,
             "post_truncated": ev.get("post_truncated"),
             "bytes": {f.name: f.stat().st_size for f in d.iterdir()},
             "encode_s": ev.get("encode_s")}
        c["ok"] = (all(c[k] for k in ("chain_and_content_ok", "no_frame_id_gaps", "starts_ok"))
                   and all(o["ok"] for o in onset_checks))
        out.append(c)
    return out


def hold_tee(ref):
    """The v2 recorder, noting each analysed frame, what was handed to the
    encoder and, of every SAMPLE_EVERY-th stored frame, the picture itself."""
    import hold_recorder
    from i420 import shrink
    from temporal_policy import state_size

    class Tee(hold_recorder.HoldRecorder):
        def __init__(self, *a, **k):
            self.calls, self.kept, self.samples, self.held = [], [], {}, {}
            super().__init__(*a, **k)
            ref["tee"] = self

        def frame(self, state, frame, rois=(), t=None, frame_id=None, new=None, whole=False, clip=None):
            self.calls.append((frame_id, state, clip))
            super().frame(state, frame, rois, t, frame_id, new, whole, clip)

        def _put(self, item):
            if item[0] == "frame":
                _, state, frame, boxes, _, frame_id, *_ = item
                if len(self.kept) % SAMPLE_EVERY == 0:
                    w, h = state_size(state, *self.src, self.p["width"])
                    self.samples[len(self.kept)] = (shrink(frame, w - w % 2, h - h % 2), boxes, state)
                self.kept.append((frame_id, state))
            super()._put(item)

        def _write(self, *a):
            super()._write(*a)
            hold, n = self._seg["hold"], len(self.held)
            # which blocks of this stored frame were repeated, not sent
            self.held[n] = None if n % SAMPLE_EVERY else \
                np.kron((hold._left == 0) & (hold.live < 1), np.ones((hold.block, hold.block), bool))

    return Tee


def check_hold(rec_dir, tee, policy, fps, ev_root):
    """What the v2 recorder wrote against what the node gave it."""
    from event_archive import read_frames
    from still_hold import STEP, STEP_MAX, STEP_MIN
    from temporal_policy import POLICIES, state_output_fps, state_size
    P = POLICIES[policy]
    lines = [json.loads(x) for x in (rec_dir / "segments.jsonl").read_text().splitlines()]
    segs, clips = [x for x in lines if x["file"]], [x for x in lines if not x["file"]]
    frames, n_decoded = decode_all(rec_dir, segs, set(tee.samples))
    detail = []
    for s in segs:
        w, h = state_size(s["state"], *tee.src, P["width"])
        detail.append({**{k: s[k] for k in ("seq", "state", "frames", "size", "bytes", "live",
                                            "first_frame_id", "last_frame_id")},
                       "decoded_ok": s["_decoded"] == s["frames"],
                       "sha_ok": hashlib.sha256((rec_dir / s["file"]).read_bytes()).hexdigest() == s["sha256"],
                       "size_ok": s["size"] == [w - w % 2, h - h % 2],
                       "fps_ok": abs(s["fps"] - state_output_fps(fps, s["state"], P["state_fps"])) < 1e-3})
    in_stream, start = [], 0
    for s in segs:
        ids = [i for i, _ in tee.kept[start:start + s["frames"]]]
        start += s["frames"]
        in_stream += ids
        if not ids or [ids[0], ids[-1]] != [s["first_frame_id"], s["last_frame_id"]]:
            in_stream.append(None)
    in_clip, clips_hold_them = [], True
    for c in clips:
        ids = list(range(c["first_frame_id"], c["last_frame_id"] + 1))
        d = ev_root / c["archive"]
        have = {x["frame_id"] for x in read_frames(d)} if list(d.glob("frames.jsonl*")) else set()
        clips_hold_them &= len(ids) == c["frames"] and set(ids) <= have
        in_clip += ids
    stored = sorted(x for x in in_stream + in_clip if x is not None)
    gaps = [b - a for a, b in zip(stored, stored[1:])]
    q, off = {}, []
    for k, (orig, boxes, state) in tee.samples.items():
        dec = frames.get(k)
        st = q.setdefault(state, {"boxes": [], "outside": [], "held": [], "all": [], "missing": 0})
        if dec is None or dec.shape != orig.shape:
            st["missing"] += 1
            continue
        h, w = orig.shape[:2]
        fx, fy = w / tee.src[0], h / tee.src[1]
        m = np.zeros((h, w), bool)
        for x1, y1, x2, y2 in boxes:
            m[max(0, int(y1 * fy)):max(0, int(y2 * fy)), max(0, int(x1 * fx)):max(0, int(x2 * fx))] = True
        held = tee.held[k][:h, :w]
        for name, where in (("boxes", m), ("outside", ~m), ("held", held), ("all", np.ones_like(m))):
            v = psnr(orig, dec, where)
            if v is not None:
                st[name].append(v)
        # a held block may be off by a visible step of its brightness (still_hold), not more
        g, b = (cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)[:h // 8 * 8, :w // 8 * 8], (w // 8, h // 8),
                           interpolation=cv2.INTER_AREA).astype(float) for x in (orig, dec))
        own = held[:h // 8 * 8:8, :w // 8 * 8:8]
        off.append((np.abs(g - b) > np.clip(STEP * b + 1, STEP_MIN, STEP_MAX) * 255 / 219 + 2)[own])
    off = np.concatenate(off) if off else np.zeros(1)
    return {"segments": len(segs), "clips": len(clips), "held_blocks_off_pct": round(100 * float(off.mean()), 3), "bytes": sum(s["bytes"] for s in segs),
            "frames_analysed": len(tee.calls), "frames_stored_in_stream": len(tee.kept),
            "frames_left_to_clips": len(in_clip),
            "by_state": {s: {"segments": sum(x["state"] == s for x in segs),
                             "frames": sum(x["frames"] for x in segs if x["state"] == s),
                             "bytes": sum(x["bytes"] for x in segs if x["state"] == s),
                             **{f"psnr_{k}": round(float(np.mean(v)), 2) for k, v in q.get(s, {}).items()
                                if k != "missing" and v}}
                         for s in ("normal", "alert", "critical")},
            "segments_detail": detail, "clip_lines": clips,
            "checks": {
                "every_stored_frame_is_in_its_file": n_decoded == len(tee.kept) == sum(s["frames"] for s in segs)
                and None not in in_stream,
                "no_moment_twice": len(stored) == len(set(stored)),
                # NORMAL keeps every 7th or 8th frame at 15 fps
                "no_moment_missing": stored[0] == tee.calls[0][0] and max(gaps, default=0) <= np.ceil(fps / 2.0)
                and tee.calls[-1][0] - stored[-1] < np.ceil(fps / 2.0),
                "clips_hold_the_frames_left_to_them": clips_hold_them,
                "integrity": all(x[k] for x in detail for k in ("decoded_ok", "sha_ok", "size_ok", "fps_ok")),
                "sampled_frames_found": not any(v["missing"] for v in q.values()),
                "held_blocks_show_the_scene": off.mean() < 0.01,
                "no_recorder_errors": not tee.errors}}


def plain(x):
    """json: numpy values as Python ones."""
    return x.item() if isinstance(x, np.generic) else list(x)


def report_v2(out, inp, tee, n_read, wall, stub, model_name, risk_settings, cs, preview_starts):
    res = {"policy": "v2", "input": str(inp.relative_to(ROOT)) if inp.is_relative_to(ROOT) else str(inp),
           "risk_model": model_name, "risk_model_settings": risk_settings, "frames_read": n_read,
           "wall_s": round(wall, 1), "stub_server": stub, "recorder_waited_s": round(tee.held_s, 2)}
    res["stream"] = check_hold(out / "rec_hold" / "smoke", tee, "v2", 15.0, out / "events")
    res["sent"] = check_sent(out / "sent", out / "rec_hold" / "smoke", out / "events")
    res["archive_checks"] = check_archives(out / "events", cs.PRE_EVENT_SECONDS, cs.POST_EVENT_SECONDS)
    states = [s for _, s, _ in tee.calls]
    onsets = sum(b == "critical" != c for c, b in zip(["normal"] + states, states))
    res["checks"] = {**res["stream"]["checks"],
                     "sent_is_stored": res["sent"]["files_received_whole"] == res["sent"]["files"] == res["sent"]["encoders"],
                     "no_second_encoder": preview_starts == 0,
                     "states_visited": sorted(set(states)),
                     "event_archives_ok": all(e["ok"] for e in res["archive_checks"]),
                     "every_critical_onset_archived": sum(len(e["onsets"]) for e in res["archive_checks"]) == onsets,
                     "archives_record_risk_model": all(
                         e["risk_model"] == model_name and (model_name == "original" or e["lines_with_score"] == e["lines"])
                         for e in res["archive_checks"])}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=plain))
    show = {k: v for k, v in res["stream"].items() if k not in ("segments_detail", "checks")}
    print(json.dumps({**{k: res[k] for k in ("frames_read", "wall_s", "recorder_waited_s", "checks")}, "stream": show,
                      "sent": {k: v for k, v in res["sent"].items() if k != "detail"},
                      "archives": [{k: e[k] for k in ("event", "frames", "onsets", "bytes", "ok")}
                                   for e in res["archive_checks"]]}, indent=1, default=plain))
    ok = all(v for k, v in res["checks"].items() if k != "states_visited")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--policy", choices=("v1", "v2"), default="v2")
    p.add_argument("--input", default=None,
                   help="replay this clip (native size, 15 fps) instead of the default "
                        "empty -> crowd -> empty input")
    p.add_argument("--risk-model", default=None,
                   help="settings file for the node, or 'original' (default: the policy's rule)")
    a = p.parse_args()
    risk_settings = str(Path(a.risk_model).resolve()) if a.risk_model not in (None, "original") else a.risk_model
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    inp = out / "input.mp4"
    if not inp.exists():
        make_input(inp, a.input)

    # ---- import the live node exactly as it runs, then isolate it --------
    sys.path.insert(0, str(EDGE))
    sys.path.insert(0, str(ROOT / "evaluation"))
    import roi_recorder
    import capture_stream as cs
    from temporal_policy import state_output_fps, STATE_CRITICAL

    Orig = roi_recorder.RoiSegmentRecorder
    tee_ref = {}

    class Tee(Orig):
        def __init__(self, out_dir, **kw):
            super().__init__(out_dir, **kw)
            self.neutral = Orig(str(out / "rec_neutral" / Path(out_dir).name), offsets=NEUTRAL)
            self.states, self.n, self.samples, self.box_counts, self.size_errors = [], 0, {}, [], 0
            tee_ref["tee"] = self

        def set_state(self, state, w, h, fps, gop):
            self.states.append({"push_idx": self.n, "state": state, "w": w, "h": h,
                                "fps": round(fps, 4), "gop": gop})
            super().set_state(state, w, h, fps, gop)
            self.neutral.set_state(state, w, h, fps, gop)

        def push(self, frame, rois):
            if frame.shape[1] != self.w or frame.shape[0] != self.h:
                self.size_errors += 1
            if self.n % SAMPLE_EVERY == 0:
                self.samples[self.n] = (frame.copy(), [list(r["bbox"]) for r in rois], self.state)
            self.box_counts.append(len(rois))
            super().push(frame, rois)
            self.neutral.push(frame, rois)
            self.n += 1

        def close(self, timeout=900):
            super().close(timeout)
            self.neutral.close(timeout)

    if a.policy == "v1":
        roi_recorder.RoiSegmentRecorder = Tee
    else:
        cs.HoldRecorder = hold_tee(tee_ref)

    real_cv2 = cv2
    reads = {"n": 0}

    class FileCam:
        def __init__(self, src):
            self.cap = real_cv2.VideoCapture(str(src))

        def isOpened(self):
            return self.cap.isOpened()

        def read(self):
            ok, f = self.cap.read()
            if not ok:
                raise KeyboardInterrupt   # end of file -> node's own shutdown path
            reads["n"] += 1
            return ok, f

        def get(self, prop):
            return self.cap.get(prop)

        def set(self, *x):
            return self.cap.set(*x)

        def release(self):
            self.cap.release()

    class CV2Proxy:
        VideoCapture = FileCam

        def __getattr__(self, name):
            return getattr(real_cv2, name)

    class PinnedDT(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 11, 27, 14, 0, 0)

    cs.cv2 = CV2Proxy()
    cs.datetime = types.SimpleNamespace(datetime=PinnedDT, date=datetime.date,
                                        timedelta=datetime.timedelta)
    cs.EVENT_DIR = str(out / "events")
    cs.control["RECORD_DIR"] = str(out / ("rec_roi" if a.policy == "v1" else "rec_hold"))
    cs.control["POLICY"] = a.policy
    cs.control["model_path"] = str(ROOT / "models" / "yolov8n.pt")
    from risk_model import settings_for
    model_name = (settings_for(risk_settings, a.policy, 15) or {}).get("model", "original")
    if risk_settings:
        cs.control["RISK_MODEL"] = risk_settings
    for d in ("rec_roi", "rec_neutral", "rec_hold", "events", "sent"):
        if (out / d).exists():
            raise SystemExit(f"{out / d} exists: use a fresh --out")

    # count every live (UDP) encoder start: startup, state changes, bitrate retunes
    starts = []
    _orig_start = cs.codec_manager.start

    def counting_start(*args, **kw):
        _orig_start(*args, **kw)
        if cs.codec_manager.process is not None:        # switched off: it only keeps the sizes
            starts.append(round(time.time(), 3))

    cs.codec_manager.start = counting_start

    port, udp = free_port(), free_port(socket.SOCK_DGRAM)
    httpd, stub = start_stub_server(port)
    os.chdir(out)
    if a.policy == "v2":
        (out / "sent").mkdir()
        rx = subprocess.Popen([sys.executable, "-c", RECEIVE, str(udp), str(out / "sent")])
        time.sleep(1)
    t0 = time.time()
    cs.main(f"http://127.0.0.1:{port}", str(inp), 15, None, "smoke", udp, True)
    wall = time.time() - t0
    httpd.shutdown()
    if a.policy == "v2":
        time.sleep(1)
        rx.terminate()
        rx.wait()
    tee = tee_ref["tee"]

    # ---- verification ------------------------------------------------------
    if a.policy == "v2":
        return report_v2(out, inp, tee, reads["n"], wall, stub, model_name, risk_settings, cs, len(starts))
    res = {"input": str(inp.relative_to(ROOT)) if inp.is_relative_to(ROOT) else str(inp),
           "risk_model": model_name,
           "risk_model_settings": risk_settings,
           "frames_read": reads["n"], "wall_s": round(wall, 1),
           "stub_server": stub, "pushed": tee.n, "push_size_mismatches": tee.size_errors,
           "state_changes": tee.states, "recorder_errors": tee.errors + tee.neutral.errors,
           "encoder_starts": len(starts), "state_change_count": len(tee.states) - 1,
           "event_archives": sorted(os.listdir(out / "events")) if (out / "events").exists() else []}
    arms = {}
    for arm, d in (("roi", out / "rec_roi" / "smoke"), ("neutral", out / "rec_neutral" / "smoke")):
        segs = sorted((json.loads(l) for l in (d / "segments.jsonl").read_text().splitlines()),
                      key=lambda s: s["seq"])
        frames, n_decoded = decode_all(d, segs, set(tee.samples))
        expect_fps = {s: state_output_fps(15, s) for s in ("normal", "alert", "critical")}
        # which pushes fall in which segment (segments are consecutive)
        start, seg_checks = 0, []
        for s in segs:
            boxes = sum(tee.box_counts[start:start + s["frames"]])
            seg_checks.append({
                "seq": s["seq"], "state": s["state"], "frames": s["frames"],
                "decoded_ok": s["_decoded"] == s["frames"],
                "sha_ok": hashlib.sha256((d / s["file"]).read_bytes()).hexdigest() == s["sha256"],
                "fps_ok": abs(s["fps"] - expect_fps[s["state"]]) < 1e-3,
                "regions_ok": (not s["regions"]) if s["state"] == STATE_CRITICAL
                else bool(s["regions"]) == (boxes > 0),
                "size": s["size"], "bytes": s["bytes"]})
            start += s["frames"]
        # PSNR on sampled pushes
        q = {}
        for idx, (orig, boxes, state) in tee.samples.items():
            if idx not in frames:
                continue
            dec = frames[idx]
            if dec.shape != orig.shape:
                q.setdefault(state, {}).setdefault("shape_mismatch", 0)
                q[state]["shape_mismatch"] += 1
                continue
            m = np.zeros(orig.shape[:2], bool)
            for x1, y1, x2, y2 in boxes:
                m[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
            st = q.setdefault(state, {"roi": [], "bg": [], "all": []})
            r, b = psnr(orig, dec, m), psnr(orig, dec, ~m)
            if r is not None:
                st["roi"].append(r)
            if b is not None:
                st["bg"].append(b)
            st["all"].append(psnr(orig, dec, np.ones_like(m)))
        by_state = {}
        for s in ("normal", "alert", "critical"):
            ss = [c for c in seg_checks if c["state"] == s]
            v = q.get(s, {})
            by_state[s] = {"segments": len(ss), "frames": sum(c["frames"] for c in ss),
                           "bytes": sum(c["bytes"] for c in ss),
                           "sizes": sorted({tuple(c["size"]) for c in ss}),
                           "roi_psnr": round(float(np.mean(v["roi"])), 3) if v.get("roi") else None,
                           "bg_psnr": round(float(np.mean(v["bg"])), 3) if v.get("bg") else None,
                           "psnr": round(float(np.mean(v["all"])), 3) if v.get("all") else None,
                           "sampled_frames_with_roi": len(v.get("roi", []))}
        arms[arm] = {
            "segments": len(segs), "frames_in_segments": sum(s["frames"] for s in segs),
            "frames_decoded": n_decoded,
            "seq_contiguous": [s["seq"] for s in segs] == list(range(len(segs))),
            "all_decoded_ok": all(c["decoded_ok"] for c in seg_checks),
            "all_sha_ok": all(c["sha_ok"] for c in seg_checks),
            "all_fps_ok": all(c["fps_ok"] for c in seg_checks),
            "all_regions_ok": all(c["regions_ok"] for c in seg_checks),
            "bytes": sum(c["bytes"] for c in seg_checks), "by_state": by_state,
            "segments_detail": seg_checks}
    res["arms"] = arms
    res["archive_checks"] = check_archives(out / "events", cs.PRE_EVENT_SECONDS,
                                           cs.POST_EVENT_SECONDS)
    n_onsets = sum(1 for x, y in zip(tee.states, tee.states[1:])
                   if y["state"] == STATE_CRITICAL and x["state"] != STATE_CRITICAL) \
        + int(bool(tee.states) and tee.states[0]["state"] == STATE_CRITICAL)
    r, n = arms["roi"], arms["neutral"]
    res["checks"] = {
        "accounting_roi": r["frames_in_segments"] == tee.n == r["frames_decoded"],
        "accounting_neutral": n["frames_in_segments"] == tee.n == n["frames_decoded"],
        "integrity": all(x[k] for x in (r, n) for k in ("seq_contiguous", "all_decoded_ok",
                                                         "all_sha_ok", "all_fps_ok")),
        "regions_policy": r["all_regions_ok"] and n["all_regions_ok"],
        "no_recorder_errors": not res["recorder_errors"],
        "no_push_size_mismatch": tee.size_errors == 0,
        "states_visited": sorted({s["state"] for s in tee.states}),
        # startup + one per state change + rate-limited bitrate retunes
        "encoder_restarts_bounded": len(starts) <= 1 + (len(tee.states) - 1)
        + int(wall // getattr(cs, "BITRATE_RESTART_MIN_S", 2.0)) + 1,
        "event_archives_ok": all(e["ok"] for e in res["archive_checks"]),
        # coalesced archives (video-v2): every onset listed in exactly one
        # archive, at most one archive per onset
        "every_critical_onset_archived": sum(len(e["onsets"]) for e in res["archive_checks"])
        == n_onsets >= len(res["archive_checks"]),
        "archives_record_risk_model": all(
            e["risk_model"] == model_name
            and (model_name == "original" or e["lines_with_score"] == e["lines"])
            for e in res["archive_checks"]),
    }
    res["roi_vs_neutral"] = {
        s: {"roi_psnr_gain_db": None if r["by_state"][s]["roi_psnr"] is None else
            round(r["by_state"][s]["roi_psnr"] - n["by_state"][s]["roi_psnr"], 3),
            "bg_psnr_delta_db": None if r["by_state"][s]["bg_psnr"] is None else
            round(r["by_state"][s]["bg_psnr"] - n["by_state"][s]["bg_psnr"], 3),
            "bytes_change_pct": None if not n["by_state"][s]["bytes"] else
            round(100 * (r["by_state"][s]["bytes"] / n["by_state"][s]["bytes"] - 1), 2)}
        for s in ("normal", "alert", "critical")}
    res["roi_vs_neutral"]["total_bytes_change_pct"] = round(100 * (r["bytes"] / n["bytes"] - 1), 2)
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=list))
    print(json.dumps({k: res[k] for k in ("frames_read", "pushed", "wall_s", "encoder_starts",
                                          "state_change_count", "checks",
                                          "roi_vs_neutral", "recorder_errors",
                                          "archive_checks")}, indent=1))
    ok = all(v for k, v in res["checks"].items() if k != "states_visited")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
