#!/usr/bin/env python3
"""
W3 task 2.14: multi-hour real-camera storage measurement on MEVA
(CC-BY-4.0, Kitware/IARPA; public bucket s3://mevadata-public-01).

Per camera, every 5-minute clip of one day is streamed (prefetch 1),
processed, and deleted, so disk use stays at ~2 clips. For each clip:

 1. Live-node replay at the edge node's default loop rate (15 fps): the
    same per-frame logic as w3_event_recall.Runner (CLAHE + conf 0.20 in
    low light, YOLOv8n every 3rd loop frame, ROI TTL, motion fallback,
    risk_score with the clip's REAL hour of day, RiskStateMachine; or a
    calibrated risk model with --risk-model, edge-node/risk_model.py).
    The runner carries over between back-to-back clips (state machine
    continuity) and resets across recording gaps.
 2. Storage, measured by actually encoding the clip (x265 veryfast, CRF 28).
    Input = the clip transcoded once at NATIVE resolution @ 15 fps (x264
    CRF 12, 1 s GOP; a 960 px trial changed the answer and was dropped):
      uniform      15 fps continuous, GOP 2 s, default scenecut, native res
      W3-design    temporal_policy per state run (stride, GOP seconds,
                   NORMAL scenecut off, native ROI with mild offsets in
                   NORMAL/ALERT, BG offset in NORMAL) + per-state resolution
                   (NORMAL 640 px wide, ALERT 854 px wide, CRITICAL native)
      W3-tuned     W3-design with NORMAL 1 fps, NORMAL GOP 30 s, CRITICAL
                   GOP 2 s, and a 5 s storage-state hold (debounce)
    Analysis runs on every clip (measured state occupancy); full storage
    encodes run on every --storage-every-th clip (CPU budget).
    Each state run is a separate encoder session, as in the live node
    (one restart per state change), so restart/I-frame overhead is real.
 3. Result row appended to <out>/<camera>/clips.jsonl (resume-safe).

Usage:
  python3 evaluation/w3_meva_longrun.py --camera G423 --date 2018-03-07 \
      --out experiments/phase2_meva_longrun_20261117
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ROOT / "edge-node"))

from temporal_policy import (STATE_NORMAL, STATE_ALERT, STATE_CRITICAL,  # noqa: E402
                             STATE_GOP_SECONDS, STATE_FPS)
import w3_event_recall as rec  # noqa: E402
from risk_model import load_settings  # noqa: E402
from native_roi_encoder import merge_boxes  # noqa: E402

BUCKET = "https://mevadata-public-01.s3.amazonaws.com"
LOOP_FPS = 15.0
# Each clip is transcoded once to LOOP_FPS at NATIVE resolution (x264 CRF 12,
# 1 s GOP for cheap seeking). A 960 px trial changed the answer (per-state
# widths matter relative to the camera), so resolution is not reduced.
CRF = 28
PRESET = "veryfast"
MILD = dict(q_high=-0.10, q_med=-0.05, q_bg=0.10)
WIDTHS = {STATE_NORMAL: 640, STATE_ALERT: 854, STATE_CRITICAL: None}
ARMS = {
    "W3-design": dict(res=True, fps={STATE_NORMAL: 2.0, STATE_ALERT: 10.0},
                      gop=dict(STATE_GOP_SECONDS), hold_s=0.0),
    "W3-tuned": dict(res=True, fps={STATE_NORMAL: 1.0, STATE_ALERT: 10.0},
                     gop={STATE_NORMAL: 30.0, STATE_ALERT: 2.0, STATE_CRITICAL: 2.0},
                     hold_s=5.0),
}
_RANK = {STATE_NORMAL: 0, STATE_ALERT: 1, STATE_CRITICAL: 2}


def storage_states(recs, hold_s):
    """Storage-state debounce: upgrades apply immediately; a higher state is
    held for hold_s after it was last seen (fewer encoder restarts).
    Affects only the stored stream, never analysis/recall."""
    st = [r["state"] for r in recs]
    if hold_s <= 0:
        return st
    hold = int(round(hold_s * LOOP_FPS))
    out, last = [], {STATE_ALERT: -10 ** 9, STATE_CRITICAL: -10 ** 9}
    for i, s in enumerate(st):
        if s != STATE_NORMAL:
            last[s] = i
        if i - last[STATE_CRITICAL] <= hold:
            out.append(STATE_CRITICAL)
        elif i - last[STATE_ALERT] <= hold:
            out.append(STATE_ALERT)
        else:
            out.append(s)
    return out
COLOR = ["-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-color_range", "tv"]


# ── bucket listing ──────────────────────────────────────────────────────
def list_clips(camera, date):
    keys, tok = [], None
    base = f"{BUCKET}/?list-type=2&prefix=drops-123-r13/{date}/"
    while True:
        u = base + (f"&continuation-token={urllib.parse.quote(tok)}" if tok else "")
        x = urllib.request.urlopen(u, timeout=60).read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", x)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            break
        tok = m.group(1)
    out = []
    for k, sz in keys:
        m = re.search(rf"/{date}\.(\d\d)-(\d\d)-(\d\d)\.(\d\d)-(\d\d)-(\d\d)"
                      rf"\.\w+\.{camera}\.r13\.avi$", k)
        if m:
            g = [int(x) for x in m.groups()]
            start = g[0] * 3600 + g[1] * 60 + g[2]
            end = g[3] * 3600 + g[4] * 60 + g[5]
            out.append({"key": k, "size": int(sz), "start_s": start, "end_s": end,
                        "hour": g[0], "nominal_s": end - start})
    return sorted(out, key=lambda c: c["start_s"])


def download(clip, dst):
    """Fetch the AVI, verify its size, remux to MKV (stream copy; MEVA AVIs
    do not seek reliably), delete the AVI. Returns the MKV path or None."""
    tmp = str(dst) + ".part"
    for attempt in range(4):
        # Slow links (~50 KB/s shared, 2026-12-06): a 160 MB clip needs > 30
        # min, and each retry used to restart from zero. Retries now resume
        # the partial file (-C -), an attempt may take 3 h, and a stalled
        # transfer (< 1 KB/s for 2 min) aborts so the loop retries. The size
        # check below still gates every file.
        r = subprocess.run(["curl", "-sS", "-f", "--retry", "3", "-C", "-",
                            "--max-time", "10800", "--speed-limit", "1024", "--speed-time", "120",
                            "-o", tmp, f"{BUCKET}/{clip['key']}"])
        if r.returncode == 0 and os.path.getsize(tmp) == clip["size"]:
            mkv = Path(str(dst)).with_suffix(".mkv")
            # one transcode: native resolution, LOOP_FPS, near-lossless x264 (CRF 12),
            # 1 s GOP for cheap seeking. This is the "camera input" for every
            # arm, so uniform and adaptive see identical frames.
            rr = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                                 "-fflags", "+genpts", "-f", "avi", "-i", tmp,
                                 "-vf", f"fps={LOOP_FPS}",
                                 "-an", "-c:v", "libx264", "-crf", "12", "-preset", "veryfast",
                                 "-g", str(int(LOOP_FPS)), "-pix_fmt", "yuv420p", str(mkv)])
            os.remove(tmp)
            return mkv if rr.returncode == 0 else None
        time.sleep(10 * (attempt + 1))
    return None


# ── live replay on one clip ─────────────────────────────────────────────
def analyse(path, runner, det, merge_rois, t_offset):
    """Feed the clip to `runner` at LOOP_FPS. Returns per-loop-frame records
    (t, state, roi boxes) with t relative to clip start."""
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / LOOP_FPS)))
    recs, i, n_det = [], 0, [0]
    runner.fps = LOOP_FPS
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            j = i // step
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            def get_det(_idx, frame=frame, gray=gray):
                mean = float(cv2.mean(gray)[0])
                df = frame
                if mean < 80:
                    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                    l, a, b = cv2.split(lab)
                    l = cv2.createCLAHE(clipLimit=4.0 if mean < 40 else 3.0,
                                        tileGridSize=(8, 8)).apply(l)
                    df = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
                n_det[0] += 1
                return det.detect(df, conf=0.20 if mean < 80 else 0.30)
            # Runner timestamps = global loop index / LOOP_FPS
            runner.step(t_offset + j, frame, gray, get_det, merge_rois)
            recs.append({"t": j / LOOP_FPS, "state": runner.state,
                         "boxes": [{"bbox": r["bbox"], "priority": r.get("priority", "low")}
                                   for r in runner.rois]})
        i += 1
    cap.release()
    return recs, src_fps, n_det[0]


def state_runs(recs, states=None):
    runs, cur = [], None
    states = states or [r["state"] for r in recs]
    for k, s in enumerate(states):
        if cur is None or s != cur["state"]:
            if cur:
                runs.append(cur)
            cur = {"state": s, "a": k, "b": k + 1}
        else:
            cur["b"] = k + 1
    if cur:
        runs.append(cur)
    return runs


# ── encoders ────────────────────────────────────────────────────────────
def enc_args(gop, scenecut, out):
    x265 = "log-level=error" + ("" if scenecut else ":scenecut=0:open-gop=0")
    return ["-an", "-c:v", "libx265", "-preset", PRESET, "-crf", str(CRF),
            "-g", str(gop), "-keyint_min", str(max(1, gop // 2)),
            "-pix_fmt", "yuv420p", "-x265-params", x265] + COLOR + [str(out)]


def encode_uniform(src, out):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
           "-vf", f"fps={LOOP_FPS}"] + enc_args(int(2 * LOOP_FPS), True, out)
    subprocess.run(cmd, check=True)
    return os.path.getsize(out)


def roi_chain(boxes, w, h, sx, sy, state):
    if state == STATE_CRITICAL:
        return None
    rects = merge_boxes([{"bbox": [int(b["bbox"][0] * sx), int(b["bbox"][1] * sy),
                                   int(b["bbox"][2] * sx), int(b["bbox"][3] * sy)],
                          "priority": b["priority"]} for b in boxes],
                        8, 8, w, h, 64) if boxes else []
    f = []
    for x1, y1, x2, y2, pr in rects:
        q = MILD["q_high"] if pr == "high" else MILD["q_med"]
        f.append(f"addroi=x={x1}:y={y1}:w={x2 - x1}:h={y2 - y1}:qoffset={q}")
    # background region: offset in NORMAL, neutral otherwise (neutral ROI
    # also avoids the libx265 mixed-side-data crash)
    qbg = MILD["q_bg"] if state == STATE_NORMAL else 0
    f.append(f"addroi=x=0:y=0:w=iw:h=ih:qoffset={qbg}")
    return ",".join(f)


def encode_segment(src, recs, run, arm, src_w, src_h, out, work):
    """One encoder session for one state run (live node: restart per state)."""
    st = run["state"]
    target = arm["fps"].get(st)
    k = 1 if not target or target >= LOOP_FPS else max(1, int(LOOP_FPS // target))
    ofps = LOOP_FPS / k
    gop = max(1, int(round(arm["gop"][st] * ofps)))
    if arm["res"] and WIDTHS[st]:
        w = WIDTHS[st]
        h = int(round(src_h * w / src_w / 2)) * 2
    else:
        w, h = src_w, src_h
    sx, sy = w / src_w, h / src_h
    idx = list(range(run["a"], run["b"], k))
    win = max(1, int(round(8 / k)))            # ~0.5 s ROI update windows
    parts = []
    # input-side seek to the run start (accurate seek), then count frames
    head = (f"[0:v]fps={LOOP_FPS},trim=end_frame={run['b'] - run['a']},"
            f"setpts=PTS-STARTPTS,select='not(mod(n\\,{k}))',setpts=N/({ofps}*TB)")
    if (w, h) != (src_w, src_h):
        head += f",scale={w}:{h}:flags=area"
    n = len(idx)
    n_win = (n + win - 1) // win
    if st == STATE_CRITICAL or n_win == 0:
        graph = head + "[out]"
    else:
        lines = [head + f",split={n_win}" + "".join(f"[s{i}]" for i in range(n_win))]
        for i in range(n_win):
            a, b = i * win, min((i + 1) * win, n)
            boxes = [bx for j in idx[a:b] for bx in recs[j]["boxes"]]
            ch = roi_chain(boxes, w, h, sx, sy, st)
            lines.append(f"[s{i}]trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS"
                         + (f",{ch}" if ch else "") + f"[w{i}]")
            parts.append(f"[w{i}]")
        lines.append("".join(parts) + f"concat=n={n_win}:v=1:a=0,setpts=N/({ofps}*TB)[out]")
        graph = ";\n".join(lines)
    gfile = Path(work) / "seg_graph.txt"
    gfile.write_text(graph)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-ss", f"{run['a'] / LOOP_FPS:.4f}", "-i", str(src),
           "-filter_complex_script", str(gfile), "-map", "[out]",
           "-r", f"{ofps:.6f}", "-frames:v", str(n)]
    cmd += enc_args(gop, scenecut=(st != STATE_NORMAL), out=out)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"segment encode rc={r.returncode}: {r.stderr[-600:]}")
    got = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams",
                              "v", "-show_entries", "stream=nb_read_packets", "-of",
                              "csv=p=0", str(out)], capture_output=True, text=True
                             ).stdout.strip() or 0)
    # input-side seek near the clip end can yield one frame fewer than the
    # analysed count (container timestamp rounding); anything more is an error
    if not (n - 1 <= got <= n):
        raise RuntimeError(f"segment {st} {run}: {got} packets, expected {n}")
    return os.path.getsize(out), got


# ── main loop ───────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", required=True)
    p.add_argument("--date", default="2018-03-07")
    p.add_argument("--out", required=True)
    p.add_argument("--max-clips", type=int, default=0)
    p.add_argument("--storage-every", type=int, default=3,
                   help="full storage encodes on every k-th clip; analysis on all")
    p.add_argument("--features", default="",
                   help="also cache per-frame risk features here (risk_features.py)")
    p.add_argument("--risk-model", default="",
                   help="calibrated risk-model settings (risk_model_<name>.json); "
                        "default: the original model")
    a = p.parse_args()
    model = load_settings(a.risk_model)
    model_name = model["model"] if model else "original"
    out = Path(a.out) / a.camera
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    res_path = out / "clips.jsonl"
    rows = [json.loads(l) for l in res_path.read_text().splitlines()] if res_path.exists() else []
    other = sorted({r.get("risk_model", "original") for r in rows} - {model_name})
    if other:
        sys.exit(f"[meva] {res_path} holds clips of risk model {other}, this run uses "
                 f"{model_name!r}: use another --out")
    done = {r["key"] for r in rows}
    all_clips = list_clips(a.camera, a.date)
    # 2-30 s stub files exist at recording starts; only full clips count
    clips = [c for c in all_clips if c["nominal_s"] >= 60]
    if a.max_clips:
        clips = clips[:a.max_clips]
    (out / "clip_list.json").write_text(json.dumps(clips, indent=1))
    print(f"[meva] {a.camera} {a.date}: {len(clips)} clips, "
          f"{sum(c['size'] for c in clips) / 1e9:.2f} GB, {len(done)} already done", flush=True)

    from detector import create_detector
    det = create_detector("yolo", str(ROOT / "models" / "yolov8n.pt"))
    merge_rois, _ = rec._live_fns()
    print(f"[meva] risk model: {model_name}" + (f" ({a.risk_model})" if model else ""), flush=True)

    todo = [c for c in clips if c["key"] not in done]
    # the storage sample follows the clip list, not the to-do list, so a
    # resumed run measures the same clips as an uninterrupted one
    list_pos = {c["key"]: k for k, c in enumerate(clips)}
    fetched = {}

    def fetch(c):
        dst = work / Path(c["key"]).name
        fetched[c["key"]] = download(c, dst)

    th = None
    if todo:
        th = threading.Thread(target=fetch, args=(todo[0],))
        th.start()
    runner, prev_end, t_loop = None, None, 0
    for i, c in enumerate(todo):
        th.join()
        src = fetched.pop(c["key"])
        if i + 1 < len(todo):
            th = threading.Thread(target=fetch, args=(todo[i + 1],))
            th.start()
        if src is None:
            print(f"[meva] DOWNLOAD FAILED {c['key']}", flush=True)
            continue
        t0 = time.perf_counter()
        contiguous = prev_end is not None and abs(c["start_s"] - prev_end) <= 3
        if runner is None or not contiguous:
            runner = rec.Runner("REF", c["hour"], LOOP_FPS, model=model)
            t_loop = 0
        runner.hour = c["hour"]
        recs, src_fps, n_det = analyse(src, runner, det, merge_rois, t_loop)
        t_loop += len(recs)
        cap = cv2.VideoCapture(str(src))
        src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        dur = len(recs) / LOOP_FPS
        prev_end = c["end_s"]
        runs = state_runs(recs)
        row = {"key": c["key"], "camera": a.camera, "start_s": c["start_s"],
               "hour": c["hour"], "contiguous_with_prev": contiguous,
               "duration_s": round(dur, 2), "loop_frames": len(recs),
               "src_fps": src_fps, "res": [src_w, src_h], "yolo_calls": n_det,
               "state_seconds": {s: round(sum(r["b"] - r["a"] for r in runs
                                              if r["state"] == s) / LOOP_FPS, 2)
                                 for s in (STATE_NORMAL, STATE_ALERT, STATE_CRITICAL)},
               "state_runs": len(runs),
               "critical_onsets": sum(1 for x, y in zip(runs, runs[1:])
                                      if y["state"] == STATE_CRITICAL),
               "bytes": {}, "bytes_by_state": {}, "storage_runs": {},
               "storage_measured": (list_pos[c["key"]] % a.storage_every == 0), "risk_model": model_name}
        if runs and runs[0]["state"] == STATE_CRITICAL and not contiguous:
            row["critical_onsets"] += 1
        # onset times (s from the clip start), for the coalesced archive cost
        # (event_archive.EvidenceRecorder; archive_cost.py), 2026-12-07
        row["critical_onset_s"] = [round(r["a"] / LOOP_FPS, 3) for x, r in zip(runs, runs[1:])
                                   if r["state"] == STATE_CRITICAL]
        if runs and runs[0]["state"] == STATE_CRITICAL and not contiguous:
            row["critical_onset_s"].insert(0, round(runs[0]["a"] / LOOP_FPS, 3))
        seg_cache = {}   # identical (state, fps, gop, res) segments encoded once
        for name, arm in (ARMS.items() if row["storage_measured"] else []):
            if "uniform" not in row["bytes"]:
                uni = work / "uniform.mp4"
                row["bytes"]["uniform"] = encode_uniform(src, uni)
                uni.unlink()
            tot, by = 0, {}
            sruns = state_runs(recs, storage_states(recs, arm["hold_s"]))
            row["storage_runs"][name] = len(sruns)
            row["bytes_seconds_by_state"] = row.get("bytes_seconds_by_state", {})
            row["bytes_seconds_by_state"][name] = {
                s: round(sum(r["b"] - r["a"] for r in sruns if r["state"] == s) / LOOP_FPS, 2)
                for s in (STATE_NORMAL, STATE_ALERT, STATE_CRITICAL)}
            for r in sruns:
                st = r["state"]
                key = (st, r["a"], r["b"], arm["fps"].get(st), arm["gop"][st],
                       arm["res"] and bool(WIDTHS[st]))
                if key not in seg_cache:
                    seg = work / "seg.mp4"
                    seg_cache[key], _ = encode_segment(src, recs, r, arm, src_w, src_h,
                                                       seg, work)
                    seg.unlink()
                b = seg_cache[key]
                tot += b
                by[r["state"]] = by.get(r["state"], 0) + b
            row["bytes"][name] = tot
            row["bytes_by_state"][name] = by
        row["wall_s"] = round(time.perf_counter() - t0, 1)
        with open(res_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        if a.features:
            # Risk-calibration feature cache from the same download (task 3.5).
            # Additive and best-effort: it re-runs the live analysis with a
            # fresh Runner and never changes anything measured above.
            try:
                import risk_features as rf
                ft = rf.extract(src, det, merge_rois, hour=c["hour"])
                ft["meta"].update({"source": "meva", "camera": a.camera, "key": c["key"],
                                   "start_s": c["start_s"], "hour": c["hour"],
                                   "contiguous_with_prev": contiguous})
                Path(a.features).mkdir(parents=True, exist_ok=True)
                rf.save(ft, Path(a.features) / (Path(c["key"]).stem + ".json.gz"))
            except Exception as e:
                print(f"[meva] FEATURES FAILED {c['key']}: {e}", flush=True)
        os.remove(src)
        red = {k: round(100 * (1 - v / row["bytes"]["uniform"]), 1)
               for k, v in row["bytes"].items() if k != "uniform"} \
            if row["storage_measured"] else "analysis-only"
        print(f"[meva] {a.camera} {i + 1}/{len(todo)} {Path(c['key']).name[:30]} "
              f"N/A/C={row['state_seconds']} onsets={row['critical_onsets']} "
              f"cut={red} wall={row['wall_s']}s", flush=True)
    if th:
        th.join()
    print("[meva] DONE", a.camera, flush=True)


if __name__ == "__main__":
    main()
