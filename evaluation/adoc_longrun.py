#!/usr/bin/env python3
"""
G2 / task 2.14 over a full day: ADOC ("A Day on Campus", Mantini, Li & Shah,
ACCV 2020), 24 continuous hours from one campus camera, day and night,
2048x1536 at 3 fps (MPEG-4 Part 2, four 6 h AVIs), with third-party event
annotations (27 classes, MOT tracks). Licence: internal research use, no
redistribution; the data and every file derived from it stay under the
git-ignored experiments/ directory.

The measurement is w3_meva_longrun.py's (same per-frame node logic, risk
model, state machine, x265 veryfast CRF 28 storage encodes, W3 arms, one
encoder session per state run, storage-state hold), with the changes the
source forces:

 * Frame rate. The camera records 3 fps, while the node's loop and the risk
   model's time constants are set for 15 fps. Each camera frame is fed to
   the node 5 times (frame repetition, as a 15 fps restreamer would). YOLO
   runs on every 3rd loop frame as in the node; a repeated frame reuses its
   first result (identical input, deterministic detector), so every camera
   frame is detected exactly once. Stored streams never exceed the camera's
   3 fps: uniform is 3 fps continuous (GOP 2 s, default scenecut, native
   resolution); the W3 arms cap ALERT and CRITICAL at 3 fps and keep NORMAL
   at 2 fps (design; 2.14 fps on the 15 fps grid) or 1 fps (tuned).
   Segments are cut at camera-frame boundaries, so a stored frame is always
   an original camera frame.
 * Source. Each AVI is cut into 5-minute clips (900 camera frames; native
   resolution, x264 CRF 12 ultrafast, 5 s GOP), one at a time, deleted after
   use; this clip is the "camera input" of every arm. The four parts are one
   contiguous day, so the node state carries over between all clips.
 * Clock. The node uses the hour of day (after-hours bonus 22:00-06:00).
   The recording's start time is not published; --start-clock sets it
   (16:00 from the lighting: dusk 1.75 h and dawn 14.25 h into the day).
 * Two risk models in one pass: the calibrated model given by --risk-model
   (storage measured) and the original model (states only), sharing the
   detections.
 * YOLO on ONNX Runtime with one thread (detections identical to PyTorch
   in all 128 comparisons, C63), for speed; the learned model's 320 px
   downscale is computed once per camera frame (_ResizeOnce, exact).

Rows: <out>/clips.jsonl (resume-safe), with each model's state runs (in
15 fps loop frames from the clip start) for the read against ADOC's own
event annotations (adoc_read.py).

Usage:
  python3 evaluation/adoc_longrun.py --data experiments/adoc_24h_20261211/data \\
      --out experiments/adoc_24h_20261211/run \\
      --risk-model experiments/risk_calibration_20261206/risk_model_learned.json
"""

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ROOT / "edge-node"))

import w3_meva_longrun as ml  # noqa: E402
from w3_meva_longrun import (LOOP_FPS, WIDTHS, storage_states, state_runs,  # noqa: E402
                             enc_args, roi_chain)
from temporal_policy import (STATE_NORMAL, STATE_ALERT, STATE_CRITICAL,  # noqa: E402
                             STATE_GOP_SECONDS)
import w3_event_recall as rec  # noqa: E402
from risk_model import load_settings  # noqa: E402

CAM_FPS = 3.0
REP = int(round(LOOP_FPS / CAM_FPS))        # loop frames per camera frame (5)
CLIP_FRAMES = 900                           # 5 minutes of camera frames
STATES = (STATE_NORMAL, STATE_ALERT, STATE_CRITICAL)
ARMS = {
    "W3-design": dict(res=True, fps={STATE_NORMAL: 2.0, STATE_ALERT: CAM_FPS,
                                     STATE_CRITICAL: CAM_FPS},
                      gop=dict(STATE_GOP_SECONDS), hold_s=0.0),
    "W3-tuned": dict(res=True, fps={STATE_NORMAL: 1.0, STATE_ALERT: CAM_FPS,
                                    STATE_CRITICAL: CAM_FPS},
                     gop={STATE_NORMAL: 30.0, STATE_ALERT: 2.0, STATE_CRITICAL: 2.0},
                     hold_s=5.0),
}


class _ResizeOnce:
    """risk_model's cv2 with resize memoised on its source array: a repeated
    camera frame is the same array object, so the learned model's 320 px
    downscale is computed once per camera frame instead of five times.
    Exact (same input, same output; `small` is never modified in place);
    every other attribute passes through to cv2."""

    def __init__(self, cv):
        self._cv, self._last = cv, None

    def __getattr__(self, name):
        return getattr(self._cv, name)

    def resize(self, src, dsize, *args, **kw):
        key = (tuple(dsize), args, tuple(sorted(kw.items())))
        if self._last is not None and self._last[0] is src and self._last[1] == key:
            return self._last[2]
        out = self._cv.resize(src, dsize, *args, **kw)
        self._last = (src, key, out)
        return out


def probe_frames(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                        "stream=nb_frames", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    return int(r.stdout.strip())


def count_packets(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v",
                        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    return int(r.stdout.strip() or 0)


def clip_list(data, start_clock_s):
    clips, t = [], 0.0
    for p in range(1, 5):
        part = Path(data) / f"part{p}.avi"
        n = probe_frames(part)
        for i, a in enumerate(range(0, n, CLIP_FRAMES)):
            m = min(CLIP_FRAMES, n - a)
            g = t + a / CAM_FPS
            clips.append({"key": f"part{p}_{i:03d}", "part": p, "frame0": a, "frames": m,
                          "start_s": round(g, 3),
                          "hour": int(((start_clock_s + g) // 3600) % 24)})
        t += n / CAM_FPS
    return clips


def cut_clip(data, c, dst):
    """The clip's camera frames, exactly: input seek to a frame's own time
    (accurate seek keeps frames with pts >= the seek point)."""
    t = max(0.0, c["frame0"] / CAM_FPS - 0.01)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-fflags", "+genpts",
                    "-ss", f"{t:.4f}", "-i", str(Path(data) / f"part{c['part']}.avi"),
                    "-frames:v", str(c["frames"]), "-an", "-c:v", "libx264", "-crf", "12",
                    "-preset", "ultrafast", "-g", str(int(5 * CAM_FPS)), "-pix_fmt", "yuv420p",
                    "-r", f"{CAM_FPS:g}"] + ml.COLOR + [str(dst)], check=True)
    got = count_packets(dst)
    if got != c["frames"]:
        raise RuntimeError(f"{c['key']}: cut {got} frames, expected {c['frames']}")


def analyse(path, runners, det, merge_rois, t_offset):
    """Each camera frame fed REP times to every runner (15 fps loop). Returns
    per-runner loop-frame records, camera frames read, YOLO calls, mean luma."""
    cap = cv2.VideoCapture(str(path))
    recs = {k: [] for k in runners}
    for r in runners.values():
        r.fps = LOOP_FPS
    j, n_cam, n_det, luma = 0, 0, [0], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean = float(cv2.mean(gray)[0])
        if n_cam % 30 == 0:
            luma.append(mean)
        memo = []

        def get_det(_idx, frame=frame, mean=mean, memo=memo):
            if not memo:                    # same branch as w3_meva_longrun.analyse
                df = frame
                if mean < 80:
                    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                    l, a, b = cv2.split(lab)
                    l = cv2.createCLAHE(clipLimit=4.0 if mean < 40 else 3.0,
                                        tileGridSize=(8, 8)).apply(l)
                    df = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
                n_det[0] += 1
                memo.append(det.detect(df, conf=0.20 if mean < 80 else 0.30))
            return copy.deepcopy(memo[0])   # merge_rois keeps and edits the dicts
        for _ in range(REP):
            for k, r in runners.items():
                r.step(t_offset + j, frame, gray, get_det, merge_rois)
                recs[k].append({"state": r.state,
                                "boxes": [{"bbox": b["bbox"], "priority": b.get("priority", "low")}
                                          for b in r.rois]})
            j += 1
        n_cam += 1
    cap.release()
    return recs, n_cam, n_det[0], (sum(luma) / len(luma) if luma else None)


def encode_uniform(src, out):
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src)]
                   + enc_args(int(2 * CAM_FPS), True, out), check=True)
    return os.path.getsize(out)


def encode_segment(src, recs, run, arm, src_w, src_h, out, work):
    """w3_meva_longrun.encode_segment on the 3 fps clip: seek to the camera
    frame holding loop frame run["a"], repeat to 15 fps, drop the loop frames
    before run["a"], then take every k-th loop frame (k >= REP, so every
    stored frame is a distinct camera frame)."""
    st = run["state"]
    k = max(REP, int(LOOP_FPS // arm["fps"][st]))
    ofps = LOOP_FPS / k
    gop = max(1, int(round(arm["gop"][st] * ofps)))
    if arm["res"] and WIDTHS[st]:
        w = WIDTHS[st]
        h = int(round(src_h * w / src_w / 2)) * 2
    else:
        w, h = src_w, src_h
    sx, sy = w / src_w, h / src_h
    idx = list(range(run["a"], run["b"], k))
    win = max(1, int(round(8 / k)))
    a0, off = divmod(run["a"], REP)
    head = (f"[0:v]fps={LOOP_FPS},trim=start_frame={off}:end_frame={off + run['b'] - run['a']},"
            f"setpts=PTS-STARTPTS,select='not(mod(n\\,{k}))',setpts=N/({ofps}*TB)")
    if (w, h) != (src_w, src_h):
        head += f",scale={w}:{h}:flags=area"
    n = len(idx)
    n_win = (n + win - 1) // win
    parts = []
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
           "-ss", f"{max(0.0, a0 / CAM_FPS - 0.01):.4f}", "-i", str(src),
           "-filter_complex_script", str(gfile), "-map", "[out]",
           "-r", f"{ofps:.6f}", "-frames:v", str(n)]
    cmd += enc_args(gop, scenecut=(st != STATE_NORMAL), out=out)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"segment encode rc={r.returncode}: {r.stderr[-600:]}")
    got = count_packets(out)
    if not (n - 1 <= got <= n):
        raise RuntimeError(f"segment {st} {run}: {got} packets, expected {n}")
    return os.path.getsize(out), got


def summarise(recs, contiguous):
    runs = state_runs(recs)
    onsets = [r["a"] for x, r in zip(runs, runs[1:]) if r["state"] == STATE_CRITICAL]
    if runs and runs[0]["state"] == STATE_CRITICAL and not contiguous:
        onsets.insert(0, runs[0]["a"])
    return runs, {
        "state_seconds": {s: round(sum(r["b"] - r["a"] for r in runs if r["state"] == s)
                                   / LOOP_FPS, 2) for s in STATES},
        "state_runs": len(runs), "critical_onsets": len(onsets),
        "critical_onset_s": [round(a / LOOP_FPS, 3) for a in onsets],
        "runs": [[r["state"], r["a"], r["b"]] for r in runs]}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="dir with part1.avi .. part4.avi")
    p.add_argument("--out", required=True)
    p.add_argument("--risk-model", required=True, help="calibrated risk_model_<name>.json")
    p.add_argument("--start-clock", default="16:00:00",
                   help="clock time of the first frame (inferred from the lighting)")
    p.add_argument("--storage-every", type=int, default=4,
                   help="full storage encodes on every k-th clip; analysis on all")
    p.add_argument("--max-clips", type=int, default=0)
    p.add_argument("--parts", default="",
                   help="comma list of the parts this worker does (default: all). Clips keep "
                        "their global index, so the storage clips are the same")
    p.add_argument("--shard", default="",
                   help="worker name: rows go to clips_<shard>.jsonl and temporary files to "
                        "work_<shard>/ (default clips.jsonl, work/)")
    a = p.parse_args()
    hh, mm, ss = (int(x) for x in a.start_clock.split(":"))
    model = load_settings(a.risk_model)
    name = model["model"]
    out = Path(a.out)
    work = out / (f"work_{a.shard}" if a.shard else "work")
    work.mkdir(parents=True, exist_ok=True)
    res_path = out / (f"clips_{a.shard}.jsonl" if a.shard else "clips.jsonl")
    rows = [json.loads(l) for f in sorted(out.glob("clips*.jsonl"))     # every worker's rows
            for l in f.read_text().splitlines()]
    if any(r["risk_model"] != name or r["start_clock"] != a.start_clock for r in rows):
        sys.exit(f"[adoc] {out} has rows made with another model or clock: use another --out")
    done = {r["key"] for r in rows}
    parts = {int(x) for x in a.parts.split(",")} if a.parts else None
    clips = clip_list(a.data, hh * 3600 + mm * 60 + ss)
    if a.max_clips:
        clips = clips[:a.max_clips]
    tmp = out / f".clip_list.{os.getpid()}.json"      # workers write the same list: atomic
    tmp.write_text(json.dumps(clips, indent=1))
    os.replace(tmp, out / "clip_list.json")
    mine = [c for c in clips if parts is None or c["part"] in parts]
    tag = f" parts {a.parts}" if parts else ""
    print(f"[adoc]{tag}: {len(mine)} of {len(clips)} clips "
          f"({sum(c['frames'] for c in mine) / CAM_FPS / 3600:.2f} h), "
          f"{sum(c['key'] in done for c in mine)} already done; risk model {name}, "
          f"start {a.start_clock}", flush=True)

    from detector import create_detector
    # one ONNX Runtime thread: this run shares the CPU with other jobs, and a
    # spinning 4-thread pool under contention was 18x slower per call
    det = create_detector("yolo-onnx", str(ROOT / "models" / "yolov8n.pt"), threads=1)
    merge_rois, _ = rec._live_fns()
    import risk_model
    risk_model.cv2 = _ResizeOnce(cv2)

    # The node state carries over the whole day. On resume, replay the last
    # done clip's predecessor chain is not possible cheaply, so a resumed run
    # restarts the runners at the first clip to do (recorded per row).
    runners, t_loop = None, 0
    resumed = any(c["key"] in done for c in mine)
    for i, c in enumerate(clips):              # i stays global: the storage clips are fixed
        if c["key"] in done or (parts is not None and c["part"] not in parts):
            runners = None                     # the state only carries to the very next clip
            continue
        t0 = time.perf_counter()
        src = work / "clip.mkv"
        cut_clip(a.data, c, src)
        fresh = runners is None
        if fresh:
            runners = {name: rec.Runner("REF", c["hour"], LOOP_FPS, model=model),
                       "original": rec.Runner("REF", c["hour"], LOOP_FPS, model=None)}
            t_loop = 0
        for r in runners.values():
            r.hour = c["hour"]
        recs, n_cam, n_det, luma = analyse(src, runners, det, merge_rois, t_loop)
        t_loop += len(recs[name])
        cap = cv2.VideoCapture(str(src))
        src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        runs, summ = summarise(recs[name], contiguous=not fresh)
        _, summ_o = summarise(recs["original"], contiguous=not fresh)
        row = {"key": c["key"], "part": c["part"], "frame0": c["frame0"], "start_s": c["start_s"],
               "hour": c["hour"], "start_clock": a.start_clock, "risk_model": name,
               "runner_restarted": fresh, "resumed_run": resumed,
               "duration_s": round(len(recs[name]) / LOOP_FPS, 2), "camera_frames": n_cam,
               "loop_frames": len(recs[name]), "res": [src_w, src_h], "yolo_calls": n_det,
               "mean_luma": round(luma, 1) if luma is not None else None,
               **summ, "original": summ_o,
               "bytes": {}, "bytes_by_state": {}, "storage_runs": {},
               "storage_measured": (i % a.storage_every == 0)}
        if row["storage_measured"]:
            uni = work / "uniform.mp4"
            row["bytes"]["uniform"] = encode_uniform(src, uni)
            uni.unlink()
            seg_cache = {}
            for arm_name, arm in ARMS.items():
                sruns = state_runs(recs[name], storage_states(recs[name], arm["hold_s"]))
                row["storage_runs"][arm_name] = len(sruns)
                row.setdefault("bytes_seconds_by_state", {})[arm_name] = {
                    s: round(sum(r["b"] - r["a"] for r in sruns if r["state"] == s) / LOOP_FPS, 2)
                    for s in STATES}
                tot, by = 0, {}
                for r in sruns:
                    st = r["state"]
                    key = (st, r["a"], r["b"], arm["fps"][st], arm["gop"][st])
                    if key not in seg_cache:
                        seg = work / "seg.mp4"
                        seg_cache[key], _ = encode_segment(src, recs[name], r, arm, src_w, src_h,
                                                           seg, work)
                        seg.unlink()
                    tot += seg_cache[key]
                    by[st] = by.get(st, 0) + seg_cache[key]
                row["bytes"][arm_name] = tot
                row["bytes_by_state"][arm_name] = by
        row["wall_s"] = round(time.perf_counter() - t0, 1)
        with open(res_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        src.unlink()
        cut = ({k: round(100 * (1 - v / row["bytes"]["uniform"]), 1)
                for k, v in row["bytes"].items() if k != "uniform"}
               if row["storage_measured"] else "analysis-only")
        print(f"[adoc] {i + 1}/{len(clips)} {c['key']} h{c['hour']:02d} luma={row['mean_luma']} "
              f"N/A/C={summ['state_seconds']} onsets={summ['critical_onsets']} "
              f"orig N/A/C={summ_o['state_seconds']} cut={cut} wall={row['wall_s']}s", flush=True)
    print(f"[adoc] DONE{tag}", flush=True)


if __name__ == "__main__":
    main()
