#!/usr/bin/env python3
"""
Event-archive storage cost (task 2.17).

Every CRITICAL onset makes the live node archive the 15 s pre-event buffer
and the 10 s post window (original full-resolution frames, every analysed
frame). No storage figure counted these bytes so far (2.13 state rates, the
MEVA long run, gate G2). This script measures them and puts them back.

Part A - bytes per onset, on real footage. Consecutive 25 s windows
(375 frames at the 15 fps loop rate) of each source clip are archived:
  jpeg   the legacy format: cv2.imwrite default (q95) per frame + a meta
         JSON per pre frame, sizes taken from cv2.imencode on the same frames
  video  the new format: the real edge-node EventArchive (225 pre + 150 post
         frames), all files of the event directory incl. the manifest
Also reported: encode wall time and PSNR to the source frames (every 25th).

Part B - storage cuts with the archive term, from the MEVA long run:
  cut = 1 - sum(adaptive bytes + onsets x bytes per onset) / sum(uniform bytes)
over the storage-measured clips (ratio estimator, as w3_meva_summary), with
a 95 % clip-bootstrap CI (2000 resamples, seed 0). Archives are triggered by
the analysis state machine, so a clip's onsets are its `critical_onsets`
for both W3 arms. Concurrent archives are counted in full, as the node
writes each event's pre-buffer and post window independently.

Usage:
  python3 evaluation/archive_cost.py --out experiments/archive_cost_20261206 \
      --source G299=/path/g299_excerpt.avi --source G423=/path/g423_excerpt.avi
"""

import argparse
import itertools
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(BASE))

from event_archive import ARCHIVE_ENCODER, EventArchive, verify_archive  # noqa: E402

LOOP_FPS = 15.0
PRE, POST = 225, 150                 # 15 s + 10 s at the loop rate
MEVA = ROOT / "experiments" / "phase2_meva_longrun_20261117"
ARMS = ("W3-design", "W3-tuned")
META = {"frame_id": 123456, "t": 1796570347.123,
        "rois": [{"bbox": [812, 344, 901, 571], "priority": "high"},
                 {"bbox": [1210, 402, 1288, 590], "priority": "high"}], "risk": 0.7123}


def psnr(a, b):
    e = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if e == 0 else float(10 * np.log10(255 ** 2 / e))


def frames_at_loop_rate(path):
    cap = cv2.VideoCapture(str(path))
    step = max(1, int(round((cap.get(cv2.CAP_PROP_FPS) or 30.0) / LOOP_FPS)))
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield f
        i += 1
    cap.release()


def measure_window(frames_iter, work):
    """Archive one 25 s window both ways, streaming (bounded memory)."""
    first = next(frames_iter, None)
    if first is None:
        return {"frames": 0}
    d = Path(tempfile.mkdtemp(prefix="arc_", dir=work)) / "event"
    arc = EventArchive(str(d), {"event_id": "measure"}, fps=LOOP_FPS,
                       size=(first.shape[1], first.shape[0]))
    jpeg_bytes, meta_bytes, jpeg_psnr, refs, n = 0, 0, [], {}, 0
    t_jpeg, t0 = 0.0, time.time()
    for k, f in enumerate(itertools.chain([first], frames_iter)):
        tj = time.perf_counter()
        ok, buf = cv2.imencode(".jpg", f)            # == cv2.imwrite default (q95)
        t_jpeg += time.perf_counter() - tj
        jpeg_bytes += len(buf)
        if k < PRE:
            meta_bytes += len(json.dumps(META))
        if k % 25 == 0:
            jpeg_psnr.append(psnr(f, cv2.imdecode(buf, cv2.IMREAD_COLOR)))
            refs[k] = f
        arc.add(f, dict(META, frame_id=k), "pre" if k < PRE else "post")
        n += 1
        while arc._q.qsize() > 30:                   # bound queued frames (memory)
            time.sleep(0.01)
        if n == PRE + POST:
            break
    arc.close()
    arc.join()
    wall = time.time() - t0
    ok, rep = verify_archive(str(d))
    vid_psnr, cap, k = [], cv2.VideoCapture(str(d / "archive.mp4")), 0
    while True:
        okf, g = cap.read()
        if not okf:
            break
        if k in refs:
            vid_psnr.append(psnr(refs[k], g))
        k += 1
    cap.release()
    files = {p.name: p.stat().st_size for p in d.iterdir()}
    res = {"frames": n, "size": [arc.w, arc.h],
           "jpeg": {"bytes": jpeg_bytes + meta_bytes, "frame_bytes_mean": jpeg_bytes / max(n, 1),
                    "psnr_db": round(float(np.mean(jpeg_psnr)), 2),
                    "encode_s": round(t_jpeg, 2)},
           "video": {"bytes": sum(files.values()), "files": files, "verify_ok": ok,
                     "decoded": rep.get("decoded"), "psnr_db": round(float(np.mean(vid_psnr)), 2),
                     "wall_s": round(wall, 2), "encode_s": arc.encode_s}}
    shutil.rmtree(d.parent)
    return res


def part_a(sources, work, max_windows):
    out = {}
    for cam, path in sources:
        it = frames_at_loop_rate(path)
        wins = []
        for _ in range(max_windows):
            w = measure_window(it, work)
            if w["frames"] < PRE + POST:
                break                                # partial window: not counted
            wins.append(w)
            print(f"[arc] {cam} window {len(wins)}: jpeg {w['jpeg']['bytes'] / 1e6:.1f} MB "
                  f"({w['jpeg']['psnr_db']} dB) | video {w['video']['bytes'] / 1e6:.2f} MB "
                  f"({w['video']['psnr_db']} dB, verify {w['video']['verify_ok']}, "
                  f"{w['video']['wall_s']} s)", flush=True)
        out[cam] = {"source": str(path), "windows": wins,
                    "jpeg_mb_per_onset": round(float(np.mean([w["jpeg"]["bytes"] for w in wins])) / 1e6, 2),
                    "video_mb_per_onset": round(float(np.mean([w["video"]["bytes"] for w in wins])) / 1e6, 3)}
        out[cam]["ratio"] = round(out[cam]["jpeg_mb_per_onset"] / out[cam]["video_mb_per_onset"], 1)
    return out


def clips(cam):
    rows = [json.loads(l) for l in (MEVA / cam / "clips.jsonl").read_text().splitlines()]
    return [r for r in rows if r.get("storage_measured") and r["bytes"].get("uniform")]


def cut(rows, arm, b_onset):
    u = sum(r["bytes"]["uniform"] for r in rows)
    a = sum(r["bytes"][arm] + r["critical_onsets"] * b_onset for r in rows)
    return 1 - a / u


def boot(rows, arm, b_onset, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = [cut([rows[i] for i in rng.integers(0, len(rows), len(rows))], arm, b_onset)
         for _ in range(n)]
    return [round(100 * float(np.percentile(v, 2.5)), 1), round(100 * float(np.percentile(v, 97.5)), 1)]


def part_b(per_onset):
    out = {}
    for cam in ("G423", "G299"):
        if not (MEVA / cam / "clips.jsonl").exists():
            continue
        rows = clips(cam)
        hours = sum(r["duration_s"] for r in rows) / 3600
        onsets = sum(r["critical_onsets"] for r in rows)
        uni_gb_h = sum(r["bytes"]["uniform"] for r in rows) / 1e9 / hours
        bo = per_onset.get(cam) or per_onset.get("G299" if cam == "G423" else "G423")
        cam_out = {"storage_clips": len(rows), "hours": round(hours, 3),
                   "critical_onsets": onsets, "onsets_per_hour": round(onsets / hours, 1),
                   "uniform_gb_per_hour": round(uni_gb_h, 4),
                   "per_onset_mb": {"jpeg": bo["jpeg_mb_per_onset"], "video": bo["video_mb_per_onset"]},
                   "per_onset_measured_on": cam if cam in per_onset else "other camera",
                   "arms": {}}
        for arm in ARMS:
            a = {"none": {"cut_pct": round(100 * cut(rows, arm, 0), 1), "ci95": boot(rows, arm, 0)}}
            for fmt in ("jpeg", "video"):
                b = bo[f"{fmt}_mb_per_onset"] * 1e6
                a[fmt] = {"cut_pct": round(100 * cut(rows, arm, b), 1), "ci95": boot(rows, arm, b),
                          "archive_gb_per_hour": round(onsets / hours * b / 1e9, 3)}
            cam_out["arms"][arm] = a
        # archive overhead as % of this camera's uniform rate, by onset rate
        cam_out["archive_pct_of_uniform_by_onsets_per_hour"] = {
            fmt: {str(k): round(100 * k * bo[f"{fmt}_mb_per_onset"] * 1e6 / (uni_gb_h * 1e9), 1)
                  for k in (1, 2, 5, 10, 20, 73)} for fmt in ("jpeg", "video")}
        out[cam] = cam_out
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--source", action="append", default=[], help="CAM=path (1080p clip)")
    p.add_argument("--windows", type=int, default=3)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="arc_work_"))
    sources = [(s.split("=", 1)[0], Path(s.split("=", 1)[1])) for s in a.source]
    res = {"encoder": ARCHIVE_ENCODER, "loop_fps": LOOP_FPS, "pre_frames": PRE, "post_frames": POST}
    res["per_onset"] = part_a(sources, work, a.windows)
    res["storage"] = part_b(res["per_onset"])
    shutil.rmtree(work, ignore_errors=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    for cam, v in res["per_onset"].items():
        print(f"[arc] {cam}: JPEG {v['jpeg_mb_per_onset']} MB vs video {v['video_mb_per_onset']} MB "
              f"per onset ({v['ratio']}x)")
    for cam, v in res["storage"].items():
        print(f"[arc] {cam}: {v['storage_clips']} clips, {v['hours']} h, {v['onsets_per_hour']} onsets/h, "
              f"uniform {v['uniform_gb_per_hour']} GB/h")
        for arm, x in v["arms"].items():
            print(f"      {arm:9s} cut: no archives {x['none']['cut_pct']}% {x['none']['ci95']} | "
                  f"+JPEG {x['jpeg']['cut_pct']}% {x['jpeg']['ci95']} | "
                  f"+video {x['video']['cut_pct']}% {x['video']['ci95']}")


if __name__ == "__main__":
    main()
