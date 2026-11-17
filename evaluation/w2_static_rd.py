#!/usr/bin/env python3
"""
W2 tasks 2.8 + 2.9: NORMAL-state static-camera encoder config, measured.

Rate-distortion ladders (x265 medium, constant-quality CRF) on static scenes
for four arms, all decoded and scored under the phase4 metric code
(eval_pair: global / dilated-ROI / background PSNR+SSIM):

  A0-uniform      GOP 60, keyint_min 30, x265 default scenecut, no ROI
                  (= the phase4 Method A encoder configuration)
  S1-longgop      GOP 300 (~10 s background refresh), scenecut off, no ROI
  S2-roi          GOP 60, scenecut off, native ROI (graph mode, 15-frame
                  ROI windows), background offset only where ROIs exist
  S3-normal       GOP 300 + scenecut off + native ROI + background offset
                  also on empty windows  (= proposed NORMAL-state config)
  S3-mild         S3 with milder offsets (HIGH -0.10, MED -0.05, BG +0.10;
                  libx265 scales qoffset by 51 -> about -5/-2.5/+5 QP,
                  vs the W1 defaults -15.3/-7.7/+12.8 QP). Sensitivity probe
                  only; full calibration is task 5.6.

ROIs (both for encoding and the ROI metric) come from one YOLOv8n pass on
the SOURCE (phase4 build_box_cache, conf 0.30) - identical masks for every
arm. BD-rate vs A0 uses the independent validate_bd implementation with
the locked gate (>=4 points per curve inside a >=1 dB shared interval).

Usage:
  python3 evaluation/w2_static_rd.py --out experiments/phase2_w2w3_20261116/static_rd
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ROOT / "edge-node"))

SRC = ROOT / "experiments" / "phase2_w2w3_20261116" / "sources"
CLIPS = {
    "cdnet_highway": SRC / "cdnet_highway.mp4",
    "cdnet_pedestrians": SRC / "cdnet_pedestrians.mp4",
    "cdnet_streetCornerAtNight": SRC / "cdnet_streetCornerAtNight.mp4",
    "day_empty_10s": SRC / "day_empty_10s.mp4",
}
ARMS = {
    "A0-uniform": dict(roi=False, gop=60, scenecut=True),
    "S1-longgop": dict(roi=False, gop=300, scenecut=False),
    "S2-roi": dict(roi=True, gop=60, bg_when_empty=False),
    "S3-normal": dict(roi=True, gop=300, bg_when_empty=True),
    "S3-mild": dict(roi=True, gop=300, bg_when_empty=True,
                    offsets=dict(q_high=-0.10, q_med=-0.05, q_bg=0.10)),
}
CRFS = [20, 23, 26, 29, 32, 35, 38]
OFFSETS = dict(q_high=-0.30, q_med=-0.15, q_bg=0.25)   # W1 defaults (5.6 calibrates)
COLOR = ["-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-color_range", "tv"]


def probe_frames_fps(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=nb_frames,r_frame_rate",
                          "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    n, d = s["r_frame_rate"].split("/")
    return int(s["nb_frames"]), float(n) / float(d)


def ensure_sources():
    ex = CLIPS["day_empty_10s"]
    if not ex.exists():
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(ROOT / "data/thesis_clips/day_empty.mp4"),
                        "-frames:v", "300", "-c:v", "libx264", "-qp", "0",
                        "-preset", "veryfast", "-pix_fmt", "yuv420p", str(ex)],
                       check=True)


def ensure_cache(clip, src, out):
    from phase4_sota import build_box_cache, MODEL_PATH
    from detector import create_detector
    cp = out / f"cache_{clip}.json"
    if not cp.exists():
        det = create_detector("yolo", str(MODEL_PATH))
        build_box_cache(src, cp, det)
    return cp


def encode(arm, src, dst, crf, cache_path):
    cfg = ARMS[arm]
    if not cfg["roi"]:
        x265 = "log-level=error" + ("" if cfg["scenecut"] else ":scenecut=0:open-gop=0")
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
               "-an", "-c:v", "libx265", "-preset", "medium", "-crf", str(crf),
               "-g", str(cfg["gop"]), "-keyint_min", str(cfg["gop"] // 2),
               "-pix_fmt", "yuv420p", "-x265-params", x265] + COLOR + [str(dst)]
        subprocess.run(cmd, check=True)
        return
    import argparse as ap
    import native_roi_encoder as nre
    ns = ap.Namespace(source=str(src), cache=str(cache_path), output=str(dst),
                      codec="libx265", bitrate=0, crf=crf, preset="medium",
                      gop=cfg["gop"], mode="graph", roi_window=15,
                      bg_when_empty=cfg["bg_when_empty"], max_regions=8, pad=8,
                      min_size=64, order="roi_first", auto_static=False,
                      workdir=None, keep_chunks=False,
                      **cfg.get("offsets", OFFSETS))
    if nre.encode(ns) != 0:
        raise RuntimeError(f"native ROI encode invalid: {dst}")


def job(args):
    clip, arm, crf, out = args
    from phase4_sota import eval_pair
    src = CLIPS[clip]
    out = Path(out)
    dst = out / "encodes" / f"{clip}__{arm}__crf{crf}.mp4"
    cp = out / f"cache_{clip}.json"
    n, fps = probe_frames_fps(src)

    def valid_output():
        if not dst.exists():
            return False
        try:
            return probe_frames_fps(dst)[0] == n
        except Exception:
            return False

    t0 = time.perf_counter()
    err = None
    for attempt in range(2):           # partial/killed outputs are redone
        if valid_output():
            break
        if dst.exists():
            dst.unlink()
        try:
            encode(arm, src, dst, crf, cp)
        except Exception as e:         # e.g. ffmpeg killed under memory pressure
            err = f"attempt {attempt + 1}: {e}"
    t_enc = time.perf_counter() - t0
    if not valid_output():
        print(f"[w2] FAILED {clip} {arm} crf{crf}: {err}", flush=True)
        return {"clip": clip, "arm": arm, "crf": crf, "error": str(err)}
    kbps = dst.stat().st_size * 8 / (n / fps) / 1000
    cache = [{"bbox_list": [b["bbox"] for b in f["boxes"]]}
             for f in json.loads(cp.read_text())]
    m = eval_pair(src, dst, cache)
    row = {"clip": clip, "arm": arm, "crf": crf, "kbps": round(kbps, 2),
           "encode_s": round(t_enc, 1), **m}
    print(f"[w2] {clip} {arm} crf{crf}: {kbps:.1f} kbps psnr={m['psnr']} "
          f"roi={m['roi_psnr']} bg={m['bg_psnr']}", flush=True)
    return row


def bd_table(rows):
    from validate_bd import bd_rate_independent
    res = []
    clips = sorted({r["clip"] for r in rows})
    for clip in clips:
        def curve(arm, metric):
            pts = sorted((r["kbps"], r[metric]) for r in rows
                         if r["clip"] == clip and r["arm"] == arm and r[metric] != "")
            return [p[1] for p in pts], [p[0] for p in pts]
        for arm in ARMS:
            if arm == "A0-uniform":
                continue
            for metric in ("roi_psnr", "psnr", "bg_psnr"):
                qa, ra = curve("A0-uniform", metric)
                qt, rt = curve(arm, metric)
                val, info = bd_rate_independent(qa, ra, qt, rt)
                res.append({"clip": clip, "arm": arm, "metric": metric,
                            "bd_rate_pct": val if info.get("ok") else "",
                            "valid": bool(info.get("ok")),
                            "reason": info.get("reason", "pass"),
                            "overlap_db": round(info.get("overlap_db", 0.0), 3),
                            "n_in_anchor": info.get("n_in_a"),
                            "n_in_test": info.get("n_in_t")})
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--clips", default=",".join(CLIPS))
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--crfs", default=",".join(map(str, CRFS)))
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    out = Path(a.out)
    (out / "encodes").mkdir(parents=True, exist_ok=True)
    ensure_sources()
    clips = [c for c in a.clips.split(",") if c]
    for c in clips:
        ensure_cache(c, CLIPS[c], out)
    jobs = [(c, arm, int(crf), str(out)) for c in clips
            for arm in a.arms.split(",") for crf in a.crfs.split(",")]
    # incremental results: rows.jsonl survives crashes; done jobs are reused
    done_path = out / "rows.jsonl"
    done = {}
    if done_path.exists():
        for line in done_path.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                done[(r["clip"], r["arm"], int(r["crf"]))] = r
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex, open(done_path, "a") as fh:
        for r in ex.map(job, todo):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if "error" not in r:
                done[(r["clip"], r["arm"], int(r["crf"]))] = r
    rows = [done[(c, arm, crf)] for c, arm, crf, _ in jobs if (c, arm, crf) in done]
    missing = [j[:3] for j in jobs if (j[0], j[1], j[2]) not in done]
    if missing:
        print(f"[w2] {len(missing)} jobs failed: {missing}")
    fields = list(rows[0])
    with open(out / "runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    bd = bd_table(rows)
    with open(out / "bd_rate.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(bd[0]))
        w.writeheader()
        w.writerows(bd)
    prov = {"command": " ".join(sys.argv), "wall_s_this_invocation": round(time.perf_counter() - t0, 1),
            "failed_jobs": missing,
            "arms": ARMS, "crfs": [int(x) for x in a.crfs.split(",")],
            "offsets": OFFSETS, "roi_window": 15, "encoder": "libx265 medium CRF",
            "ffmpeg": subprocess.run(["ffmpeg", "-version"], capture_output=True,
                                     text=True).stdout.splitlines()[0],
            "roi_source": "YOLOv8n conf 0.30 on source (phase4 build_box_cache)",
            "bd": "validate_bd.bd_rate_independent; anchor A0-uniform; gate >=4 pts/curve inside >=1 dB"}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    for r in bd:
        print(f"BD {r['clip']:28s} {r['arm']:11s} {r['metric']:9s} "
              f"{r['bd_rate_pct']!s:>8} {r['reason']}")


if __name__ == "__main__":
    main()
