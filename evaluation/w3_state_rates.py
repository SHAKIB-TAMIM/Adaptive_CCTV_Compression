#!/usr/bin/env python3
"""
W3 task 2.13: measured per-state bitrates feeding the 24-hour duty-cycle
storage model (evaluation/storage_duty_cycle.py).

For each static clip, encodes the clip the way each risk state would store
it (temporal_policy stride/GOP rules; x265 medium; one CRF for every arm so
the encoder quality setting is held fixed):

  uniform    native fps, GOP 60, x265 default scenecut, no ROI (phase4 A)
  normal     stride to ~2 fps, GOP 10 s, scenecut off, native ROI with the
             background offset on all windows (W2 S3 config)
  alert      stride to ~10 fps, GOP 2 s, scenecut off, native ROI
  critical   native fps, GOP 0.67 s, no ROI offsets (full quality)

Per arm it reports actual kbps over the clip duration (container included)
and PSNR / ROI-PSNR / BG-PSNR of the stored frames against the matching
source frames (phase4 eval_pair). It then writes one storage scenario JSON
per clip x occupancy profile, with measured=true, and runs the duty-cycle
model on them, plus an occupancy sweep (fraction of the day in
ALERT+CRITICAL) to show where the storage gate (G2: >=70 %) holds.

Occupancy hours are ASSUMED profiles (no 24 h recording exists yet - task
2.14); the per-state rates are measured.

Usage:
  python3 evaluation/w3_state_rates.py --out experiments/phase2_w2w3_20261116/state_rates
"""

import argparse
import csv
import json
import math
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ROOT / "edge-node"))

from temporal_policy import state_stride, state_gop  # noqa: E402

EXP = ROOT / "experiments" / "phase2_w2w3_20261116"
CLIPS = ["cdnet_highway", "cdnet_pedestrians", "cdnet_streetCornerAtNight",
         "day_empty_10s"]
OFFSETS = {"default": dict(q_high=-0.30, q_med=-0.15, q_bg=0.25),
           "mild": dict(q_high=-0.10, q_med=-0.05, q_bg=0.10)}
PROFILES = {   # hours per day in NORMAL / ALERT / CRITICAL (assumed)
    "quiet": (23.0, 0.9, 0.1),
    "moderate": (20.0, 3.5, 0.5),
    "busy": (16.0, 6.5, 1.5),
}
COLOR = ["-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-color_range", "tv"]


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=nb_frames,r_frame_rate",
                          "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    n, d = s["r_frame_rate"].split("/")
    return int(s["nb_frames"]), float(n) / float(d)


def decimate(src, dst, k, out_fps):
    """Lossless keep-every-k source for the decimated states."""
    if dst.exists():
        return
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(src), "-vf",
                    f"select='not(mod(n\\,{k}))',setpts=N/({out_fps}*TB)",
                    "-r", f"{out_fps:.6f}", "-c:v", "libx264", "-qp", "0",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", str(dst)],
                   check=True)


def plain_encode(src, dst, crf, gop, scenecut):
    x265 = "log-level=error" + ("" if scenecut else ":scenecut=0:open-gop=0")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(src), "-an", "-c:v", "libx265", "-preset", "medium",
                    "-crf", str(crf), "-g", str(gop),
                    "-keyint_min", str(max(1, gop // 2)), "-pix_fmt", "yuv420p",
                    "-x265-params", x265] + COLOR + [str(dst)], check=True)


def roi_encode(src, cache, dst, crf, gop, window, bg_empty, offsets):
    import native_roi_encoder as nre
    ns = Namespace(source=str(src), cache=str(cache), output=str(dst),
                   codec="libx265", bitrate=0, crf=crf, preset="medium",
                   gop=gop, mode="graph", roi_window=window,
                   bg_when_empty=bg_empty, max_regions=8, pad=8, min_size=64,
                   order="roi_first", auto_static=False, workdir=None,
                   keep_chunks=False, **offsets)
    last = None
    for attempt in range(2):   # one retry: a night-clip encode died once
        try:                    # under load and did not reproduce alone
            if nre.encode(ns) == 0:
                return
            last = "frame-count validation failed"
        except Exception as e:
            last = e
        print(f"[w3-rates] ROI encode attempt {attempt + 1} failed for {dst}: {last}",
              flush=True)
        if dst.exists():
            dst.unlink()
    raise RuntimeError(f"invalid ROI encode {dst}: {last}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--crf", type=int, default=28)
    p.add_argument("--offsets", default="mild", choices=list(OFFSETS))
    p.add_argument("--rd-dir", default=str(EXP / "static_rd"),
                   help="where the YOLO source caches (cache_<clip>.json) live")
    a = p.parse_args()
    from phase4_sota import eval_pair
    out = Path(a.out)
    (out / "work").mkdir(parents=True, exist_ok=True)
    offs = OFFSETS[a.offsets]
    rows = []
    for clip in CLIPS:
        src = EXP / "sources" / f"{clip}.mp4"
        cache_full = json.loads((Path(a.rd_dir) / f"cache_{clip}.json").read_text())
        n, fps = probe(src)
        dur = n / fps
        for state in ("uniform", "normal", "alert", "critical"):
            st = "critical" if state == "uniform" else state
            k = 1 if state in ("uniform", "critical") else state_stride(fps, st)
            ofps = fps / k
            gop = 60 if state == "uniform" else state_gop(fps, st)
            s_src, s_cache = src, cache_full
            if k > 1:
                s_src = out / "work" / f"{clip}__src_k{k}.mp4"
                decimate(src, s_src, k, ofps)
                s_cache = cache_full[::k]
            cpath = out / "work" / f"{clip}__cache_k{k}.json"
            cpath.write_text(json.dumps([{"frame_idx": i, "boxes": e["boxes"]}
                                         for i, e in enumerate(s_cache)]))
            dst = out / "work" / f"{clip}__{state}.mp4"
            if not dst.exists():
                if state in ("uniform", "critical"):
                    plain_encode(s_src, dst, a.crf, gop, scenecut=(state == "uniform"))
                else:
                    window = max(1, int(round(15 / k)))
                    roi_encode(s_src, cpath, dst, a.crf, gop, window,
                               bg_empty=(state == "normal"), offsets=offs)
            n_out, _ = probe(dst)
            n_src, _ = probe(s_src)
            if n_out != n_src:
                raise RuntimeError(f"{dst}: {n_out} frames, expected {n_src}")
            kbps = dst.stat().st_size * 8 / dur / 1000
            m = eval_pair(s_src, dst, [{"bbox_list": [b["bbox"] for b in e["boxes"]]}
                                       for e in s_cache])
            rows.append({"clip": clip, "state": state, "stride": k,
                         "out_fps": round(ofps, 3), "gop": gop, "crf": a.crf,
                         "kbps": round(kbps, 2), "psnr": m["psnr"],
                         "roi_psnr": m["roi_psnr"], "bg_psnr": m["bg_psnr"],
                         "frames": m["frames"], "roi_frames": m["roi_frames"]})
            print(f"[w3-rates] {clip} {state}: k={k} {ofps:.2f} fps gop={gop} "
                  f"{kbps:.1f} kbps psnr={m['psnr']} roi={m['roi_psnr']}", flush=True)
    with open(out / "state_rates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ── storage scenarios (measured rates x assumed occupancy) ──
    from storage_duty_cycle import evaluate
    scen_rows = []
    sdir = out / "scenarios"
    sdir.mkdir(exist_ok=True)
    for clip in CLIPS:
        r = {x["state"]: x for x in rows if x["clip"] == clip}
        for prof, (hn, ha, hc) in PROFILES.items():
            scn = {"name": f"{clip}/{prof}", "measured": True,
                   "occupancy": "assumed profile (no 24 h recording yet, task 2.14)",
                   "uniform": {"bitrate_kbps": r["uniform"]["kbps"]},
                   "states": {
                       "normal": {"hours": hn, "fps": r["normal"]["out_fps"],
                                  "bitrate_kbps": r["normal"]["kbps"]},
                       "alert": {"hours": ha, "fps": r["alert"]["out_fps"],
                                 "bitrate_kbps": r["alert"]["kbps"]},
                       "critical": {"hours": hc, "fps": r["critical"]["out_fps"],
                                    "bitrate_kbps": r["critical"]["kbps"]}}}
            (sdir / f"{clip}__{prof}.json").write_text(json.dumps(scn, indent=1))
            scen_rows.append(evaluate(scn))
    with open(out / "storage_24h.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scen_rows[0]))
        w.writeheader()
        w.writerows(scen_rows)

    # ── occupancy sweep: % of day in ALERT+CRITICAL (ALERT:CRITICAL = 4:1) ──
    sweep = []
    for clip in CLIPS:
        r = {x["state"]: x for x in rows if x["clip"] == clip}
        for pct in (0, 1, 2, 5, 10, 15, 20, 30, 40, 50):
            busy = 24 * pct / 100
            ha, hc = busy * 0.8, busy * 0.2
            scn = {"name": f"{clip}/sweep{pct}", "measured": True,
                   "uniform": {"bitrate_kbps": r["uniform"]["kbps"]},
                   "states": {"normal": {"hours": 24 - busy, "fps": 0,
                                         "bitrate_kbps": r["normal"]["kbps"]},
                              "alert": {"hours": ha, "fps": 0,
                                        "bitrate_kbps": r["alert"]["kbps"]},
                              "critical": {"hours": hc, "fps": 0,
                                           "bitrate_kbps": r["critical"]["kbps"]}}}
            e = evaluate(scn)
            sweep.append({"clip": clip, "pct_day_alert_or_critical": pct,
                          "reduction_pct": e["reduction_pct"],
                          "adaptive_gb_day": e["adaptive_gb_day"],
                          "uniform_gb_day": e["uniform_gb_day"]})
    with open(out / "occupancy_sweep.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sweep[0]))
        w.writeheader()
        w.writerows(sweep)
    (out / "provenance.json").write_text(json.dumps({
        "command": " ".join(sys.argv), "crf": a.crf, "offsets": a.offsets,
        "offset_values": offs, "profiles_hours_N_A_C": PROFILES,
        "sweep_alert_to_critical": "4:1",
        "note": "rates measured on static clips; occupancy assumed"}, indent=1))
    for s in scen_rows:
        print(f"{s['scenario']:40s} {s['uniform_gb_day']:7} -> "
              f"{s['adaptive_gb_day']:7} GB/day ({s['reduction_pct']}%)")


if __name__ == "__main__":
    main()
