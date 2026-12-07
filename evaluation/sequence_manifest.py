#!/usr/bin/env python3
"""
Sequence manifest (task 3.4): every local video the evaluations use, with
resolution, frame rate, frame count, duration, codec and SHA-256, so that a
reader can check they hold the same inputs (reproducibility package, 6.7).

Sequences are streamed sources too (MEVA clips are fetched and deleted per
clip; UCF-Crime test videos are read from the official zip by HTTP range):
those are listed by key with the byte size the source reports, since the
files are not kept.

Usage:
  python3 evaluation/sequence_manifest.py --out docs/sequences.csv
"""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL = [
    ("cdnet2014", "baseline/highway", "experiments/phase2_w2w3_20261116/sources/cdnet_highway.mp4"),
    ("cdnet2014", "baseline/pedestrians", "experiments/phase2_w2w3_20261116/sources/cdnet_pedestrians.mp4"),
    ("cdnet2014", "nightVideos/streetCornerAtNight",
     "experiments/phase2_w2w3_20261116/sources/cdnet_streetCornerAtNight.mp4"),
    ("ucf_crime", "Fighting002", "data/public/ucf_crime/Abnormal/Fighting002_x264.mp4"),
    ("ucf_crime", "Normal_Videos_015", "data/public/ucf_crime/Normal/Normal_Videos_015_x264.mp4"),
    ("ucf_crime", "Normal_Videos_050", "data/public/ucf_crime/Normal/Normal_Videos_050_x264.mp4"),
    ("thesis_clips", "day_empty", "data/thesis_clips/day_empty.mp4"),
    ("thesis_clips", "day_person", "data/thesis_clips/day_person.mp4"),
    ("thesis_clips", "night", "data/thesis_clips/night.mp4"),
    ("thesis_clips", "crowd", "data/thesis_clips/crowd.mp4"),
    ("thesis_clips", "motion_only", "data/thesis_clips/motion_only.mp4"),
]
STREAMED = [
    ("meva", "G423 2018-03-07", "experiments/phase2_meva_longrun_20261117/G423/clip_list.json"),
    ("meva", "G299 2018-03-07", "experiments/phase2_meva_longrun_20261117/G299/clip_list.json"),
    ("ucf_crime_test", "calibration manifest", "experiments/risk_calibration_20261206/features/ucf_manifest.json"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                          "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_packets"
                          ":format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s, f = j["streams"][0], j["format"]
    n, d = s["r_frame_rate"].split("/")
    return {"codec": s["codec_name"], "width": s["width"], "height": s["height"],
            "fps": round(float(n) / float(d), 3), "frames": int(s["nb_read_packets"]),
            "duration_s": round(float(f["duration"]), 2)}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = []
    for ds, name, rel in LOCAL:
        path = ROOT / rel
        if not path.exists():
            rows.append({"dataset": ds, "sequence": name, "path": rel, "status": "missing"})
            continue
        rows.append({"dataset": ds, "sequence": name, "path": rel, "status": "local",
                     **probe(path), "bytes": path.stat().st_size, "sha256": sha256(path)})
    for ds, name, rel in STREAMED:
        path = ROOT / rel
        if not path.exists():
            continue
        items = json.loads(path.read_text())
        size = sum(x.get("size", 0) for x in items) if isinstance(items, list) else 0
        rows.append({"dataset": ds, "sequence": f"{name} ({len(items)} items)", "path": rel,
                     "status": "streamed (not kept)", "bytes": size or "",
                     "sha256": sha256(path)})
    keys = ["dataset", "sequence", "path", "status", "codec", "width", "height", "fps",
            "frames", "duration_s", "bytes", "sha256"]
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    for r in rows:
        print(f"{r['dataset']:15s} {r['sequence']:34s} {r.get('width', '')}x{r.get('height', '')} "
              f"{r.get('fps', '')} fps {r.get('frames', '')} fr  {r['status']}")


if __name__ == "__main__":
    main()
