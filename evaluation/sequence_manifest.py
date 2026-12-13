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
# new scenes (tasks 3.1 / 3.2): the DEV and TEST segments cut from the sources, as the G1 harness reads them
NEW = "experiments/new_scenes_20261211/run/segments"
NEW_SCENES = [("cdnet2014", "baseline/PETS2006", "pets2006"),
              ("cdnet2014", "nightVideos/winterStreet", "winterStreet"),
              ("meva", "G328 2018-03-07 11:00 (school)", "meva_G328"),
              ("meva", "G339 2018-03-07 11:00 (school)", "meva_G339"),
              ("meva", "G424 2018-03-07 11:00 (school)", "meva_G424"),
              ("meva", "G436 2018-03-07 11:00 (school)", "meva_G436")]
LOCAL += [(ds, f"{name} {split.upper()}", f"{NEW}/{key}__{split}.mp4")
          for ds, name, key in NEW_SCENES for split in ("dev", "test")]
# ADOC v1.1 (task 3.3's 24 h figure): the four parts of the one-day recording. Licence: internal
# research use, no redistribution; only names, sizes and checksums are listed here.
LOCAL += [("adoc", f"part{i}", f"experiments/adoc_24h_20261211/data/part{i}.avi") for i in range(1, 5)]
STREAMED = [
    ("meva", "G423 2018-03-07", "experiments/phase2_meva_longrun_20261117/G423/clip_list.json"),
    ("meva", "G299 2018-03-07", "experiments/phase2_meva_longrun_20261117/G299/clip_list.json"),
    ("ucf_crime_test", "calibration manifest", "experiments/risk_calibration_20261206/features/ucf_manifest.json"),
    ("meva", "new-scene sources G328 / G339 / G424 / G436", "experiments/new_scenes_20261211/meva_clips.json"),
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
        vals = items.values() if isinstance(items, dict) else items if isinstance(items, list) else []
        size = sum(x.get("size", 0) for x in vals if isinstance(x, dict))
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
