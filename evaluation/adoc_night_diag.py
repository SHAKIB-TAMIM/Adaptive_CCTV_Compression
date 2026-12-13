#!/usr/bin/env python3
"""
ADOC night diagnosis (post-hoc, not part of the pre-registered read in
experiments/adoc_24h_20261211/PROTOCOL.md): why the node stays in ALERT
through the night although few people pass.

Part A (annotations only): per 5-min clip, the share of camera frames with at
least one annotated "person walking" box (ADOC's high-frequency annotation,
`data/high_yolo_part<N>.jsonl`), against the node's recorded state occupancy
(`run/clips*.jsonl`) for the night clips (mean luma < 90, the protocol's split).

Part B (node detector): on every night clip with no annotated walker, the
shipped detector with the node's night branch (CLAHE below luma 80, conf
0.20; as adoc_longrun.analyse) on `--frames` camera frames from the clip's
middle; person detections are grouped by position (64 px grid) and the most
frequent position is reported with the share of frames it appears in.

The clips cut for Part B are written under the run directory (the ADOC
licence keeps derived files under experiments/) and deleted at once.

Usage:
  python3 evaluation/adoc_night_diag.py --run experiments/adoc_24h_20261211 \
      --out experiments/adoc_24h_20261211/night_diag.json
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import cv2

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ROOT / "edge-node"))

import adoc_longrun as al  # noqa: E402

GRID = 64              # px: detections in the same grid cell count as one place
NIGHT_LUMA = 90.0      # the protocol's day / night split


def walker_frames(data, part):
    """Frame numbers of part `part` with at least one annotated walker."""
    out = set()
    with open(Path(data) / f"high_yolo_part{part}.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r["lines"]:
                out.add(r["frame"])
    return out


def load_clips(run):
    rows = {}
    for f in sorted(Path(run).glob("clips*.jsonl")):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                rows[r["key"]] = r          # the last record of a clip wins (as adoc_read)
    return rows


def enhance(frame, mean):
    """The node's night branch (adoc_longrun.analyse / w3_meva_longrun.analyse)."""
    if mean >= 80:
        return frame, 0.30
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=4.0 if mean < 40 else 3.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR), 0.20


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", required=True, help="the ADOC run directory")
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=10, help="camera frames per walker-free clip")
    a = p.parse_args()
    run = Path(a.run)
    data, clips = run / "data", load_clips(run / "run")
    walk = {part: walker_frames(data, part) for part in range(1, 5)}

    # Part A
    night = [c for c in clips.values() if c.get("mean_luma") is not None and c["mean_luma"] < NIGHT_LUMA]
    buckets = collections.defaultdict(lambda: collections.Counter())
    per_clip = []
    for c in sorted(night, key=lambda c: c["start_s"]):
        frames = range(c["frame0"], c["frame0"] + c["camera_frames"])
        share = sum(f in walk[c["part"]] for f in frames) / c["camera_frames"]
        b = "no walker" if share == 0 else "walker in < 10 % of frames" if share < 0.10 else \
            "walker in >= 10 % of frames"
        s, o = c["state_seconds"], c["original"]["state_seconds"]
        k = buckets[b]
        k["clips"] += 1
        k["s"] += c["duration_s"]
        k["alert_or_higher_s"] += s["alert"] + s["critical"]
        k["critical_s"] += s["critical"]
        k["original_critical_s"] += o["critical"]
        per_clip.append({"key": c["key"], "hour": c["hour"], "walker_frame_share": round(share, 4)})
    part_a = {b: {"clips": k["clips"], "hours": round(k["s"] / 3600, 2),
                  "learned_alert_or_higher_pct": round(100 * k["alert_or_higher_s"] / k["s"], 1),
                  "learned_critical_pct": round(100 * k["critical_s"] / k["s"], 1),
                  "original_critical_pct": round(100 * k["original_critical_s"] / k["s"], 1)}
              for b, k in buckets.items()}
    def walker_share(cs):
        n = sum(c["camera_frames"] for c in cs)
        w = sum(sum(f in walk[c["part"]] for f in range(c["frame0"], c["frame0"] + c["camera_frames"])) for c in cs)
        return round(100 * w / max(n, 1), 1)
    day = [c for c in clips.values() if c.get("mean_luma") is not None and c["mean_luma"] >= NIGHT_LUMA]

    # Part B
    from detector import create_detector
    det = create_detector("yolo-onnx", str(ROOT / "models" / "yolov8n.pt"), threads=2)
    work = run / "diag"
    work.mkdir(exist_ok=True)
    empty = [c for c in sorted(night, key=lambda c: c["start_s"])
             if not any(f in walk[c["part"]] for f in range(c["frame0"], c["frame0"] + c["camera_frames"]))]
    places, any_person, n_frames, part_b = collections.Counter(), 0, 0, []
    for c in empty:
        mid = c["frame0"] + c["camera_frames"] // 2 - a.frames // 2
        src = work / "sample.mkv"
        al.cut_clip(data, {"part": c["part"], "frame0": mid, "frames": a.frames, "key": c["key"]}, src)
        cap = cv2.VideoCapture(str(src))
        clip_places, clip_any = collections.Counter(), 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            mean = float(cv2.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))[0])
            df, conf = enhance(frame, mean)
            persons = [d for d in det.detect(df, conf=conf) if d.get("class") == 0]
            cells = {(int(d["bbox"][0]) // GRID * GRID, int(d["bbox"][1]) // GRID * GRID) for d in persons}
            clip_places.update(cells)
            clip_any += bool(persons)
            n_frames += 1
        cap.release()
        src.unlink(missing_ok=True)
        places.update(clip_places)
        any_person += clip_any
        top = clip_places.most_common(1)
        part_b.append({"key": c["key"], "hour": c["hour"], "frames": a.frames,
                       "frames_with_person_detection": clip_any,
                       "top_place": list(top[0][0]) if top else None,
                       "top_place_frames": top[0][1] if top else 0})
    try:
        work.rmdir()
    except OSError:
        pass
    top = places.most_common(1)
    out = {
        "note": "post-hoc diagnosis, not part of the pre-registered read (PROTOCOL.md)",
        "night_luma_threshold": NIGHT_LUMA,
        "night_clips": len(night),
        "night_frames_with_annotated_walker_pct": walker_share(night),
        "day_clips": len(day),
        "day_frames_with_annotated_walker_pct": walker_share(day),
        "part_a_by_annotated_walkers": part_a,
        "walker_free_night_clips": len(empty),
        "part_b": {"frames_per_clip": a.frames, "frames": n_frames,
                   "frames_with_person_detection_pct": round(100 * any_person / max(n_frames, 1), 1),
                   "most_frequent_place": list(top[0][0]) if top else None,
                   "most_frequent_place_frames_pct": round(100 * top[0][1] / max(n_frames, 1), 1) if top else 0,
                   "clips_with_that_place": sum(1 for r in part_b if r["top_place"] == (list(top[0][0]) if top else None)),
                   "per_clip": part_b},
        "per_night_clip": per_clip,
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_night_clip",)}, indent=1)[:3000])


if __name__ == "__main__":
    main()
