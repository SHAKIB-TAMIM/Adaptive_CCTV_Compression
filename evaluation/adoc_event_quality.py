#!/usr/bin/env python3
"""
Picture quality of the walkway's event clips made by the node's two encoders
(2026-12-18): the graphics chip (`--archive-encoder gpu`, h264_vaapi QP 23, what
start.sh uses) against the processor (`x264`, CRF 23, what adoc_storage_v2.py
measured), on the same frames of the same storage clips. PSNR of every stored
frame against the clip as adoc_storage_v2.py cuts it, one frame in memory at a
time (a whole clip at 2048x1536 does not fit). Writes event_quality_check.json.

  python3 evaluation/adoc_event_quality.py part4_044 part3_020

ADOC licence: internal research use, no redistribution. The archives and cuts it
writes stay under the git-ignored experiments/ directory and are deleted.
"""
import gzip, json, sys
from pathlib import Path
import numpy as np, cv2
ROOT = Path("/home/brothers/cctv-compression")
sys.path.insert(0, str(ROOT / "evaluation")); sys.path.insert(0, str(ROOT / "edge-node"))
import adoc_storage_v2 as s
out = ROOT / "experiments/adoc_storage_v2_20261217"
work = out / "work_quality"
from shutil import rmtree
at, _states = s.day_states(json.loads((ROOT / "experiments/alarm_rule_v2_20261217/adoc_states_v2.json").read_text()))
spans = s.event_spans(_states)
clips = {c["key"]: c for c in s.al.clip_list(str(s.DATA), 16 * 3600)}
res = {}
try:
    for key in sys.argv[1:]:
        c = clips[key]
        work.mkdir(parents=True, exist_ok=True)
        src = work / f"{key}_src.mkv"
        warm = s.WARM if c["frame0"] else 0
        s.al.cut_clip(str(s.DATA), dict(c, frame0=c["frame0"] - s.WARM, frames=s.WARM + c["frames"]) if warm else c, src)
        for enc in ("x264", "gpu"):
            r = s.events_only(c, at, spans, work / enc, enc, keep=True)
            idmap, caps = {}, []
            for d in sorted((work / enc / key).glob("event_*")):
                with gzip.open(d / "frames.jsonl.gz", "rt") as f:
                    for x in f:
                        idmap[json.loads(x)["frame_id"]] = len(caps)
                caps.append(cv2.VideoCapture(str(d / "archive.mp4")))
            ps, cap, k = [], cv2.VideoCapture(str(src)), -warm
            while True:
                ok, ref = cap.read()
                if not ok:
                    break
                if k in idmap:
                    ok2, fr = caps[idmap[k]].read()
                    if ok2:
                        mse = float(np.mean((fr.astype(np.float32) - ref.astype(np.float32)) ** 2))
                        ps.append(10 * np.log10(255 ** 2 / max(mse, 1e-6)))
                k += 1
            cap.release()
            for x in caps:
                x.release()
            res.setdefault(key, {})[enc] = {"bytes": r["events"], "frames": len(ps), "expected": len(idmap),
                                            "psnr_mean": round(float(np.mean(ps)), 2),
                                            "psnr_p5": round(float(np.percentile(ps, 5)), 2)}
            rmtree(work / enc / key)
        src.unlink()
        print(key, res[key], flush=True)
finally:
    rmtree(work, ignore_errors=True)
(out / "event_quality_check.json").write_text(json.dumps(res, indent=1))
