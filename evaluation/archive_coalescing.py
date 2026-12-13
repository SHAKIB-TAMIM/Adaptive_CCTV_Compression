#!/usr/bin/env python3
"""
Coalesced event archives on real onset sequences (2026-12-07).

The nodes used to write one archive per CRITICAL onset: its 15 s pre-event
buffer and its 10 s post window. Since 2026-12-07 onsets whose windows
overlap share one archive (event_archive.EvidenceRecorder): an onset while
an archive is open joins it, and a new archive stores only frames no
earlier archive holds. The archived time is then the union of the onsets'
[t - 15 s, t + 10 s] windows instead of their sum. This script measures
that difference on the onset sequences the live state machine produces on
real footage, replayed from the per-frame caches of risk_features.py (the
cached live risk; risk_model.replay_original is the node's state machine,
risk_model.replay the calibrated one):
  UCF-Crime   static shots of the cached test videos (risk_calibration's cut
              split and static test), each an independent stream
  MEVA        cached long-run clips, each an independent stream
Windows are clipped to their stream (a node that has just started has no
earlier frames). Archives are counted by the recorder's rule (an onset at
or before the open archive's end joins it), before the 300 s continuation
split. Risk model: the shipped (original) one; calibrated ones with
--settings risk_model_<name>.json.

Usage:
  python3 evaluation/archive_coalescing.py --ucf experiments/risk_calibration_20261206/features \\
      --meva experiments/risk_calibration_20261206/features_meva \\
      --out experiments/archive_coalescing_20261207
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(BASE))

import risk_calibration as rc  # noqa: E402
from event_archive import onset_union_seconds  # noqa: E402
from risk_model import Logistic, replay  # noqa: E402

PRE_S, POST_S = rc.PRE_S, rc.POST_S


def recorder_archives(onsets, post_s=POST_S):
    """Archives the EvidenceRecorder opens for these onset times."""
    n, until = 0, None
    for t in sorted(onsets):
        if until is not None and t <= until:
            until = max(until, t + post_s)
        else:
            n, until = n + 1, t + post_s
    return n


def streams(ucf_dir, meva_dir, need_x):
    """(group, name, t, fps, risk, alert, X) per independent stream."""
    out = []
    for p in sorted(Path(ucf_dir).glob("*.json.gz")) if ucf_dir else []:
        meta, df, rois, shifts = rc.load(p)
        group = "UCF normal" if meta["category"] == "Normal" else "UCF anomaly"
        for s in rc.shots(meta, df, shifts, True):
            if s["keep"]:
                out.append(_stream(group, meta["name"], meta, df, rois, s["a"], s["b"], need_x))
    for p in sorted(Path(meva_dir).glob("*.json.gz")) if meva_dir else []:
        meta, df, rois, _ = rc.load(p)
        out.append(_stream(f"MEVA {meta['camera']}", meta["key"], meta, df, rois, 0, len(df), need_x))
    return out


def _stream(group, name, meta, df, rois, a, b, need_x):
    fps = meta["src_fps"] / meta["step"]
    risk = df.risk.values[a:b]
    return {"group": group, "name": name, "t": df.t.values[a:b], "fps": fps, "risk": risk,
            "alert": risk >= rc.RISK_NORMAL_THRESHOLD,
            "X": rc.stream_features(df, rois, fps, a, b) if need_x else None}


def states_of(st, settings):
    if settings is None:
        return rc.replay_risk(st["risk"])
    if settings.get("logistic"):
        lr = Logistic(settings["logistic"])
        score = np.array([lr(x) for x in st["X"]])
    else:
        score = st["risk"]
    return replay(score, st["alert"], st["fps"], settings["tau"], settings["hold_s"],
                  settings["debounce"])


def measure(sts, settings):
    groups = {}
    for st in sts:
        s = states_of(st, settings)
        onsets = [a for a, _ in rc.episodes(st["t"], s, st["fps"])]
        t0, t1 = float(st["t"][0]), float(st["t"][-1]) + 1.0 / st["fps"]
        total, union, _ = onset_union_seconds(onsets, PRE_S, POST_S, t0, t1)
        g = groups.setdefault(st["group"], {"streams": 0, "videos": set(), "hours": 0.0,
                                            "onsets": 0, "archives": 0, "sum_s": 0.0,
                                            "union_s": 0.0, "streams_with_overlap": 0})
        g["streams"] += 1
        g["videos"].add(st["name"])
        g["hours"] += (t1 - t0) / 3600
        g["onsets"] += len(onsets)
        g["archives"] += recorder_archives(onsets)
        g["sum_s"] += total
        g["union_s"] += union
        g["streams_with_overlap"] += int(union < total - 1e-6)
    out = {}
    for name in sorted(groups) + ["all"]:
        g = groups[name] if name != "all" else {
            k: (sum(x[k] for x in groups.values()) if k != "videos"
                else set().union(*[x["videos"] for x in groups.values()])) for k in
            ("streams", "videos", "hours", "onsets", "archives", "sum_s", "union_s",
             "streams_with_overlap")}
        out[name] = {"videos": len(g["videos"]), "streams": g["streams"],
                     "hours": round(g["hours"], 3), "onsets": g["onsets"],
                     "onsets_per_hour": round(g["onsets"] / g["hours"], 1) if g["hours"] else None,
                     "archives": g["archives"],
                     "onsets_per_archive": round(g["onsets"] / g["archives"], 2) if g["archives"] else None,
                     "streams_with_overlap": g["streams_with_overlap"],
                     "archived_s_one_per_onset": round(g["sum_s"], 1),
                     "archived_s_coalesced": round(g["union_s"], 1),
                     "archived_time_saving_pct": round(100 * (1 - g["union_s"] / g["sum_s"]), 1)
                     if g["sum_s"] else None}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ucf", default="")
    p.add_argument("--meva", default="")
    p.add_argument("--settings", action="append", default=[],
                   help="calibrated risk model settings (risk_model_<name>.json)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    models = {"original": None}
    for s in a.settings:
        st = json.loads(Path(s).read_text())
        models[Path(s).stem.replace("risk_model_", "")] = st
    sts = streams(a.ucf, a.meva, any(m and m.get("logistic") for m in models.values()))
    res = {"pre_s": PRE_S, "post_s": POST_S, "ucf": a.ucf, "meva": a.meva,
           "settings": a.settings, "models": {}}
    for name, settings in models.items():
        res["models"][name] = measure(sts, settings)
        print(f"[coalesce] {name}")
        for grp, r in res["models"][name].items():
            print(f"   {grp:12s} {r['videos']:4d} videos {r['streams']:4d} streams {r['hours']:7.2f} h "
                  f"onsets {r['onsets']:4d} ({r['onsets_per_hour']}/h) -> archives {r['archives']:4d} | "
                  f"archived {r['archived_s_one_per_onset']:8.1f} s -> {r['archived_s_coalesced']:8.1f} s "
                  f"(-{r['archived_time_saving_pct']}%)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
