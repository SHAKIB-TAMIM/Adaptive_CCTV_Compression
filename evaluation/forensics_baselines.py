#!/usr/bin/env python3
"""
DCT perceptual-hash baselines and near-threshold edits for the two-tier
verifier (weakness review, 2026-12-07). Protocol fixed before any run, also
written to <out>/PREREGISTRATION.md:

Methods (content tier only; the SHA-256 tier, the alignment of deleted /
inserted frames and the metadata checks are common to all and not compared):
  ours          bms-32-v1 signatures from frames.jsonl, the frozen rule of
                forensics_v2 (rule.json: tau 31, k_grad 0), the verifier's
                content_report
  phash-global  the classic DCT pHash (as imagehash.phash): luma resized to
                32 x 32 (area), 2-D DCT-II, top-left 8 x 8 coefficients,
                bit = coefficient > their median; 64 bits per frame
  phash-4x4     the same hash on each block of a 4 x 4 grid (128 bytes per
                frame, the variant tried during development)
  phash-8x8     8 x 8 grid (512 bytes per frame; ours is 1,024)
Baseline hashes are computed at "capture" from the same source frames as
ours (the G1 segment frames the archives were built from). A frame is
flagged when its Hamming distance (block methods: any block's) to the
recorded hash exceeds tau. Frames are compared at equal index: every case
below keeps the frame count and order.

Thresholds (DEV only): tau = ceil(worst Hamming distance over all frames
of the ten DEV benign cases) + 2, the rule that fixed ours (no DEV benign
false alarm by construction). Sensitivity, the most favourable threshold a
baseline can have without DEV false alarms: tau = the worst value itself.

TEST cases (forensics_v2, re-created identically): the ten benign
transforms; box5, box sweep 0.25 / 0.5 / 1 / 2 %, inpaint. Reported per
method: benign frames flagged and archives with a false alarm; tampering
detected per archive (an edited frame flagged) and frame recall.

Near-threshold edits (TEST, new; forger re-encode x264 CRF 23 as before):
  fade{a}   the box5 rectangle in frames 100-114 darkened to (1 - a) x
            pixel, a in ALPHAS. Per method and scene: a* = the smallest a
            with an edited frame flagged, and its strength as the mean luma
            change inside the box before re-encoding (a x mean box luma).
  paste     the box5 rectangle in frames 100-114 replaced by the same
            rectangle of the next scene's archive frame (resized), then each
            32 x 32 signature cell's mean restored to the original by a
            uniform shift of its box pixels (3 iterations, clipped): built
            to defeat our block-mean signature. Per method: archives
            detected, frame recall; the edit's own signature residual and
            mean absolute luma change in the box.

Usage:
  python3 evaluation/forensics_baselines.py --out experiments/forensics_baselines_20261207
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.fftpack import dct

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(BASE))

import event_archive as ea  # noqa: E402
import forensics_v2 as fv  # noqa: E402
import perceptual_hash as ph  # noqa: E402

FV_OUT = ROOT / "experiments" / "forensics_v2_20261207"
BLOCKS = {"phash-global": 1, "phash-4x4": 4, "phash-8x8": 8}
METHODS = ["ours"] + list(BLOCKS)
ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00]
SPATIAL = ["box5"] + [f"box{a}" for a in fv.SWEEP] + ["inpaint"]
EDIT = range(100, 115)


# ── hashes ───────────────────────────────────────────────────────────────
def phash64(g32):
    c = dct(dct(g32, axis=0), axis=1)[:8, :8]
    return (c > np.median(c)).ravel()


# scipy.fftpack.dct (type II, unnormalised) as a matrix: rows 0..7 of
# C[k, n] = 2 cos(pi k (2n + 1) / 64), so C8 @ x @ C8.T is the top-left 8 x 8
_C8 = 2 * np.cos(np.pi * np.arange(8)[:, None] * (2 * np.arange(32)[None, :] + 1) / 64)


def block_hashes(frame, b):
    g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    ys, xs = np.linspace(0, h, b + 1).astype(int), np.linspace(0, w, b + 1).astype(int)
    blocks = np.stack([cv2.resize(g[ys[i]:ys[i + 1], xs[j]:xs[j + 1]], (32, 32),
                                  interpolation=cv2.INTER_AREA)
                       for i in range(b) for j in range(b)]).astype(np.float64)
    c = np.einsum("ij,bjk,lk->bil", _C8, blocks, _C8).reshape(b * b, 64)
    return (c > np.median(c, axis=1, keepdims=True)).reshape(b, b, 64)


def all_hashes(frames):
    return {m: np.stack([block_hashes(f, b) for f in frames]) for m, b in BLOCKS.items()}


def max_dist(rec, obs):
    """Per frame: the largest block Hamming distance."""
    return (rec != obs).sum(-1).reshape(len(rec), -1).max(1)


# ── frames ───────────────────────────────────────────────────────────────
def source_frames(scene, split):
    cap = cv2.VideoCapture(str(fv.G1 / "segments" / f"{scene}__{split}.mp4"))
    out = []
    while len(out) < fv.N_FRAMES:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def presented(work, ev, scene, split, case, frames, other):
    """-> (decoded presented frames, truth, extra). Mirrors forensics_v2.run_case."""
    truth, extra, clip = {"changed": []}, {}, None
    if case == "copy":
        return fv.decode_all(ev / "archive.mp4"), truth, extra
    if case == "remux":
        import subprocess
        clip = work / f"{scene}_{split}_remux.mkv"
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(ev / "archive.mp4"), "-c", "copy", str(clip)], check=True)
    elif case in fv.BENIGN:
        clip = fv.encode(frames, work / f"{scene}_{split}_{case}{fv.EXT.get(case, '.mp4')}",
                         fv.BENIGN[case])
    else:
        if case in SPATIAL:
            if case == "inpaint" and not any(fv.person_boxes(ev, k) for k in range(100, 130)):
                return None, None, {"skipped": "no person boxes in frames 100-129"}
            edited, t = fv.make_tamper(case, frames, ev, other)
        elif case.startswith("fade"):
            edited, t, extra = fade(frames, float(case[4:]))
        elif case == "paste":
            edited, t, extra = paste(frames, other)
        else:
            raise ValueError(case)
        truth["changed"] = t["changed"]
        clip = fv.encode(edited, work / f"{scene}_{split}_{case}.mp4", fv.FORGER)
    obs = fv.decode_all(clip)
    clip.unlink(missing_ok=True)
    return obs, truth, extra


def fade(frames, a):
    f = [x.copy() for x in frames]
    h, w = f[0].shape[:2]
    x1, y1, x2, y2 = fv.box_rect(w, h, 0.05)
    lum = []
    for k in EDIT:
        lum.append(float(cv2.cvtColor(f[k][y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).mean()))
        f[k][y1:y2, x1:x2] = np.round(f[k][y1:y2, x1:x2].astype(np.float32) * (1 - a)).astype(np.uint8)
    changed = [k for k in range(len(f)) if not np.array_equal(f[k], frames[k])]
    return f, {"changed": changed}, {"alpha": a, "box_mean_luma": round(float(np.mean(lum)), 2),
                                     "luma_change": round(a * float(np.mean(lum)), 2)}


def paste(frames, other, iters=3):
    f = [x.copy() for x in frames]
    h, w = f[0].shape[:2]
    x1, y1, x2, y2 = fv.box_rect(w, h, 0.05)
    mask = np.zeros((h, w), np.float32)
    mask[y1:y2, x1:x2] = 1.0
    frac = cv2.resize(mask, (ph.GRID, ph.GRID), interpolation=cv2.INTER_AREA)
    res, change = [], []
    for k in EDIT:
        src = cv2.resize(other[k], (w, h), interpolation=cv2.INTER_AREA)
        e = f[k].astype(np.float32)
        e[y1:y2, x1:x2] = src[y1:y2, x1:x2]
        target = ph.frame_signature(frames[k]).astype(np.float32)
        for _ in range(iters):
            cur = ph.frame_signature(np.clip(np.round(e), 0, 255).astype(np.uint8)).astype(np.float32)
            d = np.where(frac >= 0.01, (target - cur) / np.maximum(frac, 0.05), 0.0).astype(np.float32)
            D = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST)
            e[y1:y2, x1:x2] += D[y1:y2, x1:x2, None]
            e = np.clip(e, 0, 255)
        f[k] = np.round(e).astype(np.uint8)
        res.append(float(ph.compare(ph.frame_signature(frames[k]), ph.frame_signature(f[k]))[0].max()))
        g0 = cv2.cvtColor(frames[k][y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        g1 = cv2.cvtColor(f[k][y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        change.append(float(np.abs(g1 - g0).mean()))
    changed = [k for k in range(len(f)) if not np.array_equal(f[k], frames[k])]
    return f, {"changed": changed}, {"edit_residual_max": round(max(res), 2),
                                     "box_abs_luma_change": round(float(np.mean(change)), 2)}


# ── one case ─────────────────────────────────────────────────────────────
def run(work, ev, scene, split, case, frames, other, rec_sig, rec_hash, rule):
    t0 = time.perf_counter()
    obs, truth, extra = presented(work, ev, scene, split, case, frames, other)
    row = {"scene": scene, "split": split, "case": case, **extra}
    if obs is None:
        return row
    row["frames"], row["changed"] = len(obs), truth["changed"]
    if len(obs) != len(rec_sig):
        row["error"] = f"frame count {len(obs)} != {len(rec_sig)}"
        return row
    content = ea.content_report(rec_sig, [ph.frame_signature(f) for f in obs], rule)
    row["ours_flagged"] = fv.flagged(content)
    obs_hash = all_hashes(obs)
    row["dist"] = {m: max_dist(rec_hash[m], obs_hash[m]).astype(int).tolist() for m in BLOCKS}
    row["s"] = round(time.perf_counter() - t0, 2)
    return row


def stage(out, split, cases, rule):
    rows_path = out / f"rows_{split}.jsonl"
    done = {(r["scene"], r["case"]) for r in map(json.loads, rows_path.read_text().splitlines())} \
        if rows_path.exists() else set()
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    evs = {sc: fv.build_archive(FV_OUT, sc, split) for sc in fv.SCENES}
    with open(rows_path, "a") as fh:
        for i, sc in enumerate(fv.SCENES):
            todo = [c for c in cases if (sc, c) not in done]
            if not todo:
                continue
            ev = evs[sc]
            frames = fv.decode_all(ev / "archive.mp4")
            other = fv.decode_all(evs[fv.SCENES[(i + 1) % len(fv.SCENES)]] / "archive.mp4")
            rec_sig = [ph.decode(json.loads(l)["sig"]) for l in open(ev / "frames.jsonl")]
            rec_hash = all_hashes(source_frames(sc, split))
            for case in todo:
                row = run(work, ev, sc, split, case, frames, other, rec_sig, rec_hash, rule)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(f"[fb] {split} {sc} {case}: ours {len(row.get('ours_flagged', []))} flagged, "
                      + ", ".join(f"{m} max {max(d) if d else '-'}" for m, d in row.get("dist", {}).items())
                      + (f" {row.get('skipped', '')}" if row.get("skipped") else ""), flush=True)


# ── summary ──────────────────────────────────────────────────────────────
def flags(row, m, tau):
    if m == "ours":
        return set(row["ours_flagged"])
    return {k for k, d in enumerate(row["dist"][m]) if d > tau}


def summarise(out):
    dev = [json.loads(l) for l in (out / "rows_dev.jsonl").read_text().splitlines()]
    test = [json.loads(l) for l in (out / "rows_test.jsonl").read_text().splitlines()]
    worst = {m: max(max(r["dist"][m]) for r in dev if "dist" in r) for m in BLOCKS}
    taus = {"primary": {m: int(np.ceil(worst[m])) + 2 for m in BLOCKS},
            "no_margin": {m: int(worst[m]) for m in BLOCKS}}
    res = {"dev_worst_benign": worst, "tau": taus, "by_threshold": {}}
    for tname, tau in taus.items():
        R = {}
        for m in METHODS:
            t = tau.get(m)
            ben = [r for r in test if r["case"] in fv.BENIGN and "dist" in r]
            fa_frames = sum(len(flags(r, m, t)) for r in ben)
            n_frames = sum(r["frames"] for r in ben)
            fa_arch = sum(bool(flags(r, m, t)) for r in ben)
            sp = {}
            for case in SPATIAL + ["paste"]:
                rs = [r for r in test if r["case"] == case and "dist" in r]
                det = [bool(flags(r, m, t) & set(r["changed"])) for r in rs]
                rec = [len(flags(r, m, t) & set(r["changed"])) / len(r["changed"]) for r in rs if r["changed"]]
                sp[case] = {"archives": len(rs), "detected": int(sum(det)),
                            "frame_recall": round(float(np.mean(rec)), 3) if rec else None}
            fade = {}
            for sc in fv.SCENES:
                hits = [(float(r["case"][4:]), r) for r in test
                        if r["scene"] == sc and r["case"].startswith("fade") and "dist" in r]
                hits.sort(key=lambda x: x[0])
                a_star = next(((a, r) for a, r in hits if flags(r, m, t) & set(r["changed"])), None)
                fade[sc] = {"alpha_star": a_star[0] if a_star else None,
                            "luma_change": a_star[1]["luma_change"] if a_star else None}
            a_vals = [v["alpha_star"] for v in fade.values() if v["alpha_star"] is not None]
            l_vals = [v["luma_change"] for v in fade.values() if v["luma_change"] is not None]
            R[m] = {"tau": t, "benign_false_alarm_frames": fa_frames, "benign_frames": n_frames,
                    "benign_archives_with_false_alarm": fa_arch, "benign_archives": len(ben),
                    "spatial": sp, "fade": fade,
                    "fade_detected_scenes": len(a_vals),
                    "fade_alpha_star_median": float(np.median(a_vals)) if a_vals else None,
                    "fade_luma_change_median": float(np.median(l_vals)) if l_vals else None}
        res["by_threshold"][tname] = R
    pr = [r for r in test if r["case"] == "paste" and "edit_residual_max" in r]
    res["paste_edit"] = {"edit_residual_max": max(r["edit_residual_max"] for r in pr) if pr else None,
                         "box_abs_luma_change_mean": round(float(np.mean([r["box_abs_luma_change"]
                                                                          for r in pr])), 2) if pr else None}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--stage", choices=("dev", "test", "summary", "all"), default="all")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pre = out / "PREREGISTRATION.md"
    if not pre.exists():
        pre.write_text("# DCT-hash baselines and near-threshold edits: pre-registration\n\n"
                       f"Written {time.strftime('%Y-%m-%d %H:%M')} before any run. The protocol is the "
                       "docstring of `evaluation/forensics_baselines.py`:\n\n```\n" + __doc__ + "```\n")
    rule = json.loads((FV_OUT / "rule.json").read_text())
    if a.stage in ("dev", "all"):
        stage(out, "dev", list(fv.BENIGN), rule)
    if a.stage in ("test", "all"):
        stage(out, "test", list(fv.BENIGN) + SPATIAL + [f"fade{x}" for x in ALPHAS] + ["paste"], rule)
    if a.stage in ("summary", "all"):
        res = summarise(out)
        print("[fb] DEV worst benign distance:", res["dev_worst_benign"], "tau:", res["tau"])
        for tname, R in res["by_threshold"].items():
            print(f"[fb] threshold {tname}")
            for m, r in R.items():
                print(f"   {m:13s} tau {r['tau']} | benign FA frames {r['benign_false_alarm_frames']}/"
                      f"{r['benign_frames']} archives {r['benign_archives_with_false_alarm']}/"
                      f"{r['benign_archives']} | "
                      + " ".join(f"{c} {v['detected']}/{v['archives']}" for c, v in r["spatial"].items())
                      + f" | fade a* median {r['fade_alpha_star_median']} (luma {r['fade_luma_change_median']}),"
                        f" detected {r['fade_detected_scenes']}/8")
        print("[fb] paste edit:", res["paste_edit"])


if __name__ == "__main__":
    main()
