#!/usr/bin/env python3
"""
Forensic protocol v2 (task 4.8): the two-tier verifier (edge-node/
event_archive.verify_content: SHA-256 chain + perceptual signatures, task
4.7) on real video event archives, with benign transforms and tampering.

Phase 3 (phase3_forensics.py) tested the SHA-256 chain on a JPEG frame
folder; that evidence format no longer exists (2.17), and an exact hash
cannot tell a benign re-encode from tampering. Design fixed in
experiments/forensics_v2_20261207/PREREGISTRATION.md before any run.

Evidence: one EventArchive per G1 scene segment (8 scenes x DEV / TEST,
experiments/g1_calibration_20261117/segments), first 300 frames at 15 fps,
ROIs from the G1 YOLO caches, signatures recorded at capture.

Cases (a forger re-encodes after editing: x264 CRF 23 veryfast):
  benign  copy, remux (MKV stream copy), x264 CRF 23 / 30 / 35, x265 CRF 28,
          VP9, AV1 (SVT), MJPEG, half size + x264 CRF 28
  tamper  box5 (black box, 5 % of the frame, 15 frames), inpaint (persons
          removed, 30 frames), delete (15 frames), insert (15 copied frames),
          reorder (two 15-frame runs swapped), splice (15 frames from another
          scene), freeze (30 frames replaced by the previous frame),
          box sweep 0.25 / 0.5 / 1 / 2 % (15 frames), meta_frames (one
          frames.jsonl value), meta_event (one event.json value)
DEV: benign + box5 + box sweep -> threshold rule (see PREREGISTRATION.md).
TEST: everything, with the DEV rule.

Usage:
  python3 evaluation/forensics_v2.py --out experiments/forensics_v2_20261207 [--stage dev|test|all]
"""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(BASE))

import event_archive as ea  # noqa: E402
import perceptual_hash as ph  # noqa: E402

G1 = ROOT / "experiments" / "g1_calibration_20261117"
SCENES = ["highway", "pedestrians", "streetCorner", "ucf_fight", "ucf_normal15",
          "ucf_normal50", "day_person", "night"]
N_FRAMES, FPS = 300, 15
FORGER = ["-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
BENIGN = {
    "copy": None,
    "remux": "remux",
    "x264_crf23": ["-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p"],
    "x264_crf30": ["-c:v", "libx264", "-crf", "30", "-preset", "veryfast", "-pix_fmt", "yuv420p"],
    "x264_crf35": ["-c:v", "libx264", "-crf", "35", "-preset", "veryfast", "-pix_fmt", "yuv420p"],
    "x265_crf28": ["-c:v", "libx265", "-crf", "28", "-preset", "fast", "-pix_fmt", "yuv420p",
                   "-x265-params", "log-level=error"],
    "vp9": ["-c:v", "libvpx-vp9", "-crf", "35", "-b:v", "0", "-deadline", "realtime",
            "-cpu-used", "8", "-pix_fmt", "yuv420p"],
    "av1": ["-c:v", "libsvtav1", "-crf", "40", "-preset", "10", "-pix_fmt", "yuv420p"],
    "mjpeg": ["-c:v", "mjpeg", "-q:v", "5", "-pix_fmt", "yuvj420p"],
    "half_x264_crf28": ["-vf", "scale=trunc(iw/4)*2:trunc(ih/4)*2", "-c:v", "libx264",
                        "-crf", "28", "-preset", "veryfast", "-pix_fmt", "yuv420p"],
}
EXT = {"vp9": ".webm", "mjpeg": ".avi", "remux": ".mkv"}
SWEEP = [0.0025, 0.005, 0.01, 0.02]
K_GRID = [0.0, 0.25, 0.5, 1.0]
MARGIN = 2.0                      # luma levels above the worst DEV benign residual
PRIO = {2: "high", 1: "medium", 0: "low"}


# ── evidence ─────────────────────────────────────────────────────────────
def build_archive(out, scene, split):
    ev = out / "archives" / split / f"event_{scene}_{split}"
    if (ev / "manifest.json").exists():
        return ev
    if ev.exists():
        shutil.rmtree(ev)
    cap = cv2.VideoCapture(str(G1 / "segments" / f"{scene}__{split}.mp4"))
    cache = json.loads((G1 / "caches" / f"{scene}__{split}.json").read_text())
    frames = []
    while len(frames) < N_FRAMES:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    h, w = frames[0].shape[:2]
    arc = ea.EventArchive(str(ev), {"event_id": ev.name, "camera_id": scene,
                                    "onset_frame_id": len(frames) // 2},
                          fps=FPS, size=(w, h))
    for k, f in enumerate(frames):
        rois = [{"bbox": b["bbox"], "priority": b.get("priority", "low")}
                for b in cache[k]["boxes"]] if k < len(cache) else []
        arc.add(f, {"frame_id": k, "t": round(k / FPS, 4), "rois": rois, "risk": 0.0},
                "pre" if k < len(frames) // 2 else "post")
    arc.close()
    arc.join()
    ok, rep = ea.verify_archive(str(ev))
    if not ok:
        raise RuntimeError(f"archive {ev} does not verify: {rep}")
    return ev


def decode_all(path):
    """Same decoder as the verifier (ffmpeg pipe), copies writable."""
    return [f.copy() for f in ea.decode_frames(path)]


def encode(frames, path, args):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", str(FPS), "-i", "-", "-an", *args, str(path)],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"encode failed: {path}")
    return path


# ── cases ────────────────────────────────────────────────────────────────
def person_boxes(ev, k):
    line = json.loads(open(ev / "frames.jsonl").read().splitlines()[k])
    return [r["bbox"] for r in line["rois"] if r.get("priority") == "high"]


def box_rect(w, h, frac):
    bw, bh = max(2, int(round(w * math.sqrt(frac)))), max(2, int(round(h * math.sqrt(frac))))
    x0, y0 = (w - bw) // 2, (h - bh) // 2
    return x0, y0, x0 + bw, y0 + bh


def make_tamper(case, frames, ev, other):
    """-> (edited frames, truth). truth: changed (archive frame indices whose
    pixels changed), deleted / inserted ranges, edit rects (pixels) per frame."""
    f = [x.copy() for x in frames]
    n = len(f)
    h, w = f[0].shape[:2]
    t = {"changed": [], "deleted": [], "inserted": [], "rects": {}}
    if case.startswith("box"):
        frac = 0.05 if case == "box5" else float(case[3:])
        x1, y1, x2, y2 = box_rect(w, h, frac)
        for k in range(100, 115):
            f[k][y1:y2, x1:x2] = 0
            t["rects"][k] = [x1, y1, x2, y2]
    elif case == "inpaint":
        for k in range(100, 130):
            m = np.zeros((h, w), np.uint8)
            for x1, y1, x2, y2 in person_boxes(ev, k):
                m[max(0, y1 - 4):min(h, y2 + 4), max(0, x1 - 4):min(w, x2 + 4)] = 255
            if m.any():
                f[k] = cv2.inpaint(f[k], m, 5, cv2.INPAINT_TELEA)
                ys, xs = np.nonzero(m)
                t["rects"][k] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    elif case == "delete":
        f = f[:150] + f[165:]
        t["deleted"] = [[150, 164]]
    elif case == "insert":
        f = f[:150] + [x.copy() for x in frames[0:15]] + f[150:]
        t["inserted"] = [[150, 164]]
    elif case == "reorder":
        f[60:75], f[200:215] = [x.copy() for x in frames[200:215]], [x.copy() for x in frames[60:75]]
    elif case == "splice":
        src = [cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA) for x in other[150:165]]
        f[150:165] = src
    elif case == "freeze":
        f[150:180] = [frames[149].copy() for _ in range(30)]
    if not (t["deleted"] or t["inserted"]):
        t["changed"] = [k for k in range(n) if not np.array_equal(f[k], frames[k])]
    return f, t


def flagged(content):
    return sorted({a["k"] for a in content.get("altered", [])}
                  | {a["k"] for a in content.get("globally_adjusted", [])})


def localisation(content, truth, w, h):
    """Frame-level precision / recall of altered frames vs the frames whose
    pixels changed; for edits with a rectangle, the share of flagged frames
    whose flagged cells touch it."""
    fl, ch = set(flagged(content)), set(truth["changed"])
    prec = len(fl & ch) / len(fl) if fl else None
    rec = len(fl & ch) / len(ch) if ch else None
    hit = []
    for a in content.get("altered", []):
        r = truth["rects"].get(a["k"])
        if r is None:
            continue
        cx1, cy1, cx2, cy2 = a["bbox_cells"]
        gx, gy = w / ph.GRID, h / ph.GRID
        hit.append(not (cx2 * gx + gx <= r[0] or cx1 * gx >= r[2] or
                        cy2 * gy + gy <= r[1] or cy1 * gy >= r[3]))
    return prec, rec, (sum(hit) / len(hit) if hit else None)


def run_case(out, ev, scene, split, case, rule, frames, other):
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    truth = {"changed": [], "deleted": [], "inserted": [], "rects": {}}
    overrides, clip, kind = {}, None, "benign" if case in BENIGN else "tamper"
    tmp = []
    if case == "copy":
        pass
    elif case == "remux":
        clip = work / f"{scene}_{split}_remux.mkv"
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(ev / "archive.mp4"), "-c", "copy", str(clip)], check=True)
    elif case in BENIGN:
        clip = encode(frames, work / f"{scene}_{split}_{case}{EXT.get(case, '.mp4')}", BENIGN[case])
    elif case == "meta_frames":
        lines = open(ev / "frames.jsonl").read().splitlines()
        x = json.loads(lines[120])
        x["risk"] = 0.99
        lines[120] = json.dumps(x)
        p = work / f"{scene}_{split}_frames.jsonl"
        p.write_text("\n".join(lines) + "\n")
        overrides["frames.jsonl"] = str(p)
    elif case == "meta_event":
        e = json.loads((ev / "event.json").read_text())
        e["camera_id"] = e["camera_id"] + "_other"
        p = work / f"{scene}_{split}_event.json"
        p.write_text(json.dumps(e, indent=1))
        overrides["event.json"] = str(p)
    else:
        if case == "inpaint" and not any(person_boxes(ev, k) for k in range(100, 130)):
            return {"scene": scene, "split": split, "case": case, "kind": kind,
                    "skipped": "no person boxes in frames 100-129"}
        edited, truth = make_tamper(case, frames, ev, other)
        # how visible the edit itself is (before the forger's re-encode)
        truth["edit_residual"] = max((ph.compare(ph.frame_signature(frames[k]),
                                                 ph.frame_signature(edited[k]))[0].max()
                                      for k in truth["changed"]), default=None)
        clip = encode(edited, work / f"{scene}_{split}_{case}.mp4", FORGER)
    if clip:
        tmp.append(clip)
    t0 = time.perf_counter()
    r = ea.verify_content(str(ev), clip=str(clip) if clip else None, overrides=overrides,
                          rule=rule, always_content=True)
    dt = time.perf_counter() - t0
    for p in tmp + [Path(v) for v in overrides.values()]:
        Path(p).unlink(missing_ok=True)
    c = r.get("content", {})
    expected = "exact" if case == "copy" else ("content_intact" if kind == "benign" else "tampered")
    prec, rec, loc = localisation(c, truth, w, h) if c else (None, None, None)
    row = {"scene": scene, "split": split, "case": case, "kind": kind,
           "expected": expected, "verdict": r["verdict"], "correct": r["verdict"] == expected,
           "exact_tier": "pass" if all(s == "ok" for s in r["exact"]["files"].values()) else "fail",
           "files": r["exact"]["files"], "recorded": c.get("recorded"), "observed": c.get("observed"),
           "flagged_frames": flagged(c), "deleted": c.get("deleted"), "inserted": c.get("inserted"),
           "max_residual": c.get("max_residual"), "true_changed": truth["changed"],
           "true_deleted": truth["deleted"], "true_inserted": truth["inserted"],
           "frame_precision": prec, "frame_recall": rec, "rect_hit": loc,
           "edit_residual": None if truth.get("edit_residual") is None
           else round(float(truth["edit_residual"]), 1),
           # deletions / insertions always change the frame count; other edits
           # are perceptible when they move a cell by more than the threshold
           "perceptible": bool(kind == "tamper" and (bool(truth["deleted"] or truth["inserted"])
                                                     or case.startswith("meta")
                                                     or (truth.get("edit_residual") or 0) > rule["tau"])),
           "verify_s": round(dt, 2)}
    return row


# ── DEV calibration ──────────────────────────────────────────────────────
def residual_stats(ev, clip_frames, rule):
    """Per matched frame: max residual and max (residual - k*grad) per k."""
    lines = [json.loads(l) for l in open(ev / "frames.jsonl")]
    rec = [ph.decode(l["sig"]) for l in lines]
    obs = [ph.frame_signature(f) for f in clip_frames]
    pairs, _, _ = ea.align_signatures(rec, obs, rule)
    out = []
    for i, j in pairs:
        res, gain, off = ph.compare(rec[i], obs[j])
        grad = ph.cell_gradient(rec[i])
        out.append({"k": i, "gain": gain, "offset": off,
                    "excess": {str(kg): float((res - kg * grad).max()) for kg in K_GRID}})
    return out


def calibrate(out, rule0):
    rows, bstats, tstats = [], [], []
    # per-scene stats are cached, so a power-off only repeats the scene it hit
    cache_path = out / "calib_stats.jsonl"
    cached = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            c = json.loads(line)
            cached[c["scene"]] = c
    for sc in SCENES:
        if sc in cached:
            bstats += cached[sc]["bstats"]
            tstats += cached[sc]["tstats"]
            continue
        nb, nt = len(bstats), len(tstats)
        ev = build_archive(out, sc, "dev")
        frames = decode_all(ev / "archive.mp4")
        for case, args in BENIGN.items():
            if case in ("copy", "remux"):
                dec = frames                     # bit-identical frames
            else:
                clip = encode(frames, out / "work" / f"cal_{sc}_{case}{EXT.get(case, '.mp4')}", args)
                dec = decode_all(clip)
                Path(clip).unlink()
            st = residual_stats(ev, dec, rule0)
            bstats += [dict(s, scene=sc, case=case) for s in st]
        for case in ["box5"] + [f"box{a}" for a in SWEEP]:
            edited, truth = make_tamper(case, frames, ev, None)
            clip = encode(edited, out / "work" / f"cal_{sc}_{case}.mp4", FORGER)
            dec = decode_all(clip)
            Path(clip).unlink()
            st = residual_stats(ev, dec, rule0)
            tstats += [dict(s, scene=sc, case=case, changed=s["k"] in set(truth["changed"]))
                       for s in st]
        with open(cache_path, "a") as fh:
            fh.write(json.dumps({"scene": sc, "bstats": bstats[nb:], "tstats": tstats[nt:]}) + "\n")
        print(f"[cal] {sc}: benign worst residual "
              f"{max(s['excess']['0.0'] for s in bstats if s['scene'] == sc):.1f}", flush=True)
    cands = []
    for kg in K_GRID:
        worst = max(s["excess"][str(kg)] for s in bstats)
        tau = math.ceil(worst) + MARGIN
        ch = [s for s in tstats if s["changed"]]
        det = sum(s["excess"][str(kg)] > tau for s in ch) / max(1, len(ch))
        cands.append({"k_grad": kg, "tau": tau, "dev_benign_worst": round(worst, 2),
                      "dev_spatial_recall": round(det, 4)})
    best = max(cands, key=lambda c: (c["dev_spatial_recall"], -c["k_grad"]))
    gains = [s["gain"] for s in bstats]
    offs = [s["offset"] for s in bstats]
    cal = {"candidates": cands, "chosen": best,
           "dev_benign_frames": len(bstats), "dev_spatial_changed_frames":
               sum(s["changed"] for s in tstats),
           "dev_benign_gain_range": [round(min(gains), 3), round(max(gains), 3)],
           "dev_benign_offset_range": [round(min(offs), 2), round(max(offs), 2)],
           "per_case_worst": {c: round(max(s["excess"]["0.0"] for s in bstats if s["case"] == c), 2)
                              for c in BENIGN}}
    (out / "calibration.json").write_text(json.dumps(cal, indent=1))
    rule = dict(rule0, tau=best["tau"], k_grad=best["k_grad"])
    (out / "rule.json").write_text(json.dumps(rule, indent=1))
    print(f"[cal] rule: {rule}", flush=True)
    return rule


def _plain(o):
    """numpy scalars / arrays -> plain JSON values."""
    return o.item() if hasattr(o, "item") and np.ndim(o) == 0 else (
        o.tolist() if hasattr(o, "tolist") else str(o))


# ── TEST ─────────────────────────────────────────────────────────────────
def test_stage(out, rule):
    cases = list(BENIGN) + ["box5", "inpaint", "delete", "insert", "reorder", "splice",
                            "freeze"] + [f"box{a}" for a in SWEEP] + ["meta_frames", "meta_event"]
    rows_path = out / "cases_test.jsonl"
    done = {(r["scene"], r["case"]) for r in map(json.loads, rows_path.read_text().splitlines())} \
        if rows_path.exists() else set()
    evs = {sc: build_archive(out, sc, "test") for sc in SCENES}
    with open(rows_path, "a") as fh:
        for i, sc in enumerate(SCENES):
            frames = decode_all(evs[sc] / "archive.mp4")
            other = decode_all(evs[SCENES[(i + 1) % len(SCENES)]] / "archive.mp4")
            for case in cases:
                if (sc, case) in done:
                    continue
                row = run_case(out, evs[sc], sc, "test", case, rule, frames, other)
                fh.write(json.dumps(row, default=_plain) + "\n")
                fh.flush()
                print(f"[test] {sc} {case}: {row.get('verdict', row.get('skipped'))}"
                      f" (expected {row.get('expected')})", flush=True)


def summarise(out):
    rows = [json.loads(l) for l in (out / "cases_test.jsonl").read_text().splitlines()]
    rows = [r for r in rows if "skipped" not in r]
    with open(out / "cases_test.csv", "w", newline="") as fh:
        keys = list(rows[0])
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        b = by.setdefault(r["case"], {"n": 0, "correct": 0, "exact_tier_fail": 0,
                                      "prec": [], "rec": [], "hit": [], "max_res": []})
        b["n"] += 1
        b["correct"] += r["correct"]
        b["exact_tier_fail"] += r["exact_tier"] == "fail"
        for k, key in (("prec", "frame_precision"), ("rec", "frame_recall"), ("hit", "rect_hit")):
            if r[key] is not None:
                b[k].append(r[key])
        if r["max_residual"] is not None:
            b["max_res"].append(r["max_residual"])
    summ = {c: {"archives": b["n"], "verdict_correct": b["correct"],
                "exact_tier_fail": b["exact_tier_fail"],
                "frame_precision_mean": round(float(np.mean(b["prec"])), 3) if b["prec"] else None,
                "frame_recall_mean": round(float(np.mean(b["rec"])), 3) if b["rec"] else None,
                "rect_hit_mean": round(float(np.mean(b["hit"])), 3) if b["hit"] else None,
                "max_residual_max": round(max(b["max_res"]), 1) if b["max_res"] else None}
            for c, b in by.items()}
    benign = [r for r in rows if r["kind"] == "benign"]
    summ["_totals"] = {
        "benign_archives": len(benign), "benign_correct": sum(r["correct"] for r in benign),
        "benign_false_alarm_frames": sum(len(r["flagged_frames"]) for r in benign),
        "benign_frames": sum(r["recorded"] or 0 for r in benign),
        "tamper_archives": len(rows) - len(benign),
        "tamper_correct": sum(r["correct"] for r in rows if r["kind"] == "tamper"),
        "tamper_perceptible": sum(r["perceptible"] for r in rows if r["kind"] == "tamper"),
        "tamper_perceptible_detected": sum(r["correct"] for r in rows
                                           if r["kind"] == "tamper" and r["perceptible"]),
        "tamper_imperceptible_flagged": sum(r["correct"] for r in rows
                                            if r["kind"] == "tamper" and not r["perceptible"]),
        "exact_tier_fail_all_but_copy": all(r["exact_tier"] == "fail" for r in rows
                                            if r["case"] != "copy")}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ["_totals"], indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--stage", choices=["dev", "test", "all"], default="all")
    a = p.parse_args()
    out = Path(a.out)
    (out / "work").mkdir(parents=True, exist_ok=True)
    rule0 = dict(ea.CONTENT_RULE)
    if a.stage in ("dev", "all"):
        rule = calibrate(out, rule0)
    else:
        rule = json.loads((out / "rule.json").read_text())
    if a.stage in ("test", "all"):
        test_stage(out, rule)
        summarise(out)
    shutil.rmtree(out / "work", ignore_errors=True)


if __name__ == "__main__":
    main()
