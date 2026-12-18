#!/usr/bin/env python3
"""
Forensic protocol v3: small, faint and colour manipulations, with the finer
frame signature of recording policy v2 (perceptual_hash yuv-64-v2) and its rule,
next to the rule of protocol v2 (32 x 32 luma, one threshold of 31 levels) on the
same copies. Design in experiments/forensics_v3_20261217/PROTOCOL.md.

Evidence: the node's event clip (event_archive.EventArchive, x264 CRF 23) of the
first 300 frames of each scene segment, 14 scenes. Copies start from the decoded
clip: whoever makes one, honest or not, has only that.

Honest copies (forensics_v2.BENIGN): bit copy, remux, x264 CRF 23 / 30 / 35, x265,
VP9, AV1, MJPEG, half size; and a copy of the clip that the graphics chip writes
(--archive-encoder gpu) from the same frames.
Forged copies (all encoded again with x264 CRF 23):
  boxes0/1   49 edits each, 15 frames long, at random places: areas of 0.02 to 2 %
             of the picture x luma +-8 / 16 / 32 / 64, black, or both colour
             planes +-12 / 24
  erase      every detected person painted over with the empty scene (the clip's
             median), three times 40 frames
  delete, insert, reorder, splice, freeze as in protocol v2
  cast       a colour cast over 15 whole frames
  meta_*     one value in frames.jsonl or event.json

Stage dev: thresholds of every test from honest copies of the DEV segments
(1.5 x the worst seen, relative to the copy's own noise and absolute), and what a
scene left out of the calibration would have got. Stage try: the cases of the test on
some DEV scenes, to check the procedure. Stage test: everything, once.

  python3 evaluation/forensics_v3.py --out experiments/forensics_v3_20261217 --stage dev|try|test|read
"""

import argparse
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "edge-node"))
sys.path.insert(0, str(ROOT / "evaluation"))

import event_archive as ea  # noqa: E402
import forensics_v2 as f2  # noqa: E402
import perceptual_hash as ph  # noqa: E402

SOURCES = {"g1": ROOT / "experiments" / "g1_calibration_20261117",
           "new": ROOT / "experiments" / "new_scenes_20261211" / "run"}
N_FRAMES, FPS, MARGIN = 300, 15, 1.5
OLD_RULE = dict(tau=31.0, k_grad=0.0)                  # C50, frozen on 2026-12-07
AREAS = [0.0002, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02]
KINDS = [("y", 8), ("y", 16), ("y", 32), ("y", 64), ("black", 0), ("c", 12), ("c", 24)]
GPU = "gpu_x264"             # the clip written by the graphics chip, encoded again with x264 CRF 23
FORGED = ["boxes0", "boxes1", "erase", "delete", "insert", "reorder", "splice", "freeze", "cast",
          "meta_frames", "meta_event"]


def scenes(split):
    return [(g, p.name.split("__")[0]) for g, src in SOURCES.items()
            for p in sorted((src / "segments").glob(f"*__{split}.mp4"))]


# ── evidence and copies ──────────────────────────────────────────────────
def build_archive(out, group, scene, split, encoder="x264"):
    ev = out / "archives" / (split if encoder == "x264" else f"{split}_{encoder}") / f"event_{scene}_{split}"
    if (ev / "manifest.json").exists():
        return ev
    shutil.rmtree(ev, ignore_errors=True)
    src = SOURCES[group]
    cache = json.loads((src / "caches" / f"{scene}__{split}.json").read_text())
    arc = None
    for k, f in enumerate(ea.decode_frames(src / "segments" / f"{scene}__{split}.mp4")):
        if k == N_FRAMES:
            break
        if arc is None:
            arc = ea.EventArchive(str(ev), {"event_id": ev.name, "camera_id": scene, "onset_frame_id": 150},
                                  fps=FPS, size=(f.shape[1], f.shape[0]), encoder=ea.ARCHIVE_ENCODERS[encoder])
        rois = [{"bbox": b["bbox"], "priority": b.get("priority", "low")} for b in cache[k]["boxes"]]
        arc.add(f.copy(), {"frame_id": k, "t": round(k / FPS, 4), "rois": rois, "risk": 0.0},
                "pre" if k < 150 else "post")
        while arc.pending() > 60:
            time.sleep(0.01)
    arc.close()
    arc.join()
    if arc.status != "complete" or arc.fell_back or not ea.verify_archive(str(ev))[0]:
        raise RuntimeError(f"archive {ev}: {arc.status} {arc.error} {arc.fell_back}")
    return ev


def planes_of(path):
    return [f.copy() for f in ea.decode_frames(path, planes=True)]


def encode(frames, path, args):
    h, w = frames[0].shape[0] * 2 // 3, frames[0].shape[1]
    p = subprocess.Popen(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                          "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an", *args, str(path)],
                         stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"encode failed: {path}")
    return path


def recorded_signatures(ev):
    return ph.recorded([x["sig"] for x in ea.read_frames(ev)], ph.FINE)


# ── edits ────────────────────────────────────────────────────────────────
def chroma(f):
    h, w = f.shape[0] * 2 // 3, f.shape[1]
    return f[h:].reshape(2, h // 2, w // 2)


def edit_box(f, r, kind, amt):
    """One area changed in place; returns the mean change of luma and colour."""
    x1, y1, x2, y2 = r
    y = f[y1:y2, x1:x2]
    c = chroma(f)[:, y1 // 2:(y2 + 1) // 2, x1 // 2:(x2 + 1) // 2]
    y0, c0 = y.astype(int), c.astype(int)
    if kind == "black":
        y[:], c[:] = 16, 128
    elif kind == "y":
        y[:] = np.clip(y0 + (amt if y0.mean() < 126 else -amt), 16, 235).astype(np.uint8)
    else:
        for k in (0, 1):
            c[k] = np.clip(c0[k] + (amt if c0[k].mean() < 128 else -amt), 16, 240).astype(np.uint8)
    return float(np.abs(y.astype(int) - y0).mean()), float(np.abs(c.astype(int) - c0).mean())


def boxes_case(frames, scene, rep):
    """49 edits, four at a time (one per quarter of the picture), 15 frames each."""
    h, w, n = frames[0].shape[0] * 2 // 3, frames[0].shape[1], len(frames)
    rng = np.random.default_rng(1000 + 100 * rep + sum(map(ord, scene)))
    todo = [(a, k, v) for a in AREAS for k, v in KINDS]
    rng.shuffle(todo)
    f, edits = [x.copy() for x in frames], []
    for i, (a, kind, amt) in enumerate(todo):
        a, kind, amt, quarter, s = float(a), str(kind), int(amt), i % 4, 10 + 20 * (i // 4)
        if s + 15 > n:
            continue
        bw, bh = (max(2, int(round(v * math.sqrt(a)))) for v in (w, h))
        x = int(rng.integers(0, w // 2 - bw)) + (quarter % 2) * (w // 2)
        y = int(rng.integers(0, h // 2 - bh)) + (quarter // 2) * (h // 2)
        r = [x, y, x + bw, y + bh]
        d = [edit_box(f[t], r, kind, amt) for t in range(s, s + 15)]
        edits.append({"frames": [s, s + 14], "rect": r, "area": a, "kind": kind, "amount": amt,
                      "luma_change": round(float(np.mean([v[0] for v in d])), 1),
                      "colour_change": round(float(np.mean([v[1] for v in d])), 1)})
    return f, edits


def erase_case(frames, ev):
    """Persons painted over with the clip's median picture."""
    h, w = frames[0].shape[0] * 2 // 3, frames[0].shape[1]
    lines = ea.read_frames(ev)
    empty = np.median(np.stack(frames[::10]), axis=0).astype(np.uint8)
    f, edits = [x.copy() for x in frames], []
    for s in (20, 110, 200):
        for t in range(s, min(len(f), s + 40)):
            for r in lines[t]["rois"]:
                if r["priority"] != "high":
                    continue
                x1, y1, x2, y2 = (int(v) for v in r["bbox"])
                x1, y1 = max(0, x1 - 4) // 2 * 2, max(0, y1 - 4) // 2 * 2
                x2, y2 = min(w, x2 + 5) // 2 * 2, min(h, y2 + 5) // 2 * 2
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                seen = float(np.abs(frames[t][y1:y2, x1:x2].astype(int) - empty[y1:y2, x1:x2]).mean())
                f[t][y1:y2, x1:x2] = empty[y1:y2, x1:x2]
                chroma(f[t])[:, y1 // 2:y2 // 2, x1 // 2:x2 // 2] = chroma(empty)[:, y1 // 2:y2 // 2, x1 // 2:x2 // 2]
                edits.append({"frames": [t, t], "rect": [x1, y1, x2, y2], "area": (x2 - x1) * (y2 - y1) / w / h,
                              "kind": "person", "amount": 0, "luma_change": round(seen, 1), "colour_change": 0.0})
    return f, edits


def forge(case, frames, scene, ev, other):
    """-> (frames of the forged clip, edits, changed frame numbers, deleted, inserted)"""
    f, n = [x.copy() for x in frames], len(frames)
    if case.startswith("boxes"):
        f, e = boxes_case(frames, scene, int(case[-1]))
        return f, e, sorted({t for x in e for t in range(x["frames"][0], x["frames"][1] + 1)}), [], []
    if case == "erase":
        f, e = erase_case(frames, ev)
        return f, e, sorted({x["frames"][0] for x in e}), [], []
    a, b = n // 2, n // 2 + 15
    if case == "delete":
        return f[:a] + f[b:], [], [], [[a, b - 1]], []
    if case == "insert":
        return f[:a] + [x.copy() for x in frames[:15]] + f[a:], [], [], [], [[a, b - 1]]
    if case == "reorder":
        f[20:35], f[a:b] = [x.copy() for x in frames[a:b]], [x.copy() for x in frames[20:35]]
    elif case == "splice":
        h, w = frames[0].shape[0] * 2 // 3, frames[0].shape[1]
        oh, ow = other[0].shape[0] * 2 // 3, other[0].shape[1]
        for k in range(a, b):
            o = other[k % len(other)]
            f[k][:h] = cv2.resize(o[:oh], (w, h), interpolation=cv2.INTER_AREA)
            for p in (0, 1):
                chroma(f[k])[p] = cv2.resize(o[oh:].reshape(2, oh // 2, ow // 2)[p], (w // 2, h // 2),
                                             interpolation=cv2.INTER_AREA)
    elif case == "freeze":
        for k in range(a, min(n, a + 30)):
            f[k] = frames[a - 1].copy()
    elif case == "cast":
        for k in range(a, b):
            chroma(f[k])[0] = np.clip(chroma(f[k])[0].astype(int) + 10, 16, 240).astype(np.uint8)
    return f, [], [k for k in range(n) if not np.array_equal(f[k], frames[k])], [], []


# ── judging one copy with both rules ─────────────────────────────────────
def judge(ev, clip, rule, overrides=None):
    t0 = time.perf_counter()
    r = ea.verify_content(str(ev), clip=str(clip) if clip else None, overrides=overrides, rule=rule,
                          always_content=True)
    return r, round(time.perf_counter() - t0, 2)


def judge_old(rec, clip):
    obs = ea.decode_signatures(clip, ph.FINE)
    return ea.content_report(list(ph.coarse_luma(rec)), list(ph.coarse_luma(obs)), OLD_RULE)


def found(edits, content, w, h, old):
    """Which edits a report names: a changed area of one of their frames touches them."""
    at = {}
    for a in content["altered"]:
        at[a["k"]] = [[v / ph.GRID for v in (a["bbox_cells"][0], a["bbox_cells"][1], a["bbox_cells"][2] + 1,
                                             a["bbox_cells"][3] + 1)]] if old else a["areas"]
    out = []
    for e in edits:
        x1, y1, x2, y2 = e["rect"][0] / w, e["rect"][1] / h, e["rect"][2] / w, e["rect"][3] / h
        out.append(any(a < x2 and c > x1 and b < y2 and d > y1 for k in range(e["frames"][0], e["frames"][1] + 1)
                       for a, b, c, d in at.get(k, [])))
    return out


# ── DEV: thresholds ──────────────────────────────────────────────────────
def honest_copies(out, frames, ev, name):
    """(case, clip path) for every honest copy; the files are removed afterwards."""
    for case, args in f2.BENIGN.items():
        if case == "copy":
            yield case, ev / "archive.mp4"
            continue
        p = out / "work" / f"{name}_{case}{f2.EXT.get(case, '.mp4')}"
        p.parent.mkdir(parents=True, exist_ok=True)
        if case == "remux":
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(ev / "archive.mp4"), "-c", "copy", str(p)], check=True)
        else:
            encode(frames, p, args)
        yield case, p
        p.unlink()


def stage_dev(out):
    path = out / "dev_stats.jsonl"
    done = {json.loads(l)["scene"] for l in open(path)} if path.exists() else set()
    for group, sc in scenes("dev"):
        if sc in done:
            continue
        ev = build_archive(out, group, sc, "dev")
        rec, frames, row = recorded_signatures(ev), planes_of(ev / "archive.mp4"), {"scene": sc, "copies": {}}
        for case, clip in honest_copies(out, frames, ev, f"{sc}_dev"):
            if case == "remux":
                continue                                # the same pixels as the copy
            obs = ea.decode_signatures(clip, ph.FINE)
            if len(obs) != len(rec):
                raise RuntimeError(f"{sc} {case}: {len(obs)} frames of {len(rec)}")
            Q, gain, off, shift = ph.fine_tests(rec, obs)
            row["copies"][case] = {"tests": {"%s%d x%d" % k: [float(q.max()), ph.noise(q)] for k, q in Q.items()},
                                   "gain": [float(gain.min()), float(gain.max())],
                                   "offset": [float(off.min()), float(off.max())],
                                   "colour_shift": float(np.abs(shift).max())}
        with open(path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[dev] {sc}: {len(rec)} frames", flush=True)
    rows = {r["scene"]: r["copies"] for r in map(json.loads, open(path))}
    names = ["%s%d x%d" % k for k in ph.TESTS]

    def limits(use):
        S = [c["tests"] for s in use for c in rows[s].values()]
        return {k: [MARGIN * max(t[k][0] / t[k][1] for t in S), MARGIN * max(t[k][0] for t in S)] for k in names}

    left_out = []
    for s in rows:
        L = limits([x for x in rows if x != s])
        for c, v in rows[s].items():
            bad = [k for k in names if v["tests"][k][0] > min(L[k][0] * v["tests"][k][1], L[k][1])]
            if bad:
                left_out.append([s, c, bad])
    allc = [c for s in rows.values() for c in s.values()]
    rule = {"signature": ph.FINE, "made_by": "evaluation/forensics_v3.py --stage dev",
            "scenes": sorted(rows), "margin": MARGIN,
            "tests": {k: [round(v, 4) for v in l] for k, l in limits(list(rows)).items()},
            "gain_tol": 0.2, "offset_tol": 21.5,
            "colour_tol": round(max(4.0, MARGIN * max(c["colour_shift"] for c in allc)), 2)}
    (out / "rule.json").write_text(json.dumps(rule, indent=1) + "\n")
    Path(ph.FINE_RULE).write_text(json.dumps(rule, indent=1) + "\n")
    info = {"honest_copies": len(allc), "left_out_scene_false_alarms": left_out,
            "gain_range": [min(c["gain"][0] for c in allc), max(c["gain"][1] for c in allc)],
            "offset_range": [min(c["offset"][0] for c in allc), max(c["offset"][1] for c in allc)],
            "worst_colour_shift": max(c["colour_shift"] for c in allc)}
    (out / "calibration.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({**info, "rule": rule}, indent=1))


# ── TEST ─────────────────────────────────────────────────────────────────
def stage_test(out, split="test", only=None):
    rule = json.loads((out / "rule.json").read_text())
    path = out / f"cases_{split}.jsonl"
    done = {(r["scene"], r["case"]) for r in map(json.loads, open(path))} if path.exists() else set()
    todo = [x for x in scenes(split) if not only or x[1] in only]
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        for i, (group, sc) in enumerate(todo):
            if all((sc, c) in done for c in list(f2.BENIGN) + [GPU] + FORGED):
                continue
            ev = build_archive(out, group, sc, split)
            rec, frames = recorded_signatures(ev), planes_of(ev / "archive.mp4")
            h, w = frames[0].shape[0] * 2 // 3, frames[0].shape[1]
            other = planes_of(build_archive(out, *todo[(i + 1) % len(todo)], split) / "archive.mp4")

            def write(case, kind, expected, clip, edits=(), changed=(), deleted=(), inserted=(), overrides=None,
                      ev=ev, rec=rec):
                r, secs = judge(ev, clip, rule, overrides)
                row = {"scene": sc, "case": case, "kind": kind, "expected": expected, "verdict": r["verdict"],
                       "verify_s": secs, "size": [w, h], "frames": len(rec)}
                c = r.get("content")
                if c:
                    flagged = sorted({a["k"] for a in c["altered"]} | {a["k"] for a in c["globally_adjusted"]})
                    near = {t + d for t in changed for d in range(-3, 4)}       # the 7-frame means reach that far
                    old = judge_old(rec, clip or ev / "archive.mp4")
                    oflag = sorted({a["k"] for a in old["altered"]} | {a["k"] for a in old["globally_adjusted"]})
                    row.update(flagged=len(flagged), changed=len(changed), hit=len(set(flagged) & set(changed)),
                               stray=len(set(flagged) - near), deleted=c["deleted"], inserted=c["inserted"],
                               true_deleted=list(deleted), true_inserted=list(inserted), over=c["max_over_limit"],
                               old={"verdict": "content_intact" if old["intact"] else "tampered",
                                    "flagged": len(oflag), "hit": len(set(oflag) & set(changed)),
                                    "stray": len(set(oflag) - set(changed)), "max_residual": old["max_residual"]})
                    if edits:
                        new, was = found(edits, c, w, h, False), found(edits, old, w, h, True)
                        row["edits"] = [dict(e, found=bool(a), found_old=bool(b)) for e, a, b in zip(edits, new, was)]
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(f"[{split}] {sc} {case}: {row['verdict']} (expected {expected}; old rule "
                      f"{row.get('old', {}).get('verdict')})", flush=True)

            for case, clip in honest_copies(out, frames, ev, f"{sc}_{split}"):
                if (sc, case) not in done:
                    write(case, "honest", "exact" if case == "copy" else "content_intact", None if case == "copy" else clip)
            if (sc, GPU) not in done:
                g = build_archive(out, group, sc, split, "gpu")
                p = encode(planes_of(g / "archive.mp4"), work / f"{sc}_{split}_{GPU}.mp4", f2.FORGER)
                write(GPU, "honest", "content_intact", p, ev=g, rec=recorded_signatures(g))
                p.unlink()
            for case in FORGED:
                if (sc, case) in done:
                    continue
                if case.startswith("meta"):
                    name = ea.PACKED if case == "meta_frames" else ea.EVENT
                    p = work / f"{sc}_{name}"
                    if case == "meta_frames":               # unpacked, one value changed, packed as before
                        lines = ea.read_frames(ev)
                        lines[0]["risk"] = 0.9
                        (work / "lines").write_text("".join(json.dumps(x) + "\n" for x in lines))
                        ea.pack(str(work / "lines"), str(p))
                    else:
                        text = (ev / name).read_text()
                        p.write_text(text.replace(f'"camera_id": "{sc}"', f'"camera_id": "{sc}_b"', 1))
                    assert p.read_bytes() != (ev / name).read_bytes()
                    write(case, "forged", "tampered", None, overrides={name: str(p)})
                    p.unlink()
                    continue
                f, edits, changed, deleted, inserted = forge(case, frames, sc, ev, other)
                if case == "erase" and not edits:
                    continue
                p = encode(f, work / f"{sc}_{split}_{case}.mp4", f2.FORGER)
                write(case, "forged", "tampered", p, edits, changed, deleted, inserted)
                p.unlink()


# ── results ──────────────────────────────────────────────────────────────
def stage_read(out, split="test"):
    rows = [json.loads(l) for l in open(out / f"cases_{split}.jsonl")]
    honest = [r for r in rows if r["kind"] == "honest"]
    pct = lambda v: round(100 * float(np.mean(v)), 1) if len(v) else None
    S = {"honest_copies": len(honest), "honest_right": sum(r["verdict"] == r["expected"] for r in honest),
         "honest_right_old": sum(r["old"]["verdict"] == "content_intact" for r in honest),
         "honest_frames": sum(r["frames"] for r in honest), "honest_frames_flagged": sum(r["flagged"] for r in honest),
         "honest_wrong": [[r["scene"], r["case"], r["flagged"], r["over"]] for r in honest if r["verdict"] != r["expected"]],
         "forged": {}, "edits": {}}
    for case in FORGED:
        q = [r for r in rows if r["case"] == case]
        c = [r for r in q if "old" in r]
        S["forged"][case] = {"clips": len(q), "found": sum(r["verdict"] == "tampered" for r in q),
                             "found_old": sum(r["old"]["verdict"] == "tampered" for r in c),
                             "missed": [r["scene"] for r in q if r["verdict"] != "tampered"],
                             "changed_frames_named": pct([r["hit"] / r["changed"] for r in c if r["changed"]]),
                             "changed_frames_named_old": pct([r["old"]["hit"] / r["changed"] for r in c if r["changed"]]),
                             "stray_frames": sum(r["stray"] for r in c), "stray_frames_old": sum(r["old"]["stray"] for r in c)}
    E = [dict(e, scene=r["scene"]) for r in rows if r["case"].startswith("boxes") for e in r["edits"]]
    visible = [e for e in E if e["kind"] == "c" or e["luma_change"] >= 8]
    S["edits"] = {"all": len(E), "found": pct([e["found"] for e in E]), "found_old": pct([e["found_old"] for e in E]),
                  "by_area_and_change": {}}
    table = [("luma 8", lambda e: e["kind"] == "y" and e["amount"] == 8), ("luma 16", lambda e: e["kind"] == "y" and e["amount"] == 16),
             ("luma 32", lambda e: e["kind"] == "y" and e["amount"] == 32), ("luma 64", lambda e: e["kind"] == "y" and e["amount"] == 64),
             ("black", lambda e: e["kind"] == "black"), ("colour 12", lambda e: e["kind"] == "c" and e["amount"] == 12),
             ("colour 24", lambda e: e["kind"] == "c" and e["amount"] == 24)]
    for name, want in table:
        S["edits"]["by_area_and_change"][name] = {f"{100 * a:g} %": [pct([e["found"] for e in E if want(e) and e["area"] == a]),
                                                                    pct([e["found_old"] for e in E if want(e) and e["area"] == a]),
                                                                    len([e for e in E if want(e) and e["area"] == a])] for a in AREAS}
    P = [dict(e, scene=r["scene"]) for r in rows if r["case"] == "erase" for e in r["edits"]]
    S["persons_erased"] = {f"difference {lo}-{hi}": [len(q), pct([e["found"] for e in q]), pct([e["found_old"] for e in q])]
                           for lo, hi in ((0, 4), (4, 8), (8, 16), (16, 256)) for q in [[e for e in P if lo <= e["luma_change"] < hi]]}
    S["persons_erased"]["all"] = [len(P), pct([e["found"] for e in P]), pct([e["found_old"] for e in P])]
    S["verify_s_mean"] = round(float(np.mean([r["verify_s"] for r in rows])), 2)
    S["visible_edits"] = len(visible)
    (out / ("summary.json" if split == "test" else f"summary_{split}.json")).write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=["dev", "try", "test", "read"], required=True)
    p.add_argument("--scenes", nargs="*", help="stage try: these DEV scenes")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "try":
        stage_test(a.out, "dev", a.scenes)
        stage_read(a.out, "dev")
    else:
        {"dev": stage_dev, "test": stage_test, "read": stage_read}[a.stage](a.out)
    shutil.rmtree(a.out / "work", ignore_errors=True)


if __name__ == "__main__":
    main()
