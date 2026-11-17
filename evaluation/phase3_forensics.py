#!/usr/bin/env python3
"""
phase3_forensics.py — PHASE 3 ONLY: thesis-level forensic integrity experiment.

Scope (explicit): tamper-evident exact-byte file integrity + file-level
localization on a controlled battery. NOT content-robust authentication,
NOT recovery, NOT admissibility, NOT legal conclusions, NOT any standard.

Design (pre-registered before results):
  Evidence object = extracted JPEG frame set (+ per-frame JSON sidecars) of
  data/thesis_clips/motion_only.mp4 (235 frames, 720p). Frame extraction is
  part of acquisition and is recorded in provenance/custody.
  Cases (separate dirs, never mixed):
    original      — untouched set, verified vs own manifest → expect PASS
    clean_control — independently re-extracted set, own manifest → expect PASS
    recompressed  — source mp4 transcoded with the fixed op below, frames
                    re-extracted; verified vs ORIGINAL manifest → expect FAIL
                    (demonstrates exact-hash fragility, not experiment failure)
    tampered      — copy of original + pristine manifest, then scripted ops:
                    black rectangle on frames 50/100/150, delete 1 frame,
                    edit 1 sidecar; verified vs pristine manifest → expect FAIL
  Verifier: verify-all built on forensic_chain.sha256_file (existing module
  is imported read-only; verify_event is NOT used because it stops at the
  first failure). Reports every missing/mismatch file, never stops early.

Fixed recompression op (pre-registered, identical everywhere):
  ffmpeg -i <original>.mp4 -c:v libx264 -crf 23 -preset veryfast -an <out>.mp4
Tamper ops (deterministic, no randomness, no hand edits):
  blackout bbox (x=500, y=200, w=200, h=200) on ev_00050/00100/00150.jpg
  delete ev_00200.jpg; set ev_00100_meta.json["integrity_probe"]="tampered".

Usage:
  python3 evaluation/phase3_forensics.py [--output experiments/phase3_forensics]
Outputs: provenance.json, custody.json, cases.csv, localization.csv,
  SUMMARY.md, per-case dirs with frames + manifests.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
sys.path.insert(0, str(BASE_DIR))
from forensic_chain import sha256_file  # noqa: E402 (read-only reuse)

SOURCE_VIDEO = PROJECT_DIR / "data" / "thesis_clips" / "motion_only.mp4"
OPERATOR = "Research Team"  # experimental role identifier, not a real-world identity
EXTRACT_Q = 2               # ffmpeg -q:v for frame extraction (recorded in provenance)
RECOMPRESS_OP = ["-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-an"]
TAMPER_FRAMES = [50, 100, 150]
TAMPER_BBOX = (500, 200, 200, 200)  # x, y, w, h — inside 1280x720
DELETED_FRAME = 200
META_TARGET_IDX = 100
NAME_FMT = "ev_{:05d}.jpg"
META_FMT = "ev_{:05d}_meta.json"


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def run(cmd, timeout=600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{r.stderr[-2000:]}")
    return r


def tool_versions():
    out = {"python": platform.python_version()}
    try:
        out["ffmpeg"] = subprocess.run(
            ["ffmpeg", "-version"], capture_output=True, text=True,
            timeout=30).stdout.splitlines()[0]
    except Exception as e:
        out["ffmpeg"] = f"unavailable: {e}"
    try:
        import cv2
        out["opencv"] = cv2.__version__
    except Exception as e:
        out["opencv"] = f"unavailable: {e}"
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                           text=True, timeout=10, cwd=str(PROJECT_DIR))
        out["git_commit"] = r.stdout.strip() if r.returncode == 0 else "unavailable"
    except Exception:
        out["git_commit"] = "unavailable"
    return out


def extract_frames(src_mp4, dest_dir, case_id):
    """Extract all frames as ev_XXXXX.jpg + minimal sidecars. Returns frame count."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_mp4),
         "-q:v", str(EXTRACT_Q), str(dest_dir / "ev_%05d.jpg")])
    files = sorted(dest_dir.glob("ev_*.jpg"))
    for i, fp in enumerate(files):
        meta = {"case": case_id, "frame_idx": i, "source": os.path.basename(str(src_mp4)),
                "sha256": sha256_file(str(fp)), "bytes": fp.stat().st_size}
        (dest_dir / META_FMT.format(i)).write_text(json.dumps(meta, indent=2))
    return len(files)


def write_chain_manifest(frame_dir, manifest_name="manifest.json"):
    """Hash chain over ev_*.jpg + ev_*_meta.json (sorted), same link rule as forensic_chain."""
    files = sorted(frame_dir.glob("ev_*.jpg")) + sorted(frame_dir.glob("ev_*_meta.json"))
    chain, prev = [], "GENESIS"
    for fp in files:
        digest = sha256_file(str(fp))
        link = hashlib.sha256((prev + digest).encode()).hexdigest()
        chain.append({"file": fp.name, "sha256": digest, "prev": prev,
                      "link": link, "bytes": fp.stat().st_size})
        prev = link
    man = {"event_id": frame_dir.name, "created_utc": utcnow(), "files": len(chain),
           "chain": chain, "tip": prev,
           "note": "Thesis-level tamper-evident log. Not admissibility, recovery, or any standard."}
    (frame_dir / manifest_name).write_text(json.dumps(man, indent=2))
    return man


def verify_all(frame_dir, manifest):
    """Verify every chained file; collect ALL failures (never stops early)."""
    missing, mismatched, chain_broken, first_failure = [], [], [], None
    prev = "GENESIS"
    checked = 0
    for entry in manifest.get("chain", []):
        fp = frame_dir / entry["file"]
        if not fp.exists():
            missing.append(entry["file"])
            first_failure = first_failure or entry["file"]
            continue
        digest = sha256_file(str(fp))
        if digest != entry["sha256"]:
            mismatched.append(entry["file"])
            first_failure = first_failure or entry["file"]
            continue
        link = hashlib.sha256((prev + digest).encode()).hexdigest()
        if link != entry["link"]:
            chain_broken.append(entry["file"])
            first_failure = first_failure or entry["file"]
            continue
        prev = link
        checked += 1
    tip_ok = (prev == manifest.get("tip")) if not (missing or mismatched or chain_broken) else False
    # tip check only meaningful when nothing else failed (chain position desyncs otherwise)
    ok = not (missing or mismatched or chain_broken) and tip_ok
    return {"ok": ok, "checked": checked, "expected": len(manifest.get("chain", [])),
            "missing": missing, "hash_mismatches": mismatched,
            "chain_mismatches": chain_broken, "first_failure": first_failure or ""}


def apply_tamper(frame_dir):
    """Deterministic scripted tamper ops. Returns op log with before/after hashes."""
    import cv2
    ops = []
    x, y, w, h = TAMPER_BBOX
    for idx in TAMPER_FRAMES:
        fp = frame_dir / NAME_FMT.format(idx)
        before = sha256_file(str(fp))
        img = cv2.imread(str(fp))
        img[y:y + h, x:x + w] = 0
        cv2.imwrite(str(fp), img)
        ops.append({"op": "blackout", "file": fp.name, "bbox_xywh": list(TAMPER_BBOX),
                    "sha256_before": before, "sha256_after": sha256_file(str(fp))})
    del_fp = frame_dir / NAME_FMT.format(DELETED_FRAME)
    ops.append({"op": "delete", "file": del_fp.name,
                "sha256_before": sha256_file(str(del_fp)), "sha256_after": "FILE-DELETED"})
    del_fp.unlink()
    meta_fp = frame_dir / META_FMT.format(META_TARGET_IDX)
    meta = json.loads(meta_fp.read_text())
    before = sha256_file(str(meta_fp))
    meta["integrity_probe"] = "tampered"
    meta_fp.write_text(json.dumps(meta, indent=2))
    ops.append({"op": "meta_edit", "file": meta_fp.name, "field": "integrity_probe",
                "value": "tampered", "sha256_before": before,
                "sha256_after": sha256_file(str(meta_fp))})
    return ops


def main():
    ap = argparse.ArgumentParser(description="Phase-3 thesis-level forensic integrity experiment")
    ap.add_argument("--output", default=str(PROJECT_DIR / "experiments" / "phase3_forensics"))
    args = ap.parse_args()
    out = Path(args.output)
    t_start = time.perf_counter()
    cmd = " ".join(sys.argv)
    versions = tool_versions()

    # 1. Acquisition: extract original evidence set (recorded as provenance)
    orig = out / "evidence_original"
    t_acq = utcnow()
    n_orig = extract_frames(SOURCE_VIDEO, orig, "original")
    man_orig = write_chain_manifest(orig)

    # 2. Clean control: fully independent re-extraction
    ctrl = out / "evidence_clean_control"
    n_ctrl = extract_frames(SOURCE_VIDEO, ctrl, "clean_control")
    man_ctrl = write_chain_manifest(ctrl)

    # 3. Recompression: fixed op on source mp4, then extract + own manifest
    recomp_mp4 = out / "recompressed_source.mp4"
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(SOURCE_VIDEO)] +
        RECOMPRESS_OP + [str(recomp_mp4)])
    recomp = out / "evidence_recompressed"
    n_recomp = extract_frames(recomp_mp4, recomp, "recompressed")
    man_recomp = write_chain_manifest(recomp)

    # 4. Tampered: copy original, pristine manifest, then scripted ops
    tamp = out / "evidence_tampered"
    tamp.mkdir(parents=True, exist_ok=True)
    for fp in sorted(orig.iterdir()):
        if fp.is_file() and fp.name != "manifest.json":
            (tamp / fp.name).write_bytes(fp.read_bytes())
    man_pristine = write_chain_manifest(tamp, "manifest_pristine.json")
    tamper_ops = apply_tamper(tamp)

    # 5. Verification (verify-all; existing verify_event semantics preserved elsewhere)
    def timed_verify(d, man):
        t0 = time.perf_counter()
        rep = verify_all(d, man)
        rep["seconds"] = round(time.perf_counter() - t0, 2)
        return rep

    results = {
        "original": (timed_verify(orig, man_orig), "PASS", len(man_orig["chain"])),
        "clean_control": (timed_verify(ctrl, man_ctrl), "PASS", len(man_ctrl["chain"])),
        # recompressed verified against ORIGINAL manifest: pre-registered FAIL expectation
        "recompressed_vs_original": (timed_verify(recomp, man_orig), "FAIL", len(man_orig["chain"])),
        "recompressed_own_manifest": (timed_verify(recomp, man_recomp), "PASS", len(man_recomp["chain"])),
        "tampered_vs_pristine": (timed_verify(tamp, man_pristine), "FAIL", len(man_pristine["chain"])),
    }

    # 6. Localization scoring (file-level; tampered ground truth is exact)
    tampered_files = {NAME_FMT.format(i) for i in TAMPER_FRAMES} | \
        {NAME_FMT.format(DELETED_FRAME), META_FMT.format(META_TARGET_IDX)}
    flagged = set(results["tampered_vs_pristine"][0]["missing"] +
                  results["tampered_vs_pristine"][0]["hash_mismatches"] +
                  results["tampered_vs_pristine"][0]["chain_mismatches"])
    # Direct evidence (missing file, hash mismatch) localizes the tamper.
    # Downstream chain-link mismatches are an expected cascade artifact of any
    # hash chain (one altered link desyncs all later links), not independent
    # detections — so localization is scored on direct evidence, with the
    # cascade size reported separately for transparency.
    direct = set(results["tampered_vs_pristine"][0]["missing"] +
                 results["tampered_vs_pristine"][0]["hash_mismatches"])
    cascade = sorted(flagged - direct)
    tp = len(direct & tampered_files)
    fp = len(direct - tampered_files)
    fn = len(tampered_files - direct)
    loc = {"n_tampered_files": len(tampered_files), "n_flagged": len(direct),
           "n_cascade_chain_breaks": len(cascade),
           "tp": tp, "fp": fp, "fn": fn,
           "recall": round(tp / max(len(tampered_files), 1), 4),
           "precision": round(tp / max(len(direct), 1), 4) if direct else 0.0,
           "false_alarm_clean": 0,  # filled below from clean verifications
           "flagged_files": sorted(flagged), "tampered_files": sorted(tampered_files)}
    loc["false_alarm_clean"] = int(not results["original"][0]["ok"]) + \
        int(not results["clean_control"][0]["ok"])

    # 7. Outputs
    cases = []
    for case, (rep, expected, n_exp) in results.items():
        cases.append({"case": case, "expected": expected,
                      "verdict": "PASS" if rep["ok"] else "FAIL",
                      "expectation_met": ("PASS" if rep["ok"] else "FAIL") == expected,
                      "files_expected": n_exp, "files_checked": rep["checked"],
                      "n_missing": len(rep["missing"]), "n_hash_mismatch": len(rep["hash_mismatches"]),
                      "n_chain_mismatch": len(rep["chain_mismatches"]),
                      "first_failure": rep["first_failure"], "seconds": rep["seconds"]})
    with open(out / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cases[0].keys()))
        w.writeheader(); w.writerows(cases)
    with open(out / "localization.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tampered_file", "failure_type", "detected"])
        w.writeheader()
        rep = results["tampered_vs_pristine"][0]
        for tf in sorted(tampered_files):
            kind = ("missing" if tf in rep["missing"]
                    else "hash_mismatch" if tf in rep["hash_mismatches"] else "chain_mismatch"
                    if tf in rep["chain_mismatches"] else "NOT-DETECTED")
            w.writerow({"tampered_file": tf, "failure_type": kind,
                        "detected": kind != "NOT-DETECTED"})
    custody = {
        "evidence_id": "phase3-motion_only-frameset",
        "source_path": str(SOURCE_VIDEO), "acquisition_utc": t_acq,
        "extraction_command": f"ffmpeg -y -loglevel error -i {SOURCE_VIDEO.name} -q:v {EXTRACT_Q} ev_%05d.jpg",
        "operator": OPERATOR + " (experimental role identifier; not a real-world identity)",
        "frames_per_case": {"original": n_orig, "clean_control": n_ctrl, "recompressed": n_recomp},
        "processing": [
            {"case": "recompressed", "op": "transcode",
             "command": f"ffmpeg -i {SOURCE_VIDEO.name} {' '.join(RECOMPRESS_OP)} recompressed_source.mp4"},
            {"case": "tampered", "ops": tamper_ops}],
        "verification": {c: {"verdict": ("PASS" if r["ok"] else "FAIL"),
                             "checked": r["checked"], "expected": e,
                             "missing": r["missing"], "hash_mismatches": r["hash_mismatches"],
                             "chain_mismatches": r["chain_mismatches"],
                             "first_failure": r["first_failure"], "seconds": r["seconds"]}
                        for (c, (r, e, _)) in results.items()},
        "localization": loc, "tools": versions, "script": "evaluation/phase3_forensics.py",
        "cascade_note": ("chain-link mismatches downstream of the first altered file are "
                         "expected hash-chain cascade, excluded from localization scoring; "
                         "count kept in n_cascade_chain_breaks for transparency"),
    }
    with open(out / "custody.json", "w") as f:
        json.dump(custody, f, indent=2)
    provenance = {
        "phase": "phase3_forensics", "timestamp_utc": utcnow(), "command": cmd,
        "git_commit": versions.get("git_commit"), "tools": versions,
        "tamper_bbox_xywh": list(TAMPER_BBOX), "tamper_frames": TAMPER_FRAMES,
        "deleted_frame": NAME_FMT.format(DELETED_FRAME),
        "meta_edit": {"file": META_FMT.format(META_TARGET_IDX),
                      "field": "integrity_probe", "value": "tampered"},
        "randomness": "none — fully deterministic ops, no seed required",
        "scope": ("thesis-level tamper-evident file integrity + file-level localization; "
                  "no admissibility, recovery, spatial localization, standards, or legal conclusions"),
        "runtime_s": round(time.perf_counter() - t_start, 1),
    }
    with open(out / "provenance.json", "w") as f:
        json.dump(provenance, f, indent=2)
    with open(out / "SUMMARY.md", "w") as f:
        f.write(f"# Phase-3 forensic integrity\n\nCommand: `{cmd}`\n\n")
        for c in cases:
            f.write(f"- {c['case']}: {c['verdict']} (expected {c['expected']}, met={c['expectation_met']}) "
                    f"checked={c['files_checked']}/{c['files_expected']} "
                    f"missing={c['n_missing']} hash={c['n_hash_mismatch']} chain={c['n_chain_mismatch']} "
                    f"first={c['first_failure']}\n")
        f.write(f"\nLocalization: recall={loc['recall']} precision={loc['precision']} "
                f"false_alarms_clean={loc['false_alarm_clean']}\n")
        f.write("\nRecompression FAIL is pre-registered: exact-byte hashes are fragile to "
                "transcoding; this bounds the claim, it is not experiment failure.\n")
    print(f"[phase3] done in {provenance['runtime_s']}s → {out}")
    for c in cases:
        print(f"[phase3] {c['case']}: {c['verdict']} (expected {c['expected']}) "
              f"missing={c['n_missing']} hash={c['n_hash_mismatch']} chain={c['n_chain_mismatch']}")
    print(f"[phase3] localization recall={loc['recall']} precision={loc['precision']}")


if __name__ == "__main__":
    main()
