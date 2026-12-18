#!/usr/bin/env python3
"""
forensic_chain.py — SHA256 hash-chain integrity for event archives (U6).

Beaten by: Ma 2016 lossless ROI recovery, Kanwal 2020 hash+stego chain.
This module does NOT claim lossless recovery or admissibility.
It provides tamper-evident logging: each archive file is hashed and linked
to the previous hash, plus a manifest.json per event. Two archive layouts
are covered: legacy JPEG archives (pre_*.jpg, pre_*_meta.json, post_*.jpg)
and video archives from edge-node/event_archive.py (archive.mp4,
frames.jsonl, event.json; task 2.17). Verification reads the file list
stored in the manifest, so old manifests keep verifying unchanged.

Usage:
    from forensic_chain import write_manifest, verify_event
    write_manifest("/path/to/server/events/event_123")
    ok, report = verify_event("/path/to/server/events/event_123")

Manifest schema (manifest.json):
    {"event_id":..., "created_utc":..., "chain":[{"file":..., "sha256":...,
      "prev":..., "bytes":...}], "tip": <last sha256>}
"""
import os
import json
import glob
import hashlib
from datetime import datetime, timezone


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


EVENT_FILE_PATTERNS = (
    "pre_*.jpg", "pre_*_meta.json", "post_*.jpg",       # legacy JPEG archives
    "archive.mp4", "frames.jsonl", "frames.jsonl.gz", "event.json",     # video archives (2.17)
)


def collect_event_files(event_dir):
    files = set()
    for pat in EVENT_FILE_PATTERNS:
        files.update(glob.glob(os.path.join(event_dir, pat)))
    # deterministic order: sorted by path
    return sorted(files)


def write_manifest(event_dir):
    """Build hash chain over existing files + write manifest.json. Returns manifest dict."""
    event_id = os.path.basename(os.path.normpath(event_dir))
    files = collect_event_files(event_dir)
    chain = []
    prev = "GENESIS"
    for fp in files:
        digest = sha256_file(fp)
        link = hashlib.sha256((prev + digest).encode()).hexdigest()
        chain.append({
            "file": os.path.basename(fp),
            "sha256": digest,
            "prev": prev,
            "link": link,
            "bytes": os.path.getsize(fp),
        })
        prev = link
    manifest = {
        "event_id": event_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": len(chain),
        "chain": chain,
        "tip": prev,
        "note": "Tamper-evident log only. Not lossless recovery (cf. Ma 2016) nor legal chain-of-custody (cf. Kanwal 2020).",
    }
    with open(os.path.join(event_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def verify_event(event_dir):
    """Recompute chain and compare to manifest.json. Returns (ok: bool, report: dict)."""
    man_path = os.path.join(event_dir, "manifest.json")
    if not os.path.exists(man_path):
        return False, {"error": "manifest.json missing — run write_manifest first"}
    with open(man_path) as f:
        manifest = json.load(f)
    prev = "GENESIS"
    checked = 0
    for entry in manifest.get("chain", []):
        fp = os.path.join(event_dir, entry["file"])
        if not os.path.exists(fp):
            return False, {"error": f"missing file {entry['file']}", "checked": checked}
        digest = sha256_file(fp)
        if digest != entry["sha256"]:
            return False, {"error": f"hash mismatch {entry['file']}", "checked": checked}
        link = hashlib.sha256((prev + digest).encode()).hexdigest()
        if link != entry["link"]:
            return False, {"error": f"chain break at {entry['file']}", "checked": checked}
        prev = link
        checked += 1
    if prev != manifest.get("tip"):
        return False, {"error": "tip mismatch", "checked": checked}
    return True, {"checked": checked, "tip": prev, "files": len(manifest.get("chain", []))}


def verify_files(event_dir, overrides=None):
    """Authenticate every file listed in manifest.json separately (no early
    stop), so a re-encoded clip can be told apart from edited metadata.
    `overrides` maps a listed file name to another path to check in its
    place (e.g. a presented copy of archive.mp4). Returns
    {"manifest": "consistent" | "inconsistent" | "missing",
     "files": {name: "ok" | "mismatch" | "missing"}}. "consistent" means the
    stored links chain from GENESIS to the stored tip; the manifest itself is
    only as trustworthy as wherever its tip was recorded."""
    overrides = overrides or {}
    man_path = os.path.join(event_dir, "manifest.json")
    if not os.path.exists(man_path):
        return {"manifest": "missing", "files": {}}
    with open(man_path) as f:
        manifest = json.load(f)
    prev, consistent, files = "GENESIS", True, {}
    for entry in manifest.get("chain", []):
        link = hashlib.sha256((prev + entry["sha256"]).encode()).hexdigest()
        consistent &= entry.get("prev") == prev and entry.get("link") == link
        prev = link
        fp = overrides.get(entry["file"], os.path.join(event_dir, entry["file"]))
        files[entry["file"]] = ("missing" if not os.path.exists(fp) else
                                "ok" if sha256_file(fp) == entry["sha256"] else "mismatch")
    consistent &= prev == manifest.get("tip")
    return {"manifest": "consistent" if consistent else "inconsistent", "files": files}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Write/verify event hash-chain manifest")
    p.add_argument("event_dir", help="Path to event_xxx directory")
    p.add_argument("--verify", action="store_true", help="Verify instead of write")
    a = p.parse_args()
    if a.verify:
        ok, rep = verify_event(a.event_dir)
        print("OK" if ok else "FAIL", rep)
    else:
        m = write_manifest(a.event_dir)
        print(f"Wrote manifest: {m['files']} files, tip={m['tip'][:16]}...")
