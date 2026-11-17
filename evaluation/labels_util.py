#!/usr/bin/env python3
"""
labels_util.py — Phase-1 preparation stub for manual calibration labels.

Reads and validates ``evaluation/labels/*.csv`` so Phase-2 calibration can
consume them without redesign. No training, no fitting, no label generation.

Expected format (1-second granularity, manual ground truth):
    second,label
    0,1
    1,0
where ``second = floor(frame_idx / fps)`` of the source clip, consecutive
from 0, values strictly 0/1. Missing files are reported, never fabricated.
"""

import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple

LABELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels")
HEADER = ["second", "label"]


def label_files() -> List[str]:
    """Paths of existing label CSVs (empty list when none exist yet)."""
    d = Path(LABELS_DIR)
    if not d.is_dir():
        return []
    return sorted(str(p) for p in d.glob("*.csv"))


def load_labels(path: str) -> Tuple[Dict[int, int], List[str]]:
    """Load one CSV. Returns ({second: label}, [error strings])."""
    errors: List[str] = []
    labels: Dict[int, int] = {}
    try:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if (reader.fieldnames or []) != HEADER:
                errors.append(f"{path}: header must be exactly {HEADER}, got {reader.fieldnames}")
                return labels, errors
            for row in reader:
                try:
                    s, v = int(row["second"]), int(row["label"])
                except (ValueError, TypeError, KeyError):
                    errors.append(f"{path}: non-integer row {row}")
                    continue
                if v not in (0, 1):
                    errors.append(f"{path}: label must be 0/1, got {v} at second {s}")
                    continue
                if s in labels:
                    errors.append(f"{path}: duplicate second {s}")
                    continue
                labels[s] = v
    except FileNotFoundError:
        errors.append(f"{path}: file not found")
    if labels:
        expected = list(range(min(labels), max(labels) + 1))
        missing = [s for s in expected if s not in labels]
        if missing:
            errors.append(f"{path}: missing seconds {missing}")
    return labels, errors


def label_distribution(path: str) -> Dict:
    """Counts + validation status for one file (no modeling)."""
    labels, errors = load_labels(path)
    n1 = sum(labels.values())
    return {
        "file": os.path.basename(path),
        "seconds": len(labels),
        "positives": n1,
        "negatives": len(labels) - n1,
        "valid": not errors,
        "errors": errors,
    }


def report_all() -> Dict:
    """Distribution report over all existing label files."""
    files = label_files()
    per_file = [label_distribution(p) for p in files]
    return {
        "labels_dir": LABELS_DIR,
        "files_found": len(files),
        "files": per_file,
        "total_seconds": sum(f["seconds"] for f in per_file),
        "total_positives": sum(f["positives"] for f in per_file),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(report_all(), indent=2))
