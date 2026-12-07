#!/usr/bin/env python3
"""
Perceptual frame signature for event evidence (task 4.7).

The SHA-256 chain (forensic_chain) proves an event archive is bit-exact, so
any re-encode fails it, benign or not. This signature survives re-encoding,
rescaling and global brightness/contrast changes, but not content changes.
EventArchive records it per frame at capture (frames.jsonl, covered by the
SHA-256 manifest); a verifier recomputes it from any decoded copy and
compares.

Signature: the frame's luma averaged over a GRID x GRID grid of cells
(area resampling), as uint8 (GRID*GRID bytes, base64 in frames.jsonl). Cell
means average compression noise away, while an edit shifts the cells it
covers by its contrast, so the grid also localises the edit.

A first try with a block-wise DCT pHash (64 bits per 4x4 block) failed this
test: a CRF 30 re-encode flipped up to 20 bits in low-texture blocks while a
black box over 2.8 % of the frame moved its block by 14 (CDnet pedestrians,
2026-12-07).

Comparison (`compare`): fit obs ~ gain * rec + offset over all cells (least
squares, then again on the inliers), so global brightness/contrast changes
(range conversion, gamma, encoder drift) are absorbed and reported as gain /
offset; the residual per cell is the local change.
"""

import base64

import cv2
import numpy as np

VERSION = "bms-32-v1"        # block-mean signature, 32 x 32 cells
GRID = 32


def frame_signature(frame, grid=GRID):
    """BGR or grey uint8 frame -> (grid, grid) uint8 cell means of luma."""
    g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (grid, grid), interpolation=cv2.INTER_AREA)


def encode(sig):
    return base64.b64encode(np.ascontiguousarray(sig, dtype=np.uint8).tobytes()).decode("ascii")


def decode(text, grid=GRID):
    return np.frombuffer(base64.b64decode(text), dtype=np.uint8).reshape(grid, grid)


def compare(rec, obs):
    """Residual |obs - (gain*rec + offset)| per cell (float, (grid, grid)),
    with the fitted gain and offset."""
    x = rec.astype(np.float64).ravel()
    y = obs.astype(np.float64).ravel()
    A = np.c_[x, np.ones_like(x)]
    gain, off = np.linalg.lstsq(A, y, rcond=None)[0]
    r = y - (gain * x + off)
    keep = np.abs(r) <= max(6.0, 3 * 1.4826 * np.median(np.abs(r)))
    if keep.sum() >= 0.5 * len(x):
        gain, off = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
    return np.abs(y - (gain * x + off)).reshape(rec.shape), float(gain), float(off)


def cell_gradient(rec):
    """Largest absolute difference of each cell to its 8 neighbours: cells on
    strong edges move most under blur and rescaling."""
    x = rec.astype(np.float32)
    p = np.pad(x, 1, mode="edge")
    h, w = x.shape
    g = np.zeros_like(x)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                g = np.maximum(g, np.abs(x - p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]))
    return g
