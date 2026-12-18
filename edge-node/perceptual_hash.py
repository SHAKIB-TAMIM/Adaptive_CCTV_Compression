#!/usr/bin/env python3
"""
Perceptual frame signatures for event evidence (task 4.7; finer version
2026-12-17).

The SHA-256 chain (forensic_chain) proves an event archive is bit-exact, so
any re-encode fails it, benign or not. A signature survives re-encoding,
rescaling and global brightness/contrast changes, but not content changes.
EventArchive records one per frame at capture (frames.jsonl, covered by the
SHA-256 manifest); a verifier recomputes it from any decoded copy and
compares.

bms-32-v1 (recording policy v1): the frame's luma averaged over 32 x 32 cells
(area resampling), as uint8 (1,024 bytes, base64 in frames.jsonl). Cell means
average compression noise away, while an edit shifts the cells it covers by its
contrast, so the grid also localises the edit. Comparison (`compare`): fit
obs ~ gain * rec + offset over all cells (least squares, then again on the
inliers), so global changes (range conversion, gamma, encoder drift) are
absorbed and reported as gain / offset; the residual per cell is the local
change, judged against one fixed threshold (event_archive.CONTENT_RULE).

yuv-64-v2 (policy v2): 64 x 64 luma cells and 32 x 32 cells of each colour
plane, so small edits fill whole cells and a changed colour is seen. The
frames of one archive are stored as differences to the frame before, without
changes of a single grey level (HOLD), deflated: half the size of v1 in the
file. `fine_report` judges it:
  * every cell's residual is divided by what honest copies do there:
    A + KG * edge strength + KM * recorded movement around the cell;
  * cells are pooled to 32, 16 and 8 per side and averaged over 7 frames as
    well, so that faint but larger or longer edits rise out of the noise;
  * the threshold of each of these tests follows the copy's own noise (a good
    copy is judged strictly), but never exceeds a fixed cap.
The thresholds come from honest copies of development clips
(evaluation/forensics_v3.py -> configs/content_rule_v3.json).

A first try with a block-wise DCT pHash (64 bits per 4x4 block) failed: a CRF
30 re-encode flipped up to 20 bits in low-texture blocks while a black box over
2.8 % of the frame moved its block by 14 (CDnet pedestrians, 2026-12-07).
"""

import base64
import json
import os
import zlib

import cv2
import numpy as np

VERSION = "bms-32-v1"        # block-mean signature, 32 x 32 cells
GRID = 32
FINE = "yuv-64-v2"           # 64 x 64 luma cells, 32 x 32 of U and of V
FINE_CELLS = {"Y": 64, "U": 32, "V": 32}
FINE_RULE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "content_rule_v3.json")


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


# ── the finer signature (policy v2) ─────────────────────────────────────────
def _cells(plane, grid):
    """Cell means; large planes are first reduced by a whole factor (at least
    4 pixels per cell stay), 3 ms instead of 10 for a 1080p frame."""
    k = min(plane.shape) // (grid * 4)
    if k > 1:
        plane = cv2.resize(plane, (plane.shape[1] // k, plane.shape[0] // k), interpolation=cv2.INTER_AREA)
    return cv2.resize(plane, (grid, grid), interpolation=cv2.INTER_AREA)


def fine_signature(yuv):
    """I420 frame [h * 3 / 2, w] uint8 -> its cell means, Y then U then V, flat."""
    h = yuv.shape[0] * 2 // 3
    u, v = yuv[h:].reshape(2, h // 2, yuv.shape[1] // 2)
    return np.concatenate([_cells(p, g).ravel() for p, g in zip((yuv[:h], u, v), FINE_CELLS.values())])


HOLD = 1        # grey levels; a recorded cell follows the picture when it is off by more


class Signer:
    """frames.jsonl text of each frame of one archive, in order. Fine signatures
    do not record camera noise: a cell keeps its last value while the picture is
    within HOLD of it (half the bytes, the same edits found on DEV)."""

    def __init__(self, version=VERSION):
        self.version, self._prev = version, None

    def __call__(self, picture):
        """picture: BGR frame (bms-32-v1) or I420 planes (yuv-64-v2)."""
        if self.version == VERSION:
            return encode(frame_signature(picture))
        sig = fine_signature(picture)
        if self._prev is None:
            step = sig
        else:
            sig = np.where(np.abs(sig.astype(np.int16) - self._prev) > HOLD, sig, self._prev)
            step = sig - self._prev                                 # modulo 256
        self._prev = sig
        c = zlib.compressobj(6, zlib.DEFLATED, -15, 9, zlib.Z_RLE)
        return base64.b64encode(c.compress(step.tobytes()) + c.flush()).decode("ascii")


def recorded(texts, version=VERSION):
    """The signatures of an archive's frames.jsonl as arrays (fine ones: each
    cell within HOLD of the captured picture)."""
    if version == VERSION:
        return [decode(t) for t in texts]
    steps = np.stack([np.frombuffer(zlib.decompress(base64.b64decode(t), -15), np.uint8) for t in texts])
    return np.cumsum(steps, axis=0, dtype=np.uint8)


def fine_planes(sigs):
    """Signatures [n, cells] -> {"Y": [n, 64, 64], "U": ..., "V": ...}."""
    out, a = {}, 0
    for name, g in FINE_CELLS.items():
        out[name] = sigs[:, a:a + g * g].reshape(len(sigs), g, g)
        a += g * g
    return out


def coarse_luma(sigs):
    """32 x 32 luma in full-range levels: what the frames are aligned with."""
    y = _pool(fine_planes(np.asarray(sigs))["Y"].astype(np.float32), 2)
    return (y - 16) * (255 / 219)


def _pool(x, f):
    n, a, b = x.shape
    return x.reshape(n, a // f, f, b // f, f).mean((2, 4)) if f > 1 else x


def _fit(x, y):
    """Signed residual of y ~ gain * x + offset per frame, on the inliers."""
    n = len(x)
    X, Y = x.reshape(n, -1).astype(np.float64), y.reshape(n, -1).astype(np.float64)
    W = np.ones_like(X)
    for last in (False, False, True):
        s = W.sum(1, keepdims=True)
        mx, my = (W * X).sum(1, keepdims=True) / s, (W * Y).sum(1, keepdims=True) / s
        gain = (W * (X - mx) * (Y - my)).sum(1, keepdims=True) / np.maximum((W * (X - mx) ** 2).sum(1, keepdims=True), 1e-9)
        r = (Y - my) - gain * (X - mx)
        if not last:
            W = (np.abs(r) <= np.maximum(4.0, 3 * 1.4826 * np.median(np.abs(r), axis=1, keepdims=True))).astype(float)
    return r.reshape(x.shape).astype(np.float32), gain[:, 0], (my - gain * mx)[:, 0]


def _window_mean(x, t):
    """Mean over t frames around each frame (fewer at the ends)."""
    if t == 1:
        return x
    c = np.cumsum(np.concatenate([np.zeros_like(x[:1]), x]), axis=0, dtype=np.float64)
    i = np.arange(len(x))
    a, b = np.maximum(i - t // 2, 0), np.minimum(i + t // 2 + 1, len(x))
    return ((c[b] - c[a]) / (b - a)[:, None, None]).astype(np.float32)


# what honest copies may do to a cell, in grey levels: A + KG * edge + KM * movement
A, KG, KM = 8.0, 0.2, 1.0
FRAMES = (1, 7)                                       # averaged over so many frames
TESTS = [("Y", g, t) for g in (64, 32, 16, 8) for t in FRAMES] + \
        [(p, g, t) for p in "UV" for g in (32, 16) for t in FRAMES]
NOISE_MIN = 0.05                                      # a copy's noise is taken as at least this


def fine_tests(rec, obs):
    """Matched frames, recorded and observed [n, cells] -> ({test: residual
    over tolerance, [n, g, g]}, luma gain, luma offset, colour shift [n, 2])."""
    P, O, out = fine_planes(rec), fine_planes(obs), {}
    k3 = np.ones((3, 3), np.uint8)
    gain = off = None
    for name in FINE_CELLS:
        r, g, o = _fit(P[name], O[name])
        if name == "Y":
            gain, off = g, o
        for grid in sorted({x[1] for x in TESTS if x[0] == name}, reverse=True):
            f = P[name].shape[1] // grid
            x, rf = _pool(P[name].astype(np.float32), f), _pool(r, f)
            edge = np.stack([cell_gradient(a) for a in x])
            step = np.abs(np.diff(x, axis=0, prepend=x[:1]))
            step = np.maximum(step, np.concatenate([step[1:], step[-1:]]))
            allowed = A + KG * edge + KM * np.stack([cv2.dilate(a, k3) for a in step])
            for t in FRAMES:
                out[(name, grid, t)] = np.abs(_window_mean(rf, t)) / allowed
    shift = np.stack([O[c].mean((1, 2)) - P[c].mean((1, 2)) for c in "UV"], axis=1)
    return out, gain, off, shift


def noise(q):
    """A copy's own level in one test: its root mean square, strong values cut."""
    return max(NOISE_MIN, float(np.sqrt((np.minimum(q, 5 * q.mean() + 1e-6) ** 2).mean())))


def load_fine_rule(path=FINE_RULE):
    with open(path) as f:
        return json.load(f)


def fine_report(rec, obs, pairs, rule):
    """Matched frame pairs judged. Returns (altered, adjusted, worst): per
    altered frame its number k, the changed areas [x1, y1, x2, y2] as shares of
    the picture, what changed ("luma", "colour") and how far over the limit."""
    if not pairs:
        return [], [], 0.0
    i, j = np.array(pairs).T
    Q, gain, off, shift = fine_tests(np.asarray(rec)[i], np.asarray(obs)[j])
    n, fine = len(i), max(FINE_CELLS.values())
    mask, over, what = np.zeros((n, fine, fine), bool), np.zeros(n), [set() for _ in range(n)]
    for test, q in Q.items():
        times, cap = rule["tests"]["%s%d x%d" % test]
        limit = min(times * noise(q), cap)
        hit = q > limit
        f = fine // q.shape[1]
        over = np.maximum(over, q.reshape(n, -1).max(1) / limit)
        for k in np.flatnonzero(hit.reshape(n, -1).any(1)):
            mask[k] |= np.kron(hit[k], np.ones((f, f), bool))
            what[k].add("luma" if test[0] == "Y" else "colour")
    altered, adjusted = [], []
    for k in range(n):
        if what[k]:
            _, _, st, _ = cv2.connectedComponentsWithStats(mask[k].astype(np.uint8), connectivity=8)
            altered.append({"k": int(i[k]), "obs": int(j[k]), "changed": sorted(what[k]),
                            "over_limit": round(float(over[k]), 2),
                            "areas": [[round(float(v) / fine, 4) for v in (x, y, x + w, y + h)]
                                      for x, y, w, h, _ in st[1:].tolist()]})
        if abs(gain[k] - 1) > rule["gain_tol"] or abs(off[k]) > rule["offset_tol"] \
                or np.abs(shift[k]).max() > rule["colour_tol"]:
            adjusted.append({"k": int(i[k]), "obs": int(j[k]), "gain": round(float(gain[k]), 3),
                             "offset": round(float(off[k]), 1),
                             "colour_shift": [round(float(v), 1) for v in shift[k]]})
    return altered, adjusted, float(over.max())
