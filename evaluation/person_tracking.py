#!/usr/bin/env python3
"""
Does the node give a person one number, and a number one person?

Footage: ADOC v1.1 "A Day on Campus" (Mantini, Li & Shah, ACCV 2020), 2048 x 1536,
3 pictures per second, a campus walkway with up to ~130 people in view. Its event
tracks (low_mot_part<N>.csv) carry an identity for every person who does something
rarer than walking (on a bike, with a suitcase, on the grass, ...); the walking people
around them have none, so they can confuse the tracker but cannot be counted.

  DEV   6 five-minute clips: part 1 (evening) and part 4
  TEST  13 clips: part 4, every 6th clip, and two of part 3 (morning), none of them DEV

Detections are the node's own (YOLOv8n, ONNX Runtime, dark pictures enhanced), one per
camera picture: 3 per second, where the node has 5. The annotated boxes include the bike
or the cart, the detector's do not: a detection belongs to an annotated person when at
least 70 % of it lies in the annotated box and covers at least 30 % of that box. Numbers
are compared on the matched boxes only.

  --stage detect   detections and the old descriptor of every person, cached
  --stage dev      old and new tracker on DEV
  --stage test     both once on TEST

Measures (per person = annotated track with at least 5 matched boxes):
  kept     share of a person's boxes that carry the person's main number
  pure     share of a number's boxes (on annotated persons) that are its main person's
  IDF1     2 IDTP / (matched boxes + numbered matched boxes), IDTP from the best
           one-to-one assignment of numbers to persons (Ristani et al. 2016)
  switches changes of a person's number, per minute of that person in view
  shared   share of pictures in which one number stands on two people at once

Usage: python3 evaluation/person_tracking.py --stage detect --out experiments/person_tracking_20261218
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "edge-node"), str(ROOT / "evaluation")]
DATA = ROOT / "experiments/adoc_24h_20261211/data"
CLIP, FPS = 900, 3.0
DEV = [(1, 3), (1, 6), (1, 9), (4, 12), (4, 26), (4, 48)]
TEST = [(4, i) for i in range(3, 72, 6)] + [(3, 43), (3, 67)]
TEST = [c for c in TEST if c not in DEV and c != (4, 21)]          # 4_021: two persons, 95 boxes
NOT_ONE_PERSON = {"group of people", "truck on walkway", "golf cart on walkway", "having a conversation",
                  "crowd gathering", "camera overexposure", "dog", "bag left behind", "bird flying"}


def iou(a, b):
    """IoU of every box of a (n, 4) with every box of b (m, 4)."""
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def old_descriptor(crop):
    """Colour histograms, gradient histogram and stripe colours of a person, as
    edge-node/reid_tracker.py computed them until 2026-12-17 (60 numbers)."""
    import cv2
    if crop.size == 0 or min(crop.shape[:2]) < 10:
        return None
    p = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_AREA)
    unit = lambda v: v / max(1e-6, np.linalg.norm(v))
    hsv, gray = cv2.cvtColor(p, cv2.COLOR_BGR2HSV), cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    colour = np.concatenate([cv2.calcHist([hsv], [c], None, [n], [0, m]).flatten()
                             for c, n, m in ((0, 16, 180), (1, 8, 256), (2, 8, 256))])
    mag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    edges = np.histogram(mag.flatten(), bins=16, range=(0, 255))[0].astype(np.float32)
    stripes = np.array([v for i in range(4) for v in cv2.mean(p[32 * i:32 * (i + 1)])[:3]], np.float32)
    return unit(np.concatenate([unit(colour), unit(edges), unit(stripes)]))


class OldTracker:
    """The rule of reid_tracker.py until 2026-12-17: the most similar of everybody seen in
    the last 30 s, if the cosine similarity is at least 0.55; otherwise somebody new."""

    def __init__(self):
        self.seen, self.next = {}, 1                  # number -> [descriptor, last time]

    def match(self, v, t):
        if not v.any():
            return None
        n, s = max(((n, float(v @ f)) for n, (f, _) in self.seen.items()), key=lambda q: q[1], default=(0, 0.0))
        if s < 0.55:
            n, self.next = self.next, self.next + 1
            self.seen[n] = [v, t]
        else:
            f = 0.7 * self.seen[n][0] + 0.3 * v
            self.seen[n] = [f / max(1e-6, np.linalg.norm(f)), t]
        return n

    def prune(self, t):
        self.seen = {n: q for n, q in self.seen.items() if q[1] >= t - 30}


def detect(out, clips):
    import cv2
    import risk_features as rf
    from detector import create_detector
    det = create_detector("yolo-onnx", str(ROOT / "models/yolov8n.pt"))
    (out / "dets").mkdir(parents=True, exist_ok=True)
    for part, c in clips:
        dst = out / "dets" / f"part{part}_{c:03d}.npz"
        if dst.exists():
            continue
        t0, cap = time.time(), cv2.VideoCapture(str(DATA / f"part{part}.avi"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, c * CLIP)
        assert int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == c * CLIP
        idx, box, feat = [], [], []
        for f in range(CLIP):
            ok, frame = cap.read()
            if not ok:
                break
            for d in rf.live_detect(det, frame, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)):
                if d["class"] != 0:
                    continue
                x1, y1, x2, y2 = d["bbox"]
                v = old_descriptor(frame[max(0, y1):y2, max(0, x1):x2])
                idx.append(f), box.append(d["bbox"]), feat.append(np.zeros(60) if v is None else v)
        np.savez_compressed(dst, frame=np.array(idx), box=np.array(box), feat=np.array(feat, np.float32))
        print(f"part{part}_{c:03d}: {len(idx)} persons in {time.time() - t0:.0f} s", flush=True)


def persons(part, c):
    """{picture: (boxes, identities)} of the annotated persons. Two tracks that lie on the
    same person (IoU >= 0.7 in most of their common pictures) count as one."""
    rows = defaultdict(list)
    with open(DATA / f"low_mot_part{part}.csv") as fh:
        for r in csv.reader(fh):
            f = int(r[0]) - c * CLIP
            if 0 <= f < CLIP and r[7] not in NOT_ONE_PERSON:
                x, y, w, h = (float(v) for v in r[2:6])
                rows[f].append((int(r[1]), [x, y, x + w, y + h]))
    same, both = Counter(), Counter()
    for L in rows.values():
        o = iou(np.array([b for _, b in L]), np.array([b for _, b in L]))
        for i in range(len(L)):
            for j in range(i):
                k = (min(L[i][0], L[j][0]), max(L[i][0], L[j][0]))
                both[k] += 1
                same[k] += o[i, j] >= 0.7
    alias = {}
    for (lo, hi), n in both.items():
        if same[lo, hi] > n / 2:
            alias[hi] = alias.get(lo, lo)
    out = {}
    for f, L in rows.items():
        d = {}
        for t, b in L:
            d.setdefault(alias.get(t, t), b)
        out[f] = (np.array(list(d.values())), list(d))
    return out


def fit(gt, det):
    """The share of every annotated box (n) that every detection (m) covers; 0 where less
    than 70 % of the detection lies in it or less than 30 % of the annotated box is covered."""
    x1, y1 = np.maximum(gt[:, None, 0], det[None, :, 0]), np.maximum(gt[:, None, 1], det[None, :, 1])
    x2, y2 = np.minimum(gt[:, None, 2], det[None, :, 2]), np.minimum(gt[:, None, 3], det[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: np.maximum((r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1]), 1e-9)
    o = inter / area(gt)[:, None]
    return np.where((inter >= 0.7 * area(det)[None]) & (o >= 0.3), o, 0.0)


def match(gid, gb, box, num, last):
    """{annotated person: index of the box}. As in CLEAR MOT (Bernardin and Stiefelhagen
    2008) a person stays with the number of the picture before while a box with that
    number still fits; the others are matched best first, each box once."""
    if not len(gb) or not len(box):
        return {}, {}
    o, out = fit(gb, box), {}
    fits = {g: {int(num[j]) for j in np.flatnonzero(o[i]) if num[j]} for i, g in enumerate(gid)}
    for i, g in enumerate(gid):
        same = [j for j in np.flatnonzero(o[i] > 0) if num[j] and num[j] == last.get(g)]
        if same:
            out[g] = same[0]
            o[i], o[:, same[0]] = 0, 0
    while o.max() > 0:
        i, j = np.unravel_index(o.argmax(), o.shape)
        out[gid[i]] = j
        o[i], o[:, j] = 0, 0
    return out, fits


def numbers_old(D, t0):
    """The tracker as it was: every person on its own, against everybody seen so far."""
    tr, out = OldTracker(), []
    for f in range(CLIP):
        t = t0 + f / FPS
        out += [tr.match(D["feat"][i], t) for i in np.flatnonzero(D["frame"] == f)]
        tr.prune(t)
    return out


def numbers_new(D, t0, **kw):
    from person_tracker import PersonTracker
    tr, out = PersonTracker(**kw), []
    for f in range(CLIP):
        out += tr.update(D["box"][D["frame"] == f], t0 + f / FPS)
    return out


def score(clips, dets, numbers, min_boxes=5):
    """The measures over all clips; a person counts once, whatever the length of the stay."""
    from scipy.optimize import linear_sum_assignment
    kept, pure, switches, minutes, shared, pictures, idtp, idn, boxes, seen, unnumbered = [], [], 0, 0.0, 0, 0, 0, 0, 0, 0, 0
    for (part, c) in clips:
        D, N = dets[part, c], np.array([n or 0 for n in numbers[part, c]])
        G = persons(part, c)
        for f in range(CLIP):
            n = N[(D["frame"] == f) & (N > 0)]
            pictures += len(n) > 1
            shared += len(n) > len(set(n))
        seq, last, over = defaultdict(list), {}, Counter()
        for f, (gb, gid) in sorted(G.items()):
            k = np.flatnonzero(D["frame"] == f)
            seen += len(gid)
            found, fits = match(gid, gb, D["box"][k], N[k], last)
            for g, j in found.items():
                seq[g].append((f, int(N[k[j]])))
                last[g] = int(N[k[j]]) or last.get(g)
            over.update((g, n) for g, ns in fits.items() for n in ns)
        seq = {g: s for g, s in seq.items() if len(s) >= min_boxes}
        C, owner = Counter(), defaultdict(Counter)
        for g, s in seq.items():
            ns = [n for _, n in s if n]
            unnumbered += len(s) - len(ns)
            kept.append(Counter(ns).most_common(1)[0][1] / len(s) if ns else 0.0)
            switches += sum(a != b for a, b in zip(ns, ns[1:]))
            minutes += (s[-1][0] - s[0][0] + 1) / FPS / 60
            boxes += len(s)
            for n in ns:
                C[g, n] += 1
                owner[n][g] += 1
        pure += [max(o.values()) / sum(o.values()) for o in owner.values()]
        idn += sum(C.values())
        gs, ns = sorted({g for g, _ in C}), sorted({n for _, n in C})
        M = np.array([[over[g, n] for n in ns] for g in gs])          # boxes that fit, matched or not
        if M.size:
            idtp += M[linear_sum_assignment(-M)].sum()
    r = lambda v: round(100 * float(v), 1)
    return {"persons": len(kept), "boxes": boxes, "annotated_boxes": seen, "kept": r(np.mean(kept)),
            "kept_median": r(np.median(kept)), "numbers": len(pure), "pure": r(np.mean(pure)),
            "IDF1": r(2 * idtp / (boxes + idn)), "switches_per_min": round(switches / minutes, 2),
            "shared": r(shared / max(pictures, 1)), "boxes_without_number": r(unnumbered / boxes)}


def load(out, clips):
    return {k: dict(np.load(out / "dets" / f"part{k[0]}_{k[1]:03d}.npz")) for k in clips}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["detect", "dev", "test"], required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.stage == "detect":
        return detect(a.out, DEV + TEST)
    clips = DEV if a.stage == "dev" else TEST
    if a.stage == "test" and (a.out / "test.json").exists():
        raise SystemExit("the test has run already: " + str(a.out / "test.json"))
    dets = load(a.out, clips)
    R = {}
    for name, fn in (("old", numbers_old), ("new", numbers_new)):
        t = time.time()
        num = {k: fn(d, 1000.0 * i) for i, (k, d) in enumerate(dets.items())}
        R[name] = dict(score(clips, dets, num), ms_per_picture=round(1000 * (time.time() - t) / CLIP / len(clips), 2))
        print(name, R[name], flush=True)
    (a.out / f"{a.stage}.json").write_text(json.dumps({"clips": clips, **R}, indent=1))


if __name__ == "__main__":
    main()
