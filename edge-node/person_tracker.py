"""
person_tracker.py: a number for every person in the picture of one camera.

Position decides. A person is looked for where the last positions lead (constant
speed); the nearest fitting box gets the person's number, and no number stands on two
people at once. Distances count in heights of the person, so near and far people are
treated alike. A person who is hidden keeps the number for KEEP_S seconds. Of two boxes
that the detector puts on one person the larger counts. A box gets its number on the
second sighting, which leaves most false detections without one.

Evaluated by evaluation/person_tracking.py, which also chose the constants (on its
development clips). The number says nothing about who the person is, and a person who
comes back later or appears on another camera gets a new one.

Replaces the comparison of colours in reid_tracker.py (until 2026-12-17), which gave
everybody the same number.
"""
import numpy as np

KEEP_S = 8.0          # a person not seen for longer is forgotten
NEW_REACH = 5.0       # heights per second that a person just seen may have moved ...
REACH = 0.5           # ... and that a person may deviate from the expected position
SLACK = 0.25          # heights, at any time: the boxes themselves are not steady
SIZE = 0.5            # cost of a box twice as high (or half as high)
SPEED_GAIN = 0.5      # share of the newly measured speed
DOUBLE = 0.5          # two boxes that overlap more (IoU) are one person


class PersonTracker:
    def __init__(self, keep_s=KEEP_S):
        self.keep_s = keep_s
        self.next_number = 1
        self.t = None
        self._clear()

    def _clear(self):
        self.box = np.zeros((0, 4))          # centre x, centre y, width, height
        self.speed = np.zeros((0, 2))        # pixels per second
        self.seen = np.zeros(0)              # time of the last sighting
        self.hits = np.zeros(0, int)
        self.number = np.zeros(0, int)       # 0: seen once, no number yet

    def update(self, boxes, t):
        """boxes: [x1, y1, x2, y2] of the people detected at time t (seconds). Returns a
        number for each box; None for a person seen for the first time and for a second
        box on the same person."""
        if self.t is not None and t < self.t:
            self._clear()                    # the clock was set back
        self.t = t
        every = np.asarray(boxes, float).reshape(-1, 4)
        one = _without_doubles(every)
        b = every[one]
        new = np.column_stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                               np.maximum(b[:, 2] - b[:, 0], 1), np.maximum(b[:, 3] - b[:, 1], 1)])
        alive = t - self.seen <= self.keep_s
        for k in ("box", "speed", "seen", "hits", "number"):
            setattr(self, k, getattr(self, k)[alive])
        mine = self._assign(new, t)                                     # row of each box, -1: nobody
        old, rows = np.flatnonzero(mine >= 0), mine[mine >= 0]
        dt = np.maximum(t - self.seen[rows], 1e-3)[:, None]
        measured = (new[old, :2] - self.box[rows, :2]) / dt
        first = (self.hits[rows] == 1)[:, None]
        self.speed[rows] = np.where(first, measured, self.speed[rows] + SPEED_GAIN * (measured - self.speed[rows]))
        self.box[rows], self.seen[rows] = new[old], t
        self.hits[rows] += 1
        for r in rows[self.number[rows] == 0]:
            self.number[r] = self.next_number
            self.next_number += 1
        fresh = np.flatnonzero(mine < 0)
        out = [None] * len(every)
        for i, r in zip(one[old], rows):
            out[i] = int(self.number[r])
        n = len(fresh)
        self.box = np.vstack([self.box, new[fresh]])
        self.speed = np.vstack([self.speed, np.zeros((n, 2))])
        self.seen = np.concatenate([self.seen, np.full(n, float(t))])
        self.hits = np.concatenate([self.hits, np.ones(n, int)])
        self.number = np.concatenate([self.number, np.zeros(n, int)])
        return out

    def shift(self, dx, dy):
        """The camera has turned: everything in the picture moved by (dx, dy) pixels."""
        self.box[:, :2] += (dx, dy)

    def _assign(self, new, t):
        """For each new box the row of the person it belongs to, or -1."""
        mine = np.full(len(new), -1)
        if not len(new) or not len(self.box):
            return mine
        dt = t - self.seen
        where = self.box[:, :2] + self.speed * dt[:, None]
        height = np.sqrt(self.box[:, 3][:, None] * new[:, 3][None])
        far = np.hypot(where[:, 0][:, None] - new[:, 0][None], where[:, 1][:, None] - new[:, 1][None]) / height
        size = np.abs(np.log2(self.box[:, 3][:, None] / new[:, 3][None]))
        reach = SLACK + np.where(self.hits == 1, NEW_REACH, REACH) * dt
        cost = far + SIZE * size
        cost[(far > reach[:, None]) | (size > 1)] = np.inf
        # the closest pair first; each person and each box once
        for k in np.argsort(cost, axis=None):
            r, i = divmod(int(k), len(new))
            if not np.isfinite(cost[r, i]):
                break
            if mine[i] < 0 and not (mine == r).any():
                mine[i] = r
        return mine


def _without_doubles(b):
    """Rows of the boxes that no larger one covers."""
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    keep = []
    for i in np.argsort(-area, kind="stable"):
        if not any(_iou(b[i], b[k]) > DOUBLE for k in keep):
            keep.append(i)
    return np.array(sorted(keep), int)


def number_people(rois, found, tracker, t):
    """Writes the numbers of the people just detected (found) on these detections and on the
    node's boxes (rois) as "track_id". A box for which nobody was detected this time loses
    its number."""
    people = [r for r in found if r.get("class") == 0]
    numbers = tracker.update([r["bbox"] for r in people], t)
    for r in rois:
        r.pop("track_id", None)
    for person, n in zip(people, numbers):
        box, person["track_id"] = person["bbox"], n
        free = [r for r in rois if r.get("priority") == "high" and "track_id" not in r]
        best = max(free, key=lambda r: _iou(r["bbox"], box), default=None)
        if n is not None and best is not None and _iou(best["bbox"], box) > 0.3:
            best["track_id"] = n


def _iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)
