#!/usr/bin/env python3
"""
What moves in the picture, without an object detector.

The detector misses about half of the objects at night (claims C37, C99), and
an object it misses used to be stored like empty background. This module finds
moving regions in the picture itself and gives the node three things:

  mask     every pixel that is new against a learned background, at the
           analysed size. still_hold sends these areas in every frame, so a
           missed object is recorded like a detected one.
  regions  the same as boxes.
  movers   moving areas that TRAVEL and that no detection covers: followed for
           MIN_AGE_S, moved at least MIN_TRAVEL of the picture width, mostly in
           one direction, and different from the background by MIN_CONTRAST.
           They raise the state to ALERT (full frame rate), never to CRITICAL.
           Trees in the wind and flicker move on the spot and are not movers.
           Clouds and water do travel: when undetected movers fill more than
           RESTLESS of the recent past, they are the scene and no news, and are
           ignored until that share falls again.

  whole    the picture as a whole is new: more than FLOOD of it changed at once
           (lights, exposure), or the camera itself moves (ViewShift). Then no
           part of it can be called still, and nothing is a mover.

Method: OpenCV's MOG2 background model on the 320 px luma the risk model
already uses, opened and dilated, connected components of at least MIN_AREA of
the picture. The limits were chosen on three CDnet-2014 scenes and one windy
clip (claims C100); those of ViewShift on the development segments of the 14
region-coding scenes (claims C102).
"""

import math

import cv2
import numpy as np

ANALYSIS_LONG = 320            # long side of the analysed luma, as risk_model
HISTORY_S = 33.0               # background model memory (500 frames at 15 fps)
VAR_THRESHOLD = 16             # MOG2 variance threshold (OpenCV's default)
MIN_AREA = 0.001               # smallest region, share of the picture
FLOOD = 0.5                    # more than this changed at once: the whole picture
MAX_REGIONS = 24               # more than this: keep the largest
MIN_AGE_S = 0.4                # a mover has been followed this long ...
MIN_TRAVEL = 0.06              # ... went this far (share of the picture width) ...
MIN_STRAIGHT = 0.5             # ... its net way is at least half of its path ...
MIN_CONTRAST = 20              # ... and it differs this much from the background (grey levels)
LOST_S = 0.4                   # a track survives this long without a region
RESTLESS = 0.3                 # share of the recent past with undetected movers ...
RESTLESS_S = 300.0             # ... over this time constant ...
RESTLESS_WARM_S = 60.0         # ... judged from this much history on
VIEW_CHECK_S = 0.5             # camera movement: look this often ...
VIEW_REF_S = 20.0              # ... against a reference picture at most this old
VIEW_CORNERS, VIEW_APART = 100, 20   # corners followed, analysed px between them: the strongest
                               # ones may all be on the people in front of a plain wall
VIEW_STILL_PX = 0.3            # a corner that moved less (analysed px) stands still
VIEW_STILL = 0.10              # fewer standing still than this ...
VIEW_MOVE_PX = 1.2             # ... and half of them moved further than this: the camera moves
VIEW_CALM_S = 2.0              # still for this long: the camera is fixed again


class ViewShift:
    """Does the camera move? Follows corners of a reference picture: before a
    fixed camera many of them stand still even in a crowd or in wind; when the
    camera pans, zooms or drives, none do. A mast that trembles by a fraction
    of a pixel is still a fixed camera. A camera that was pushed counts as
    fixed again once its new view has been still for VIEW_CALM_S."""
    LK = dict(winSize=(15, 15), maxLevel=2,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    def __init__(self, fps):
        self._every = max(1, int(round(VIEW_CHECK_S * fps)))
        self._calm_n = max(1, int(round(VIEW_CALM_S * fps / self._every)))
        self._ref_n = max(1, int(round(VIEW_REF_S * fps / self._every)))
        self._n, self._ref, self._pts, self._age, self._calm = 0, None, None, 0, 0
        self.moving, self.still, self.way = False, 1.0, 0.0

    def _refer(self, small):
        self._ref, self._age = small.copy(), 0
        self._pts = cv2.goodFeaturesToTrack(small, VIEW_CORNERS, 0.005, VIEW_APART)

    def update(self, small):
        """small: the analysed luma, every frame. Returns True while moving."""
        self._n += 1
        if self._ref is None:
            self._refer(small)
        elif self._n % self._every == 0:
            self._age += 1
            if self._pts is None or len(self._pts) < 10:   # nothing to follow (dark, blank)
                self._refer(small)
                return self.moving
            new, ok, _ = cv2.calcOpticalFlowPyrLK(self._ref, small, self._pts, None, **self.LK)
            way, ok = np.hypot(*(new - self._pts)[:, 0].T), ok[:, 0] > 0
            self.still = float(np.mean(ok & (way < VIEW_STILL_PX)))
            self.way = float(np.median(way[ok])) if ok.any() else float("inf")
            if self.still < VIEW_STILL and self.way >= VIEW_MOVE_PX:
                self.moving, self._calm = True, 0
                self._refer(small)
            else:
                self._calm += 1
                if self._calm >= self._calm_n:
                    self.moving = False
                if self._age >= self._ref_n:
                    self._refer(small)
        return self.moving


class _Track:
    __slots__ = ("box", "c0", "c", "path", "t0", "seen", "contrast")

    def __init__(self, box, c, t, contrast):
        self.box, self.c0, self.c, self.path, self.t0, self.seen = box, c, c, 0.0, t, t
        self.contrast = contrast


def _touch(a, b, slack):
    return not (a[2] + slack < b[0] or b[2] + slack < a[0] or a[3] + slack < b[1] or b[3] + slack < a[1])


def uncovered(boxes, rois, share=0.5):
    """The boxes of which less than `share` lies inside any one of the rois."""
    out = []
    for b in boxes:
        area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        inside = max((max(0, min(b[2], r["bbox"][2]) - max(b[0], r["bbox"][0]))
                      * max(0, min(b[3], r["bbox"][3]) - max(b[1], r["bbox"][1])) for r in rois), default=0)
        if inside < share * area:
            out.append(b)
    return out


class MotionRegions:
    """update(gray, rois) once per analysed frame; then .regions and .movers
    hold boxes [x1, y1, x2, y2] in the coordinates of `gray`, .mask the new
    pixels at the analysed size, .whole whether all of the picture is new."""

    def __init__(self, fps, var_threshold=VAR_THRESHOLD):
        self.fps = float(fps)
        self.mog = cv2.createBackgroundSubtractorMOG2(history=max(30, int(round(HISTORY_S * fps))),
                                                      varThreshold=var_threshold, detectShadows=False)
        self._k = np.ones((3, 3), np.uint8)
        self._tracks, self._n = [], 0
        self.share = 0.0               # recent share of frames with an undetected mover
        self.regions, self.movers = [], []
        self.mask = None               # what is new, at the analysed size (non-zero = new)
        self.view = ViewShift(fps)
        self.whole = self.restless = False

    def update(self, gray, rois=(), small=None):
        """rois: the node's detections ({"bbox": ...}); small: the 320 px luma
        if the caller already has it. Returns the regions."""
        h, w = gray.shape[:2]
        if small is None:
            k = ANALYSIS_LONG / max(w, h)
            small = gray if k >= 1 else cv2.resize(
                gray, (max(2, int(round(w * k))), max(2, int(round(h * k)))), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape
        fg = self.mog.apply(small)
        self._n += 1
        t = self._n / self.fps
        self.mask = cv2.dilate(cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._k), self._k)
        fg = cv2.dilate(self.mask, self._k)
        self.whole = self.view.update(small) or cv2.countNonZero(fg) > FLOOD * sw * sh
        if self.whole:
            self.mask[:] = 255
            self._tracks = []
            self.regions, self.movers = [[0, 0, w, h]], []
            return self.regions
        n, lab, st, cen = cv2.connectedComponentsWithStats(fg, connectivity=8)
        keep = (st[:, 4] >= MIN_AREA * sw * sh).astype(np.uint8)
        keep[0] = 0
        self.mask = cv2.bitwise_and(self.mask, self.mask, mask=keep[lab])
        comp = [(int(st[i, 4]), (int(st[i, 0]), int(st[i, 1]), int(st[i, 0] + st[i, 2]), int(st[i, 1] + st[i, 3])),
                 (float(cen[i, 0]), float(cen[i, 1]))) for i in range(1, n) if st[i, 4] >= MIN_AREA * sw * sh]
        comp = sorted(comp, reverse=True)[:MAX_REGIONS]
        diff = cv2.absdiff(small, self.mog.getBackgroundImage()) if comp else None
        self._follow([(b, c, self._contrast(diff, fg, b)) for _, b, c in comp], t, sw)
        fx, fy = w / sw, h / sh

        def up(b):
            return [int(b[0] * fx), int(b[1] * fy), min(w, math.ceil(b[2] * fx)), min(h, math.ceil(b[3] * fy))]
        self.regions = [up(b) for _, b, _ in comp]
        movers = uncovered([up(tr.box) for tr in self._tracks if tr.seen == t and self._travels(tr, t, sw)], rois)
        self.share += (bool(movers) - self.share) * max(1.0 / self._n, 1.0 / (RESTLESS_S * self.fps))
        self.restless = t >= RESTLESS_WARM_S and self.share > RESTLESS
        self.movers = [] if self.restless else movers
        return self.regions

    @staticmethod
    def _contrast(diff, fg, b):
        part = (slice(b[1], b[3]), slice(b[0], b[2]))
        return cv2.mean(diff[part], mask=fg[part])[0]

    def _follow(self, comp, t, sw):
        """Each region continues the nearest track it touches (largest first)."""
        free = list(self._tracks)
        for box, c, contrast in comp:
            near = [(math.hypot(tr.c[0] - c[0], tr.c[1] - c[1]), k) for k, tr in enumerate(free)
                    if _touch(tr.box, box, 4)]
            d, k = min(near) if near else (math.inf, None)
            if d < sw / 3:                 # a longer jump is another object
                tr = free.pop(k)
                tr.box, tr.c, tr.path, tr.seen, tr.contrast = box, c, tr.path + d, t, contrast
            else:
                self._tracks.append(_Track(box, c, t, contrast))
        self._tracks = [tr for tr in self._tracks if t - tr.seen <= LOST_S]

    @staticmethod
    def _travels(tr, t, sw):
        net = math.hypot(tr.c[0] - tr.c0[0], tr.c[1] - tr.c0[1])
        return (t - tr.t0 >= MIN_AGE_S and tr.contrast >= MIN_CONTRAST and net >= MIN_TRAVEL * sw
                and net >= MIN_STRAIGHT * tr.path)
