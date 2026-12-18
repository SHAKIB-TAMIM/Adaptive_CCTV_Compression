#!/usr/bin/env python3
"""
Still areas are not sent again.

A fixed camera sends the same wall, road and sky over and over; what changes
there is camera noise and leaves in the wind, and the encoder spends bits on
it. StillHold sits in front of the encoder: a block keeps the pixels last sent
until something in it is new, so the encoder finds nothing to code there.
Everything that IS sent has normal quality; no area is coded worse on purpose.

A block is live (shows the camera picture) while one of these holds:
  object   a detected object's box covers it, whether the object moves or not;
  new      the node's background model (motion_regions, which learns swaying
           trees and noise) sees foreground in it;
  changed  its brightness is off the last sent one by more than a visible step
           (a tenth of the brightness, between STEP_MIN and STEP_MAX grey
           levels), whatever the detector and the background model say;
and for KEEP_S after, at least one more sent frame, so that nothing that has
moved on stays behind in the held picture. When the picture as a whole is new
(motion_regions: lights, a moving camera) all of it is live: holding parts of a
moving view costs more than it saves. The first frame after reset() is sent
whole: call it where the encoder starts a key frame, so that everything is
refreshed at least once per key-frame interval.

A block that has been still for SETTLED frames is sent once more as its running
mean, and key frames take the mean of such blocks too: a single frame would
freeze its own camera noise, which is dear to encode and wrong in every other
frame.

Frames are I420 arrays (height * 3 / 2 rows), the layout the encoders take.
The limits were chosen on the development segments of the G1 scenes (claims
C102).
"""

import cv2
import numpy as np

STEP, STEP_MIN, STEP_MAX = 0.10, 3.0, 12.0     # visible step: share of the block's brightness (+ 1), grey levels
KEEP_S = 0.1                                   # a block stays live this long after its last change
PAD = 8                                        # px around a detected object at the encoded size
SETTLED = 24                                   # frames without a change after which a block is still ...
MEMORY = 8                                     # ... and the memory of its running mean, in frames


class StillHold:
    """apply(yuv, fg, boxes) -> the frame to encode (a view that the next call
    overwrites). .live = share of the picture sent in the last frame."""

    def __init__(self, width, height, fps, step=STEP, step_min=STEP_MIN, step_max=STEP_MAX, keep_s=KEEP_S,
                 pad=PAD, block=None):
        if width % 2 or height % 2:
            raise ValueError(f"I420 needs even sides, got {width}x{height}")
        self.w, self.h = int(width), int(height)
        self.block = b = int(block or (8 if width * height <= 960 * 960 else 16))
        self.bw, self.bh = -(-self.w // b), -(-self.h // b)
        self._pad = (self.bh * b - self.h, self.bw * b - self.w)
        self.step, self.step_min, self.step_max, self.pad = step, step_min, step_max, int(pad)
        self._keep = max(2, int(round(keep_s * fps)))       # frames, the changed one included
        self._held = self._avg = None
        self._fresh = True
        self.live = 1.0

    def reset(self):
        """The next frame starts a key frame: send all of it."""
        self._fresh = True

    def _means(self, y):
        if self._pad != (0, 0):
            y = cv2.copyMakeBorder(y, 0, self._pad[0], 0, self._pad[1], cv2.BORDER_REPLICATE)
        # an area resize by a whole factor is the block mean (rounded to one grey level)
        return cv2.resize(y, (self.bw, self.bh), interpolation=cv2.INTER_AREA).astype(np.float32)

    def _all(self, yuv, mean):
        """Everything new: the picture as it is."""
        self._held, self._avg, self._mean = yuv.copy(), yuv.astype(np.float32), mean
        self._left = np.zeros((self.bh, self.bw), np.int32)
        self._still = np.zeros((self.bh, self.bw), np.int32)
        self._fresh, self.live = False, 1.0
        return self._held

    def _paste(self, src, m, out):
        """src's pixels into out where the block mask m is set (I420 arrays)."""
        h, w, b = self.h, self.w, self.block
        full = cv2.resize(m, (self.bw * b, self.bh * b), interpolation=cv2.INTER_NEAREST)[:h, :w]
        half = cv2.resize(m, (self.bw * b // 2, self.bh * b // 2), interpolation=cv2.INTER_NEAREST)[:h // 2, :w // 2]
        cv2.copyTo(src[:h], full, out[:h])
        # U and V: h/4 rows of the array each, half the size in both directions
        c, d = src[h:].reshape(2, h // 2, w // 2), out[h:].reshape(2, h // 2, w // 2)
        for k in (0, 1):
            cv2.copyTo(c[k], half, d[k])

    def apply(self, yuv, fg=None, boxes=(), whole=False):
        """yuv: I420 uint8 [h*3/2, w]; fg: the background model's foreground at
        any size (non-zero = new); boxes: [x1, y1, x2, y2] at the encoded size;
        whole: all of the picture is new."""
        h, w, b = self.h, self.w, self.block
        yuv = yuv.reshape(h * 3 // 2, w)
        mean = self._means(yuv[:h])
        if self._held is None or whole:
            return self._all(yuv, mean)
        live = cv2.absdiff(mean, self._mean) > np.clip(self.step * self._mean + 1, self.step_min, self.step_max)
        if fg is not None:
            live |= self._blocks(fg)
        for x1, y1, x2, y2 in boxes:
            live[max(0, int(y1) - self.pad) // b:-(-min(h, int(y2) + self.pad) // b),
                 max(0, int(x1) - self.pad) // b:-(-min(w, int(x2) + self.pad) // b)] = True
        self._left = np.where(live, self._keep, np.maximum(self._left - 1, 0))
        m = (self._left > 0).astype(np.uint8)
        self._still = np.where(m > 0, 0, self._still + 1)
        self.live = float(m.mean())
        cv2.accumulateWeighted(yuv, self._avg, 1.0 / MEMORY)
        if self.live:                       # what changes starts its mean anew
            self._paste(yuv.astype(np.float32), m, self._avg)
            self._paste(yuv, m, self._held)
            self._mean = np.where(m > 0, mean, self._mean)
        still = self._still >= SETTLED if self._fresh else self._still == SETTLED
        if still.any():
            avg = cv2.convertScaleAbs(self._avg)
        if self._fresh:                     # a key frame: the picture, its still blocks as their mean
            self._held, self._mean, self.live = yuv.copy(), mean, 1.0
            self._fresh = False
        if still.any():
            self._paste(avg, still.astype(np.uint8), self._held)
            self._mean = np.where(still, self._means(avg[:h]), self._mean)
        return self._held

    def _blocks(self, fg):
        """Blocks that any foreground pixel touches."""
        if fg.shape[0] >= self.bh and fg.shape[1] >= self.bw:
            m = cv2.resize((fg > 0).astype(np.float32), (self.bw, self.bh), interpolation=cv2.INTER_AREA)
            return m > 0
        return cv2.resize((fg > 0).astype(np.uint8), (self.bw, self.bh), interpolation=cv2.INTER_NEAREST) > 0
