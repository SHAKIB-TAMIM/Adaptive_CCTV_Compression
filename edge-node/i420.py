#!/usr/bin/env python3
"""
Camera frames (BGR) -> I420, the planes video encoders work on.

Doing this here instead of in ffmpeg saves the encoder process three quarters
of its CPU time when the graphics chip encodes (1080p: 7 instead of 29 ms per
frame), and half the bytes go through the pipe.
"""

import cv2
import numpy as np

# full-range chroma (OpenCV's YCrCb) -> the limited range of I420 video
_CHROMA = np.clip(np.round(128 + (np.arange(256) - 128) * 224 / 255), 0, 255).astype(np.uint8)


def shrink(frame, w, h):
    """Area mean by the largest whole factor, then bilinear. At 1080p -> 854 px
    this takes 2 ms; OpenCV's area filter takes 20 for such a factor."""
    k = min(frame.shape[1] // w, frame.shape[0] // h)
    if k >= 2:
        frame = cv2.resize(frame, (frame.shape[1] // k, frame.shape[0] // k), interpolation=cv2.INTER_AREA)
    if (frame.shape[1], frame.shape[0]) != (w, h):
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
    return frame


class I420:
    """Frames of any size -> I420 at (w, h), both even. OpenCV takes the colour
    of each 2 x 2 block from one of its pixels; here it is their mean, as in
    ffmpeg. The returned array [h * 3 / 2, w] is the converter's own buffer:
    the next call overwrites it."""

    def __init__(self, w, h):
        if w % 2 or h % 2:
            raise ValueError(f"I420 needs an even size, not {w} x {h}")
        self.w, self.h = w, h
        self._out = np.empty((h * 3 // 2, w), np.uint8)
        self._half = np.empty((h // 2, w // 2, 3), np.uint8)
        self._ycc = np.empty_like(self._half)
        self._c = np.empty((h // 2, w // 2), np.uint8)

    def __call__(self, frame):
        frame = shrink(frame, self.w, self.h)
        cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420, dst=self._out)
        cv2.resize(frame, (self.w // 2, self.h // 2), dst=self._half, interpolation=cv2.INTER_AREA)
        cv2.cvtColor(self._half, cv2.COLOR_BGR2YCrCb, dst=self._ycc)
        for plane, channel in zip(self._out[self.h:].reshape(2, self.h // 2, self.w // 2), (2, 1)):
            cv2.LUT(cv2.extractChannel(self._ycc, channel, dst=self._c), _CHROMA, dst=plane)
        return self._out


def to_i420(frame, w, h):
    """One frame, in an array of its own."""
    return I420(w, h)(frame)
