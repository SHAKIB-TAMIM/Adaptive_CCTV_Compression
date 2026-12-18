#!/usr/bin/env python3
"""
A camera that comes back. A capture that has lost its network camera never delivers
again by itself, so the node opens it anew; a camera that is off when the node starts
is tried until it answers. A video file that has ended stays ended.
"""

import time

LOST_S = 5.0                    # without a picture before the camera is opened again
RETRY_S, RETRY_MAX_S = 10.0, 60.0       # then after these times, doubled up to the second


class CameraSource:
    """source: device number, address or file; open_: the node's way to open it
    (cv2.VideoCapture). read() gives a picture or None; all pictures have the size
    of the first one."""

    def __init__(self, source, open_, name="camera"):
        try:
            source = int(source)
        except ValueError:
            pass
        self.source, self._open, self.name = source, open_, name
        self.live = isinstance(source, int) or "://" in source or source.startswith("/dev/")
        self.cap, self.size = open_(source), None
        self._since, self._wait, self._lost = None, LOST_S, False

    def is_open(self):
        return self.cap.isOpened()

    def read(self):
        ok, frame = self.cap.read()
        if ok and frame is not None:
            if self._lost:
                print(f"[{self.name}] the camera is back")
            self._since, self._wait, self._lost = None, LOST_S, False
            size = frame.shape[1], frame.shape[0]
            self.size = self.size or size
            if size != self.size:                           # a phone that was turned meanwhile
                import cv2
                frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
            return frame
        now = time.monotonic()
        self._since = self._since or now
        if self.live and now - self._since >= self._wait:
            if not self._lost:
                print(f"[{self.name}] no picture from {self.source}; trying again")
            self.cap.release()
            self.cap = self._open(self.source)
            self._wait = min(2 * self._wait, RETRY_MAX_S) if self._lost else RETRY_S
            self._since, self._lost = time.monotonic(), True
        return None

    def first(self, running):
        """The first picture; from a live camera as long as running() says so."""
        frame = self.read()
        while frame is None and self.live and running():
            time.sleep(0.2)
            frame = self.read()
        return frame

    def release(self):
        self.cap.release()
