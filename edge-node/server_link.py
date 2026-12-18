#!/usr/bin/env python3
"""
HTTP posts to the server from a thread of their own: a slow or missing server
must not hold the capture loop (a post in the loop could cost it a second, every
fifth frame). At most MAX_WAITING posts wait; then the oldest that is not an event
is dropped, because the next heat map replaces it anyway. An event is tried again
until the server has it.
"""

import collections
import threading
import time

import requests

MAX_WAITING = 50
RETRY_S = 5.0


class ServerLink:
    def __init__(self, url):
        self.url = url.rstrip("/")
        self.dropped = 0
        self._q, self._cv = collections.deque(), threading.Condition()      # [path, body, keep]
        self._closing = False
        threading.Thread(target=self._run, daemon=True).start()

    def post(self, path, body, keep=False):
        """keep: an event, never dropped."""
        with self._cv:
            if len(self._q) >= MAX_WAITING:
                # the first one may be on its way
                old = next((i for i, x in enumerate(self._q) if i and not x[2]), None)
                if old is None and not keep:
                    self.dropped += 1
                    return
                if old is not None:
                    del self._q[old]
                    self.dropped += 1
            self._q.append([path, body, keep])
            self._cv.notify_all()

    def flush(self, timeout=5.0):
        """At shutdown: True when everything has been sent in time."""
        end = time.monotonic() + timeout
        with self._cv:
            self._closing = True
            self._cv.notify_all()
            while self._q and time.monotonic() < end:
                self._cv.wait(max(0.0, end - time.monotonic()))
            return not self._q

    def _run(self):
        told = False
        while True:
            with self._cv:
                while not self._q:
                    self._cv.wait()
                job = self._q[0]
            try:
                requests.post(self.url + job[0], json=job[1], timeout=2)
                sent, told = True, False
            except Exception as e:
                sent = False
                if not told:
                    print(f"[server] {job[0]} not delivered ({type(e).__name__}); recording goes on")
                    told = True
            with self._cv:
                if not sent and job[2] and not self._closing:
                    self._cv.wait(RETRY_S)
                    continue
                self._q.remove(job)
                self._cv.notify_all()
