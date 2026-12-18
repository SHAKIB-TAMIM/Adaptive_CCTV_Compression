#!/usr/bin/env python3
"""
The dashboard's live picture: the frame made small, the regions and the state
drawn on it, as a base64 JPEG. Shown only, never stored.

Drawing on the small picture and OpenCV's JPEG encoder take a quarter of the
time of drawing at full size, shrinking and encoding with PIL (1080p). The
picture is three quarters of the camera's size, at least 640 and at most 960
pixels wide (until 2026-12-17 without the upper bound: 1440 at 1080p).
"""

import base64

import cv2

from temporal_policy import STATE_ALERT, STATE_CRITICAL, STATE_NORMAL

MIN_WIDTH, MAX_WIDTH, QUALITY = 640, 960, 82
BADGE = {STATE_NORMAL: (0, 180, 0), STATE_ALERT: (0, 165, 255), STATE_CRITICAL: (0, 0, 220)}


def preview_size(w, h):
    k = min(max(0.75, MIN_WIDTH / w), MAX_WIDTH / w)
    return int(round(w * k)), int(round(h * k))


def preview_b64(frame, rois, state, risk):
    """frame: BGR, not modified; rois in its coordinates."""
    h, w = frame.shape[:2]
    pw, ph = preview_size(w, h)
    img = cv2.resize(frame, (pw, ph))
    kx, ky = pw / w, ph / h
    for r in rois:
        x1, y1, x2, y2 = (int(round(v * k)) for v, k in zip(r["bbox"], (kx, ky, kx, ky)))
        color = (0, 0, 255) if r.get("priority") == "high" else (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, r.get("priority", "ROI"), (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    cv2.rectangle(img, (8, 8), (180, 34), BADGE[state], -1)
    cv2.putText(img, f"{state.upper()} risk={risk:.2f}", (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    return base64.b64encode(jpg).decode("ascii") if ok else ""
