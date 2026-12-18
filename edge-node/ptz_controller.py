"""
ptz_controller.py: turns a pan-tilt camera toward a person or a sound.

A camera gets it with a "ptz" entry in configs/cameras.yaml:

  ptz:
    protocol: onvif            # or http (CGI commands "start" and "stop")
    host: 192.168.1.100
    port: 80
    username: admin
    password: ...
    onvif_profile: Profile_1
    settle_s: 1.0              # time a movement takes until its pictures arrive
    half_picture: [0.17, 0.2]  # only for ONVIF cameras without the field-of-view scale:
                               # half a picture as share of the whole turning range
    half_picture_s: 0.8        # only for http: seconds of turning per half picture

Offsets are measured in half pictures: (1, 1) is the upper right corner of the current
picture, as in the ONVIF scale TranslationSpaceFov (PTZ Service Specification, A.3.2).
In the scale that ONVIF uses when none is named, 1 is the camera's whole turning range
(5.7.2.1): until 2026-12-18 a person at the edge of the picture therefore sent the
camera to the end of its range.

Evaluated with a simulated camera only (evaluation/ptz_simulation.py), never with a real
one. A moving camera also costs recording: nothing is held while the picture moves.
"""
import logging
import threading
import time

import requests

from person_tracker import number_people

logger = logging.getLogger("ptz")

FOV_SPACE = "http://www.onvif.org/ver10/tptz/PanTiltSpaces/TranslationSpaceFov"
GENERIC_SPACE = "http://www.onvif.org/ver10/tptz/PanTiltSpaces/TranslationGenericSpace"
FREE = 0.6            # a person may move in the middle of the picture: 60 % of its width and height
SETTLE_S = 1.0
KEEP_S = 3.0          # a person who is followed and not seen for longer is given up


class PtzController:
    def __init__(self, config=None, clock=time.monotonic):
        self.config = config or {}
        self.protocol = self.config.get("protocol", "none")
        self.settle_s = float(self.config.get("settle_s", SETTLE_S))
        self._clock = clock
        self._ready = float("-inf")          # the last movement is over from then on
        self._who, self._seen = None, float("-inf")
        self._path = []                      # (time, offset) of that person since the last turn
        self._ptz, self._space = None, FOV_SPACE
        if self.protocol == "onvif":
            self._init_onvif()

    def _init_onvif(self):
        try:
            from onvif import ONVIFCamera
            cam = ONVIFCamera(self.config.get("host", "192.168.1.100"), self.config.get("port", 80),
                              self.config.get("username", "admin"), self.config.get("password", ""))
            self._ptz = cam.create_ptz_service()
            token = cam.create_media_service().GetProfile(
                {"ProfileToken": self.config.get("onvif_profile", "Profile_1")}).PTZConfiguration.token
            spaces = self._ptz.GetConfigurationOptions({"ConfigurationToken": token}).Spaces
            uris = [s.URI for s in spaces.RelativePanTiltTranslationSpace or []]
            if FOV_SPACE in uris:
                self._space = FOV_SPACE
            elif GENERIC_SPACE in uris and self.config.get("half_picture"):
                self._space = GENERIC_SPACE
            else:
                raise RuntimeError("the camera has no field-of-view scale and the config no half_picture")
            logger.info("[PTZ] ONVIF ready")
        except ImportError:
            logger.warning("[PTZ] onvif-zeep not installed (pip install onvif-zeep): no camera control")
            self.protocol = "none"
        except Exception as e:
            logger.warning(f"[PTZ] ONVIF: no camera control: {e}")
            self.protocol = "none"

    # ── what to look at ──────────────────────────────────────────────────────
    @staticmethod
    def offset(bbox, frame_w, frame_h):
        """The middle of a box in half pictures from the centre: right and up positive."""
        x1, y1, x2, y2 = bbox
        return (x1 + x2) / frame_w - 1.0, 1.0 - (y1 + y2) / frame_h

    def step(self, rois, found, tracker, t, frame_w, frame_h):
        """One pass of the detector: number the people, then perhaps turn. While the camera
        turns, places in the picture mean nothing and nobody is numbered anew; afterwards
        everybody is looked for where the turn has put them."""
        if self._clock() < self._ready:
            return None
        number_people(rois, found, tracker, t)
        turn = self.follow([(r["track_id"], r["bbox"]) for r in rois if "track_id" in r], frame_w, frame_h)
        if turn:
            tracker.shift(-turn[0] * frame_w / 2, turn[1] * frame_h / 2)
        return turn

    def follow(self, people, frame_w, frame_h):
        """people: (number, bbox) of everybody in the picture. Stays with one person while
        that person is seen, otherwise takes the largest (nearest). Turns to where the
        person will be when the turn is over, as soon as that is no longer the middle of
        the picture. Returns the movement asked for, or None."""
        now = self._clock()
        if now < self._ready or not people:          # these pictures are from before the turn
            return None
        box = next((b for n, b in people if n is not None and n == self._who), None)
        if box is None:
            if self._who is not None and now - self._seen <= KEEP_S:
                return None
            self._who, box = max(people, key=lambda p: (p[1][2] - p[1][0]) * (p[1][3] - p[1][1]))
            self._path = []
        self._seen = now
        x, y = self.offset(box, frame_w, frame_h)
        self._path = [q for q in self._path if now - q[0] <= 1.0] + [(now, x, y)]
        t0, x0, y0 = self._path[0]
        if now - t0 >= 0.3:
            x += (x - x0) / (now - t0) * self.settle_s
            y += (y - y0) / (now - t0) * self.settle_s
        return self._turn(x, y) if max(abs(x), abs(y)) > FREE else None

    def look_at(self, x, y):
        """Toward a place in the picture: 0..1 from the left and from the top."""
        x, y = min(max(float(x), 0.0), 1.0), min(max(float(y), 0.0), 1.0)
        pan, tilt = 2 * x - 1, 1 - 2 * y
        return self._turn(pan, tilt) if max(abs(pan), abs(tilt)) > FREE else None

    # ── the movement ─────────────────────────────────────────────────────────
    def _turn(self, pan, tilt):
        self._ready, self._path = self._clock() + self.settle_s, []
        # in a thread of its own: the recording does not wait for the camera's answer
        threading.Thread(target=self.relative_move, args=(pan, tilt), daemon=True).start()
        return pan, tilt

    def relative_move(self, pan=0.0, tilt=0.0):
        """Turn by (pan, tilt) half pictures, right and up positive."""
        try:
            if self.protocol == "onvif":
                return self._onvif_move(pan, tilt)
            if self.protocol == "http":
                return self._http_move(pan, tilt)
        except Exception as e:
            logger.error(f"[PTZ] move: {e}")
        return False

    def _onvif_move(self, pan, tilt):
        if self._space == GENERIC_SPACE:
            kx, ky = self.config["half_picture"]
            pan, tilt = pan * kx, tilt * ky
        r = self._ptz.create_type("RelativeMove")
        r.ProfileToken = self.config.get("onvif_profile", "Profile_1")
        r.Translation = {"PanTilt": {"x": pan, "y": tilt, "space": self._space}}
        self._ptz.RelativeMove(r)
        return True

    def _http_move(self, pan, tilt):
        """The larger of the two turns: start, wait, stop. The other one follows with the
        next call. The stop is sent whatever happens in between."""
        host = self.config.get("host", "192.168.1.100")
        url = self.config.get("http_url", "http://{host}/cgi-bin/ptz.cgi?action={action}&channel=0&code={code}&speed=5")
        right = abs(pan) >= abs(tilt)
        code = ("PanRight" if pan > 0 else "PanLeft") if right else ("TiltUp" if tilt > 0 else "TiltDown")
        try:
            requests.get(url.format(host=host, action="start", code=code), timeout=1)
            time.sleep(min(max(abs(pan), abs(tilt)) * float(self.config.get("half_picture_s", 0.8)), 3.0))
        finally:
            requests.get(url.format(host=host, action="stop", code=code), timeout=1)
        return True
