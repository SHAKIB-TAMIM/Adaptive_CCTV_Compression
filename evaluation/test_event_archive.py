#!/usr/bin/env python3
"""Tests for edge-node/event_archive.py (task 2.17: event evidence as video;
task 4.7: perceptual signatures and the two-tier verifier).

Run: python3 evaluation/test_event_archive.py   (works without pytest)
Needs ffmpeg with libx264. Uses temp dirs; ~30 s.
"""
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "edge-node"))
sys.path.insert(0, HERE)

from event_archive import (CLIP, EVENT, FRAMES, EventArchive, EvidenceRecorder,  # noqa: E402
                           onset_union_seconds, verify_archive, verify_content, verify_onset)
from temporal_policy import TimeWindowBuffer  # noqa: E402
from forensic_chain import collect_event_files, verify_event, write_manifest  # noqa: E402

W, H, FPS = 640, 360, 15


def _frames(n, seed=0):
    rng = np.random.default_rng(seed)
    bg = cv2.GaussianBlur((rng.random((H, W, 3)) * 255).astype(np.uint8), (0, 0), 2)
    obj = cv2.GaussianBlur((rng.random((80, 60, 3)) * 255).astype(np.uint8), (0, 0), 1.5)
    out = []
    for i in range(n):
        f = bg.copy()
        x = 20 + (9 * i) % (W - 80)
        f[140:220, x:x + 60] = obj
        out.append(f)
    return out


def _meta(i):
    return {"frame_id": 1000 + i, "t": 1.0e9 + i / FPS,
            "rois": [{"bbox": [20, 140, 80, 220], "priority": "high"}], "risk": 0.7}


def _archive(d, n_pre, n_post, frames=None, encoder=None, size=(W, H)):
    frames = frames or _frames(n_pre + n_post)
    arc = EventArchive(d, {"event_id": os.path.basename(d), "camera_id": "test"},
                       fps=FPS, size=size, encoder=encoder)
    for i in range(n_pre):
        arc.add(frames[i], _meta(i), "pre")
    for i in range(n_pre, n_pre + n_post):
        arc.add(frames[i], _meta(i), "post")
    arc.close()
    assert arc.join(120), "encode did not finish"
    return arc


def test_round_trip_and_manifest():
    d = os.path.join(tempfile.mkdtemp(prefix="evarc_"), "event_1")
    arc = _archive(d, 30, 20)
    ok, rep = verify_archive(d)
    assert ok, rep
    assert rep["decoded"] == 50 and rep["parts"] == {"pre": 30, "post": 20}, rep
    lines = [json.loads(l) for l in open(os.path.join(d, FRAMES))]
    assert [l["frame_id"] for l in lines] == [1000 + i for i in range(50)]
    assert [l["part"] for l in lines] == ["pre"] * 30 + ["post"] * 20
    ev = json.load(open(os.path.join(d, EVENT)))
    assert ev["status"] == "complete" and ev["frames"] == {"pre": 30, "post": 20}
    man = json.load(open(os.path.join(d, "manifest.json")))
    assert [c["file"] for c in man["chain"]] == sorted([CLIP, EVENT, FRAMES]), man["chain"]
    assert arc.manifest["tip"] == man["tip"]


def test_tampering_with_any_file_is_detected():
    base = os.path.join(tempfile.mkdtemp(prefix="evarc_"), "event_t")
    _archive(base, 20, 10)
    assert verify_event(base)[0]

    def fresh(tag):
        d = base + "_" + tag
        shutil.copytree(base, d)
        return d

    d = fresh("clip")                       # flip one byte in the video
    with open(os.path.join(d, CLIP), "r+b") as f:
        f.seek(os.path.getsize(os.path.join(d, CLIP)) // 2)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([b[0] ^ 0xFF]))
    ok, rep = verify_event(d)
    assert not ok and CLIP in rep["error"], rep

    d = fresh("meta")                       # edit one frame's metadata
    p = os.path.join(d, FRAMES)
    txt = open(p).read().replace('"risk": 0.7', '"risk": 0.1', 1)
    open(p, "w").write(txt)
    ok, rep = verify_event(d)
    assert not ok and FRAMES in rep["error"], rep

    d = fresh("drop")                       # delete the event record
    os.remove(os.path.join(d, EVENT))
    ok, rep = verify_event(d)
    assert not ok and "missing" in rep["error"], rep


def test_overlapping_events_share_frames():
    root = tempfile.mkdtemp(prefix="evarc_")
    fr = _frames(60)
    a = EventArchive(os.path.join(root, "event_a"), {"event_id": "a"}, fps=FPS, size=(W, H))
    for i in range(30):
        a.add(fr[i], _meta(i), "pre")
    b = EventArchive(os.path.join(root, "event_b"), {"event_id": "b"}, fps=FPS, size=(W, H))
    for i in range(10, 40):                 # b's pre-buffer overlaps a's post window
        b.add(fr[i], _meta(i), "pre")
    for i in range(30, 45):
        a.add(fr[i], _meta(i), "post")
    for i in range(40, 60):
        b.add(fr[i], _meta(i), "post")
    a.close()
    b.close()
    assert a.join(120) and b.join(120)
    for d, n in ((a.dir, 45), (b.dir, 50)):
        ok, rep = verify_archive(d)
        assert ok and rep["decoded"] == n, rep


def test_frame_of_other_size_is_resized():
    d = os.path.join(tempfile.mkdtemp(prefix="evarc_"), "event_r")
    fr = _frames(20)
    fr[5] = cv2.resize(fr[5], (W // 2, H // 2))
    _archive(d, 10, 10, frames=fr)
    ok, rep = verify_archive(d)
    assert ok and rep["decoded"] == 20, rep
    cap = cv2.VideoCapture(os.path.join(d, CLIP))
    ok, f = cap.read()
    assert ok and f.shape == (H, W, 3)


def test_failed_encoder_never_blocks_the_loop():
    d = os.path.join(tempfile.mkdtemp(prefix="evarc_"), "event_f")
    t0 = time.time()
    arc = _archive(d, 30, 20, encoder={"codec": "no_such_codec"})
    assert time.time() - t0 < 60
    ev = json.load(open(os.path.join(d, EVENT)))
    assert arc.status == "failed" and ev["status"] == "failed" and ev["error"], ev
    assert not os.path.exists(os.path.join(d, "manifest.json"))
    assert arc._q.empty()                  # queued frames were released


def test_crash_leaves_decodable_prefix():
    """Fragmented MP4: killing the encoder mid-event keeps the complete
    fragments (2 s GOPs) decodable."""
    d = tempfile.mkdtemp(prefix="evarc_crash_")
    arc = EventArchive.__new__(EventArchive)      # only to build the real command line
    arc.fps, arc.w, arc.h = FPS, W, H
    arc.enc = {"codec": "libx264", "crf": 18, "preset": "veryfast", "gop_s": 2.0}
    path = os.path.join(d, CLIP)
    p = subprocess.Popen(arc._cmd(path), stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for f in _frames(75):                         # 2.5 GOPs of 30 frames
        p.stdin.write(f.tobytes())
    p.stdin.flush()
    time.sleep(3)                                 # let the encoder emit fragments
    p.send_signal(signal.SIGKILL)
    p.wait()
    cap = cv2.VideoCapture(path)
    n = 0
    while cap.read()[0]:
        n += 1
    assert n >= 30, f"only {n} frames decodable after a crash"


def _decode_all(path):
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def _encode(frames, path, crf=23, scale=None):
    h, w = frames[0].shape[:2]
    vf = ["-vf", scale] if scale else []
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", *vf, "-c:v", "libx264",
                          "-crf", str(crf), "-preset", "veryfast", "-pix_fmt", "yuv420p", path],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return path


def test_signatures_recorded_per_frame():
    import perceptual_hash as ph
    d = tempfile.mkdtemp()
    try:
        ev = os.path.join(d, "event_sig")
        frames = _frames(30)
        _archive(ev, 20, 10, frames=frames)
        lines = [json.loads(l) for l in open(os.path.join(ev, FRAMES))]
        assert all(ph.decode(l["sig"]).shape == (ph.GRID, ph.GRID) for l in lines)
        assert (ph.decode(lines[7]["sig"]) == ph.frame_signature(frames[7])).all()
        assert json.load(open(os.path.join(ev, EVENT)))["signature"] == ph.VERSION
    finally:
        shutil.rmtree(d)


def test_content_tier_tells_reencoding_from_tampering():
    d = tempfile.mkdtemp()
    try:
        ev = os.path.join(d, "event_ct")
        _archive(ev, 40, 30)
        dec = _decode_all(os.path.join(ev, CLIP))
        assert verify_content(ev)["verdict"] == "exact"
        # benign: re-encode, rescale
        for name, kw in (("crf32", {"crf": 32}), ("half", {"crf": 28, "scale": "scale=320:180"})):
            r = verify_content(ev, clip=_encode(dec, os.path.join(d, name + ".mp4"), **kw))
            assert r["verdict"] == "content_intact", (name, r)
        # black box on frames 10-14, then re-encoded
        bb = [f.copy() for f in dec]
        for k in range(10, 15):
            bb[k][40:120, 300:420] = 0
        r = verify_content(ev, clip=_encode(bb, os.path.join(d, "bb.mp4")))
        assert r["verdict"] == "tampered" and [a["k"] for a in r["content"]["altered"]] == list(range(10, 15))
        # deleted frames 30-34 / inserted copies at 50
        r = verify_content(ev, clip=_encode(dec[:30] + dec[35:], os.path.join(d, "del.mp4")))
        assert r["verdict"] == "tampered" and r["content"]["deleted"] == [[30, 34]], r["content"]
        r = verify_content(ev, clip=_encode(dec[:50] + dec[0:4] + dec[50:], os.path.join(d, "ins.mp4")))
        assert r["verdict"] == "tampered" and r["content"]["inserted"] == [[50, 53]], r["content"]
        # metadata edit, missing manifest
        fj = os.path.join(d, "frames.jsonl")
        lines = open(os.path.join(ev, FRAMES)).read().splitlines()
        x = json.loads(lines[3])
        x["risk"] = 0.01
        lines[3] = json.dumps(x)
        open(fj, "w").write("\n".join(lines) + "\n")
        assert verify_content(ev, overrides={FRAMES: fj})["verdict"] == "tampered"
        os.remove(os.path.join(ev, "manifest.json"))
        assert verify_content(ev)["verdict"] == "unverifiable"
    finally:
        shutil.rmtree(d)


def test_legacy_jpeg_layout_manifest_unchanged():
    d = tempfile.mkdtemp(prefix="evarc_legacy_")
    fr = _frames(3)
    for i in range(2):
        cv2.imwrite(os.path.join(d, f"pre_{i:05d}.jpg"), fr[i])
        json.dump(_meta(i), open(os.path.join(d, f"pre_{i:05d}_meta.json"), "w"))
    cv2.imwrite(os.path.join(d, "post_00000.jpg"), fr[2])
    old_rule = sorted(sum((glob.glob(os.path.join(d, p))
                           for p in ("pre_*.jpg", "pre_*_meta.json", "post_*.jpg")), []))
    assert collect_event_files(d) == old_rule
    write_manifest(d)
    assert verify_event(d)[0]


def _run_recorder(root, onset_frames, n, fps=10, pre_s=3.0, post_s=2.0, max_s=300.0,
                  t0=1.0e9, stall=None, tag=""):
    """The node's call order at `fps`: onset() on an onset frame, then
    frame() for every frame, then the frame joins the pre-event buffer.
    stall = (i, s): the loop stalls s seconds before frame i; frame ids
    start at 1 (as after a node restart), times at t0."""
    small = [np.full((36, 64, 3), (7 * i) % 256, np.uint8) for i in range(n)]
    rec = EvidenceRecorder(root, "cam", pre_s, post_s, fps, max_s=max_s)
    buf = TimeWindowBuffer(pre_s, max_frames=int(2 * pre_s * fps))
    ids = {}
    for i in range(n):
        t = t0 + i / fps + (stall[1] if stall and i >= stall[0] else 0.0)
        meta = {"frame_id": i + 1, "t": t, "rois": [], "risk": 0.9}
        if i in onset_frames:
            ev = {"event_id": f"event{tag}_{i}_cam", "onset_frame_id": i + 1, "onset_t": t,
                  "risk": 0.9}
            ids[ev["event_id"]] = rec.onset(ev, buf, (64, 36), t)
        rec.frame(small[i], meta, t)
        buf.append(t, {"frame": small[i], **meta})
    rec.close()
    assert not rec.join(120), "encode did not finish"
    return ids


def test_verify_onset_slow_loop_and_restart():
    root = tempfile.mkdtemp(prefix="evslow_")
    # onset at 5.0 s, window to 7.0 s; the loop stalls 0.9 s after 6.7 s, so the
    # last frame inside the window is 0.3 s short of its end and the next
    # frame (7.7 s) closes it: the window is covered
    ids = _run_recorder(root, {50}, 100, stall=(68, 0.9))
    ok, rep = verify_onset(root, "event_50_cam")
    assert ok and rep["post_span_s"] == 2.0, rep
    # a second node run into the same directory: frame ids restart at 1, an
    # hour later; its onsets verify on their own frames only
    ids2 = _run_recorder(root, {50}, 100, t0=1.0e9 + 3600, tag="b")
    ok2, rep2 = verify_onset(root, "eventb_50_cam")
    assert ok2 and [a["archive"] for a in rep2["archives"]] == ["eventb_50_cam"], rep2
    assert ids == {"event_50_cam": "event_50_cam"} and ids2 == {"eventb_50_cam": "eventb_50_cam"}
    shutil.rmtree(root)


def test_recorder_coalesces_and_references():
    root = tempfile.mkdtemp(prefix="evrec_")
    # onsets at 10 s and 11 s overlap (one archive); 20 s is apart; 24 s opens
    # a new archive whose pre-window frames (21-22 s) the 20 s archive holds
    ids = _run_recorder(root, {100, 110, 200, 240}, 300)
    assert ids == {"event_100_cam": "event_100_cam", "event_110_cam": "event_100_cam",
                   "event_200_cam": "event_200_cam", "event_240_cam": "event_240_cam"}, ids
    for ev_id in ids:
        ok, rep = verify_onset(root, ev_id)
        assert ok, rep
    ev = json.load(open(os.path.join(root, "event_240_cam", EVENT)))
    # the 24 s onset's 3 s buffer starts at frame 210 (or 211: float rounding of
    # the 3.0 s boundary); the 20 s archive holds frames up to 221 (22.0 s)
    ref = ev["pre_ref"]
    assert ev["format"] == "video-v2" and len(ref) == 1 and ref[0]["archive_id"] == "event_200_cam" \
        and ref[0]["first_frame_id"] in (210, 211) and ref[0]["last_frame_id"] == 221, ref
    assert [o["event_id"] for o in json.load(open(os.path.join(root, "event_100_cam", EVENT)))["onsets"]] \
        == ["event_100_cam", "event_110_cam"]
    # every frame stored once, and stored time = the union of the windows
    fids = [json.loads(l)["frame_id"] for d in sorted(set(ids.values()))
            for l in open(os.path.join(root, d, FRAMES))]
    assert len(fids) == len(set(fids)), "a frame was archived twice"
    total, union, groups = onset_union_seconds([10.0, 11.0, 20.0, 24.0], 3.0, 2.0)
    assert (total, union, groups) == (20.0, 15.0, 2)
    n_arc = len(set(ids.values()))            # each archive adds its inclusive edge frames
    assert abs(len(fids) / 10 - union) <= 2 * n_arc / 10, (len(fids), union, n_arc)


def test_recorder_continues_long_episodes():
    root = tempfile.mkdtemp(prefix="evrec_")
    onsets = set(range(50, 200, 15))            # an onset every 1.5 s for 15 s
    ids = _run_recorder(root, onsets, 260, max_s=4.0)
    dirs = sorted(os.listdir(root))
    assert len(dirs) >= 3 and any("_part" in d for d in dirs), dirs
    for ev_id in ids:
        ok, rep = verify_onset(root, ev_id)
        assert ok, rep
    conts = [json.load(open(os.path.join(root, d, EVENT)))["continues"] for d in dirs if "_part" in d]
    assert all(c in dirs for c in conts), conts


def test_onset_union_seconds():
    assert onset_union_seconds([], 15, 10) == (0, 0.0, 0)
    assert onset_union_seconds([100.0], 15, 10) == (25.0, 25.0, 1)
    assert onset_union_seconds([100.0, 130.0], 15, 10) == (50.0, 50.0, 2)
    assert onset_union_seconds([100.0, 110.0], 15, 10) == (50.0, 35.0, 1)
    assert onset_union_seconds([5.0], 15, 10, start_t=0.0) == (15.0, 15.0, 1)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            try:
                fn()
                print(f"PASS {name} ({time.time() - t0:.1f}s)")
            except Exception as e:
                fails += 1
                print(f"FAIL {name}: {e!r}")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
