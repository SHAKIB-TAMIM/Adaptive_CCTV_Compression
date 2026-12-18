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

from event_archive import (ARCHIVE_ENCODERS, CLIP, EVENT, FRAMES, PACKED, EventArchive,  # noqa: E402
                           EvidenceRecorder, onset_union_seconds, pack, read_frames, verify_archive,
                           verify_content, verify_onset)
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
    """Fragmented MP4: an encoder killed in the middle of an event leaves the complete
    fragments (2 s GOPs) decodable, also in a clip that is being sent."""
    v2 = ARCHIVE_ENCODERS["x264"]
    for name, enc, to in (("v1", None, None), ("v2", v2, None), ("sent", v2, "udp://127.0.0.1:9?pkt_size=1316")):
        d = os.path.join(tempfile.mkdtemp(prefix="evarc_crash_"), name)
        arc = EventArchive(d, {"event_id": name}, fps=FPS, size=(W, H), encoder=enc, send_to=to)
        for i, f in enumerate(_frames(75)):               # 2.5 GOPs of 30 frames
            arc.add(f, {"frame_id": i, "t": i / FPS, "rois": []}, "post")
        time.sleep(3)                                     # let the encoder emit fragments
        pid = subprocess.run(["pgrep", "-f", os.path.join(d, CLIP)], capture_output=True, text=True).stdout.split()
        assert len(pid) == 1, pid
        os.kill(int(pid[0]), signal.SIGKILL)
        arc.close()
        assert arc.join(30) and arc.status != "complete", arc.status
        n = len(_decode_all(os.path.join(d, CLIP)))
        assert n >= 30, f"{name}: only {n} frames decodable after a crash"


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
                  t0=1.0e9, stall=None, tag="", critical=(), open_at=None):
    """The node's call order at `fps`: onset() on an onset frame, then
    frame() for every frame, then the frame joins the pre-event buffer.
    critical: frames at which the state is CRITICAL; open_at: list that gets
    the open archive's id after each frame. stall = (i, s): the loop stalls s seconds before frame i; frame ids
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
        rec.frame(small[i], meta, t, critical=i in critical)
        if open_at is not None:
            open_at.append(rec.recording)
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


def test_window_lasts_as_long_as_critical():
    """Policy v2 stores an event only here, so the clip may not end while the
    state is CRITICAL; also when the episode is longer than one archive."""
    root, seen = tempfile.mkdtemp(prefix="evrec_"), []
    ids = _run_recorder(root, {50}, 160, critical=range(50, 121), open_at=seen)
    doc = json.load(open(os.path.join(root, "event_50_cam", EVENT)))
    fids = [json.loads(x)["frame_id"] for x in open(os.path.join(root, "event_50_cam", FRAMES))]
    # CRITICAL until frame 120, the 2 s window had ended at 70: one more frame closes it
    assert seen[49] is None and seen[50:121] == ["event_50_cam"] * 71 and seen[121] is None, seen
    assert fids[-1] == 122 and fids == list(range(fids[0], 123)) and not doc.get("truncated"), doc
    assert verify_onset(root, "event_50_cam")[0] and len(ids) == 1
    # the window outlasts a short CRITICAL state as before
    root, seen = tempfile.mkdtemp(prefix="evrec_"), []
    _run_recorder(root, {50}, 160, critical=range(50, 55), open_at=seen)
    assert seen[69] and seen[70] is None and seen[71] is None, seen[60:80]
    # 12 s CRITICAL with at most 4 s per archive: parts, no frame missing or stored twice
    root, seen = tempfile.mkdtemp(prefix="evrec_"), []
    _run_recorder(root, {50}, 200, max_s=4.0, critical=range(50, 171), open_at=seen)
    parts = sorted(os.listdir(root), key=lambda d: json.load(open(os.path.join(root, d, EVENT)))["archive_id"])
    fids = sorted(json.loads(x)["frame_id"] for d in parts for x in open(os.path.join(root, d, FRAMES)))
    assert len(parts) >= 3 and fids == list(range(fids[0], 173)), (parts, fids[:3], fids[-3:])
    assert all(seen[50:171]) and seen[172] is None


def test_gpu_encoder_falls_back_to_x264():
    """No usable graphics chip: the same frames go to x264, none is lost, the
    event says so, and the next archives do not try again."""
    broken = dict(ARCHIVE_ENCODERS["gpu"], device="/dev/dri/no_such_device")
    for n in (10, 60):                          # ends before / after the first REFEED frames
        root = tempfile.mkdtemp(prefix="evgpu_")
        d, frames = os.path.join(root, "event_1_cam"), _frames(n)
        arc = _archive(d, 5, n - 5, frames, encoder=broken)
        assert arc.status == "complete" and arc.fell_back, (arc.status, arc.error)
        doc = json.load(open(os.path.join(d, EVENT)))
        assert doc["encoder"]["codec"] == "libx264" and doc["encoder"]["fell_back"], doc["encoder"]
        lines = read_frames(d)
        assert [x["frame_id"] for x in lines] == [1000 + i for i in range(n)] and [x["k"] for x in lines] == list(range(n))
        assert verify_archive(d)[0]
    rec = EvidenceRecorder(tempfile.mkdtemp(prefix="evgpu_"), "cam", 1.0, 1.0, 10, encoder=broken)
    f, arcs = np.zeros((90, 160, 3), np.uint8), []
    for i in range(80):
        if i in (10, 50):
            rec.onset({"event_id": f"event_{i}", "onset_frame_id": i, "onset_t": float(i) / 10}, [], (160, 90), i / 10)
            arcs.append(rec.archives[-1])
        rec.frame(f, {"frame_id": i, "t": i / 10, "rois": []}, i / 10)
        if i == 45:
            assert arcs[0].join(60)
    rec.close()
    rec.join(60)
    assert arcs[0].fell_back and arcs[1].fell_back is None
    assert [a.enc["codec"] for a in arcs] == ["libx264"] * 2 and [a.status for a in arcs] == ["complete"] * 2


def test_gpu_clip_decodes_to_the_same_frames():
    if not os.path.exists(ARCHIVE_ENCODERS["gpu"]["device"]):
        print("      no graphics device, skipped")
        return
    d = os.path.join(tempfile.mkdtemp(prefix="evgpu_"), "event_2_cam")
    frames = _frames(60)
    arc = _archive(d, 20, 40, frames, encoder=ARCHIVE_ENCODERS["gpu"])
    if arc.fell_back:
        print(f"      graphics chip cannot encode here ({arc.fell_back}), skipped")
        return
    cap, err = cv2.VideoCapture(os.path.join(d, CLIP)), []
    for f in frames:
        ok, o = cap.read()
        assert ok
        err.append(float(np.mean((o.astype(float) - f) ** 2)))
    assert not cap.read()[0] and 10 * np.log10(255 ** 2 / np.mean(err)) > 34, np.mean(err)
    assert verify_archive(d)[0] and verify_content(d)["verdict"] == "exact"
    # its re-encoded copy still matches the signatures taken before the encoder
    assert verify_content(d, always_content=True)["verdict"] in ("exact", "content_intact")


def test_fine_signatures_round_trip():
    """Policy v2 clips: cell means of the three planes, stored as differences to
    the frame before; the old signature is untouched for v1 clips."""
    import perceptual_hash as ph
    from i420 import I420
    d, frames, conv = os.path.join(tempfile.mkdtemp(prefix="evsig_"), "event_3_cam"), _frames(25), I420(W, H)
    _archive(d, 10, 15, frames, encoder=ARCHIVE_ENCODERS["x264"])
    texts = [x["sig"] for x in read_frames(d)]
    assert json.load(open(os.path.join(d, EVENT)))["signature"] == ph.FINE
    want, rec = np.stack([ph.fine_signature(conv(f)) for f in frames]), ph.recorded(texts, ph.FINE)
    assert rec.shape == want.shape == (25, 64 * 64 + 2 * 32 * 32) and np.array_equal(rec[0], want[0])
    off = np.abs(rec.astype(int) - want)        # a change of one grey level is not recorded
    assert off.max() == ph.HOLD and np.array_equal(rec[1:][off[1:] > 0], rec[:-1][off[1:] > 0])
    P = ph.fine_planes(want)                    # the cells are the planes' means
    exact = cv2.resize(conv(frames[3])[:H], (64, 64), interpolation=cv2.INTER_AREA)
    assert np.abs(P["Y"][3].astype(int) - exact).max() <= 4
    v1 = os.path.join(tempfile.mkdtemp(prefix="evsig_"), "event_4_cam")
    _archive(v1, 5, 5, frames)
    assert json.load(open(os.path.join(v1, EVENT)))["signature"] == ph.VERSION
    size = [os.path.getsize(os.path.join(*x)) / n for x, n in (((d, PACKED), 25), ((v1, FRAMES), 10))]
    print(f"      side file: {size[0]:.0f} bytes per frame instead of {size[1]:.0f}")


def test_packed_list_of_frames():
    """Policy v2 clips: the list of frames is plain while the event runs (a power
    cut leaves its lines) and gzipped at its end; every check reads both."""
    d = os.path.join(tempfile.mkdtemp(prefix="evgz_"), "event_6_cam")
    arc = EventArchive(d, {"event_id": "event_6_cam", "camera_id": "test"}, fps=FPS, size=(W, H),
                       encoder=ARCHIVE_ENCODERS["x264"])
    for i, f in enumerate(_frames(20)):
        arc.add(f, _meta(i), "post")
    while arc.written["post"] < 20:
        time.sleep(0.01)
    assert sorted(f for f in os.listdir(d) if f.startswith(FRAMES)) == [FRAMES]
    arc.close()
    assert arc.join(60) and sorted(os.listdir(d)) == sorted([CLIP, EVENT, PACKED, "manifest.json"]), os.listdir(d)
    assert [x["frame_id"] for x in read_frames(d)] == [1000 + i for i in range(20)]
    assert json.load(open(os.path.join(d, EVENT)))["files"] == [CLIP, PACKED, EVENT]
    man = json.load(open(os.path.join(d, "manifest.json")))
    assert [c["file"] for c in man["chain"]] == sorted([CLIP, EVENT, PACKED]), man["chain"]
    assert verify_archive(d)[0] and verify_content(d)["verdict"] == "exact"
    # one value changed and packed again
    lines = read_frames(d)
    t = os.path.join(tempfile.mkdtemp(prefix="evgz_"), FRAMES)
    for k, want in ((None, "exact"), (3, "tampered")):
        if k is not None:
            lines[k]["risk"] = 0.01
        open(t, "w").write("".join(json.dumps(x) + "\n" for x in lines))
        pack(t, t + ".gz")
        assert verify_content(d, overrides={PACKED: t + ".gz"})["verdict"] == want
    shutil.copy(t + ".gz", os.path.join(d, PACKED))
    ok, rep = verify_archive(d)
    assert not ok and PACKED in rep["error"], rep


def test_fine_content_tier_sees_small_faint_and_coloured_edits():
    import perceptual_hash as ph
    if not os.path.exists(ph.FINE_RULE):
        raise AssertionError("configs/content_rule_v3.json is missing (evaluation/forensics_v3.py --stage dev)")
    d = tempfile.mkdtemp(prefix="evfine_")
    ev = os.path.join(d, "event_5_cam")
    _archive(ev, 40, 30, encoder=ARCHIVE_ENCODERS["x264"])
    dec = _decode_all(os.path.join(ev, CLIP))
    assert verify_content(ev)["verdict"] == "exact"
    assert verify_content(ev, always_content=True)["content"]["intact"]
    for name, kw in (("crf32", {"crf": 32}), ("half", {"crf": 28, "scale": "scale=320:180"})):
        r = verify_content(ev, clip=_encode(dec, os.path.join(d, name + ".mp4"), **kw))
        assert r["verdict"] == "content_intact", (name, r["content"]["altered"][:2])

    def forged(change, name):
        f = [x.copy() for x in dec]
        for k in range(10, 25):
            change(f[k])
        return verify_content(ev, clip=_encode(f, os.path.join(d, name + ".mp4")))["content"]

    def paint(x0, y0, x1, y1, add):
        def change(f):
            f[y0:y1, x0:x1] = np.clip(f[y0:y1, x0:x1].astype(int) + np.array(add), 0, 255).astype(np.uint8)
        return change, (x0 / W, y0 / H, x1 / W, y1 / H)

    # 0.1 % of the picture 45 levels brighter; 1.4 % only 12 levels; 1.4 % of it recoloured at the same brightness
    for name, (change, r) in {"small": paint(500, 60, 520, 72, (45, 45, 45)), "faint": paint(60, 250, 140, 290, (12, 12, 12)),
                              "colour": paint(60, 250, 140, 290, (60, -22, 20))}.items():
        c = forged(change, name)
        hit = [a for a in c["altered"] if any(x0 < r[2] and x1 > r[0] and y0 < r[3] and y1 > r[1]
                                              for x0, y0, x1, y1 in a["areas"])]
        assert {a["k"] for a in hit} >= set(range(12, 23)), (name, [a["k"] for a in hit])
        assert all(7 <= a["k"] <= 27 for a in c["altered"]), (name, [a["k"] for a in c["altered"]])
        assert name != "colour" or any("colour" in a["changed"] for a in hit)
    c = verify_content(ev, clip=_encode(dec[:30] + dec[35:], os.path.join(d, "del.mp4")))["content"]
    assert c["deleted"] == [[30, 34]] and not c["inserted"], c
    c = verify_content(ev, clip=_encode(dec[:50] + dec[0:4] + dec[50:], os.path.join(d, "ins.mp4")))["content"]
    assert c["inserted"] == [[50, 53]] and not c["deleted"], c
    tint = verify_content(ev, clip=_encode([np.clip(f.astype(int) + (60, 0, 0), 0, 255).astype(np.uint8) for f in dec],
                                           os.path.join(d, "tint.mp4")))
    assert tint["verdict"] == "tampered" and len(tint["content"]["globally_adjusted"]) > 50
    doc = os.path.join(d, "event.json")
    open(doc, "w").write(open(os.path.join(ev, EVENT)).read().replace('"camera_id": "test"', '"camera_id": "other"'))
    assert verify_content(ev, overrides={EVENT: doc})["verdict"] == "tampered"


def test_long_event_does_not_fill_the_memory():
    """Encoder slower than the camera: the capture loop waits, the backlog stays
    below the pre-event buffer + max_wait_s, and every frame is recorded."""
    root, fps = tempfile.mkdtemp(prefix="evlong_"), 10
    rec = EvidenceRecorder(root, "cam", 1.0, 1.0, fps, encoder=ARCHIVE_ENCODERS["x264"], max_wait_s=1.0)
    f, most = np.zeros((90, 160, 3), np.uint8), 0
    rec.onset({"event_id": "event_1", "onset_frame_id": 0, "onset_t": 0.0}, [], (160, 90), 0.0)
    arc, real = rec.archives[0], rec.archives[0]._pixels
    arc._pixels = lambda x: (time.sleep(0.02), real(x))[1]          # 50 frames a second at most
    t0 = time.time()
    for i in range(120):
        rec.frame(f, {"frame_id": i, "t": i / fps, "rois": []}, i / fps, critical=True)
        most = max(most, arc.pending())
    assert most <= 21 and rec.held_s > 0.5, (most, rec.held_s)
    rec.close()
    assert rec.join(60) == [] and arc.written["post"] == 120 and verify_archive(arc.dir)[0]
    print(f"      at most {most} frames waited, the loop {rec.held_s:.1f} of {time.time() - t0:.1f} s")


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
