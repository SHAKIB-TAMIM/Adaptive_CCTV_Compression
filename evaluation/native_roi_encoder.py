#!/usr/bin/env python3
"""
Encoder-native ROI encoding via ffmpeg `addroi` (AVRegionOfInterest side data).

Replaces the legacy downscale-and-restore path: a single encode pass in which
the encoder itself spends fewer bits on background and more on ROI regions,
with no pixel-domain surgery.

Because the CLI `addroi` filter is static per filter graph, dynamic per-frame
ROI is approximated with GOP-aligned chunks: for each chunk of `--gop` frames
the union of cached detection boxes is merged into <= --max-regions regions,
applied via a chained addroi graph, each chunk encoded as a closed-GOP
segment, and the segments concatenated losslessly (concat demuxer, -c copy).
Chunk-level ROI == temporal ROI smoothing at the GOP timescale, which matches
the live system's ROI TTL persistence design.

--mode graph (W2, 2026-11-16): single encoder pass. The source is split
in-graph into --roi-window frame windows (split -> trim -> per-window addroi
chain -> concat), so ROI side data changes every window while the encoder
sees one continuous stream. ROI update rate is therefore decoupled from the
GOP: a long static-camera GOP (e.g. 300 frames = ~10 s background refresh)
no longer freezes the ROI for 10 s. Chunked mode stays the default so the
Method E evidence (experiments/phase4_methodE_smoke_20261110) is reproducible.

--crf N switches rate control from ABR (-b:v) to constant-quality CRF, used
for matched-quality rate ladders (BD-rate).
--bg-when-empty applies the background offset to windows with no ROI too
(NORMAL-state "high background QP"); default off = legacy behaviour.

QP-offset mapping (task 2.3):
  HIGH priority   -> --q-high   (default -0.30)
  MEDIUM priority -> --q-med    (default -0.15)
  "protect"       -> 0 (normal quality): moving areas no detection covers
                     (motion_regions.py), merged apart from the detections
  background      -> --q-bg     (default +0.25), applied as a full-frame
                     region appended after the ROI regions.

Usage:
  python3 evaluation/native_roi_encoder.py \
      --source data/thesis_clips/motion_only.mp4 \
      --cache experiments/phase4_sota_v5_common_ladder_20261024/cache_motion_only.json \
      --output /path/out.mp4 --codec libx265 --bitrate 600 --gop 60
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

PRIORITY_OFFSET_KEY = {"high": "q_high", "medium": "q_med", "low": None}  # low -> q_med (addroi_chain falls back to q_med; G1 results use this)


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
         "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den), int(s["nb_frames"])


def load_cache(path, n_frames):
    """cache: list of {frame_idx, boxes:[{bbox:[x1,y1,x2,y2], priority, class}]}"""
    data = json.load(open(path))
    per_frame = {e["frame_idx"]: e.get("boxes", []) for e in data}
    return [per_frame.get(i, []) for i in range(n_frames)]


def merge_boxes(boxes, max_regions, pad, width, height, min_size):
    """Union-merge overlapping (after padding) boxes; cap at max_regions by
    merging the pair with smallest combined-area growth."""
    rects = []
    for b in boxes:
        x1, y1, x2, y2 = b["bbox"]
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(width, x2 + pad), min(height, y2 + pad)
        # enforce encoder-friendly minimum size (x265 CTU = 64 px)
        if x2 - x1 < min_size:
            c = (x1 + x2) // 2
            x1, x2 = max(0, c - min_size // 2), min(width, c + min_size // 2)
        if y2 - y1 < min_size:
            c = (y1 + y2) // 2
            y1, y2 = max(0, c - min_size // 2), min(height, c + min_size // 2)
        rects.append([x1, y1, x2, y2, b.get("priority", "medium")])

    def overlap(a, b):
        return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

    def union(a, b):
        pr = "high" if "high" in (a[4], b[4]) else a[4]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), pr]

    changed = True
    while changed:
        changed = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                if overlap(rects[i], rects[j]):
                    rects[i] = union(rects[i], rects[j])
                    del rects[j]
                    changed = True
                    break
            if changed:
                break

    while len(rects) > max_regions:
        best, cost = None, None
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                u = union(rects[i], rects[j])
                grow = (u[2] - u[0]) * (u[3] - u[1])
                if cost is None or grow < cost:
                    best, cost = (i, j), grow
        i, j = best
        rects[i] = union(rects[i], rects[j])
        del rects[j]
    return rects


def merge_layers(boxes, max_regions, pad, width, height, min_size):
    """Detections first, then the "protect" boxes, each layer merged on its
    own: the first region that covers a block sets its offset."""
    det = [b for b in boxes if b.get("priority") != "protect"]
    mov = [b for b in boxes if b.get("priority") == "protect"]
    return ((merge_boxes(det, max_regions, pad, width, height, min_size) if det else [])
            + (merge_boxes(mov, max_regions, pad, width, height, min_size) if mov else []))


def addroi_chain(rects, args, order):
    """Build the addroi filter chain. `order` = 'roi_first' or 'bg_first'."""
    roi_filters = []
    for x1, y1, x2, y2, pr in rects:
        q = 0 if pr == "protect" else getattr(args, PRIORITY_OFFSET_KEY.get(pr) or "q_med")
        roi_filters.append(
            f"addroi=x={x1}:y={y1}:w={x2 - x1}:h={y2 - y1}:qoffset={q}")
    bg = f"addroi=x=0:y=0:w=iw:h=ih:qoffset={args.q_bg}"
    chain = ([bg] + roi_filters) if order == "bg_first" else (roi_filters + [bg])
    return ",".join(chain) if chain else None


def rate_codec_args(args, gop):
    if getattr(args, "crf", None) is not None:
        rc = ["-crf", str(args.crf)]
    else:
        rc = ["-b:v", f"{args.bitrate}k",
              "-maxrate", f"{int(args.bitrate * 1.5)}k",
              "-bufsize", f"{args.bitrate * 2}k"]
    cmd = ["-c:v", args.codec] + rc + [
           "-g", str(gop), "-keyint_min", str(max(1, gop // 2)),
           "-pix_fmt", "yuv420p", "-an",
           "-colorspace", "bt709", "-color_primaries", "bt709",
           "-color_trc", "bt709", "-color_range", "tv"]
    if getattr(args, "preset", None):
        cmd += ["-preset", args.preset]
    if args.codec == "libx265":
        extra = getattr(args, "x265_extra", None)
        cmd += ["-x265-params", "scenecut=0:open-gop=0:log-level=error" + (f":{extra}" if extra else "")]
    else:
        cmd += ["-sc_threshold", "0"]
    return cmd


def encode_graph(args, width, height, fps, n_frames, frames_boxes, gop, tmp):
    """Single-pass dynamic ROI: per-window addroi chains joined in-graph."""
    win = args.roi_window
    n_win = math.ceil(n_frames / win)
    bg_only = f"addroi=x=0:y=0:w=iw:h=ih:qoffset={args.q_bg}"
    lines, labels, manifest = [], [], []
    lines.append(f"[0:v]split={n_win}" + "".join(f"[s{i}]" for i in range(n_win)))
    for i in range(n_win):
        a, b = i * win, min((i + 1) * win, n_frames)
        boxes = [bx for f in range(a, b) for bx in frames_boxes[f]]
        rects = merge_layers(boxes, args.max_regions, args.pad, width, height,
                             args.min_size)
        # Empty windows still get ROI side data: a full-frame region with
        # qoffset 0 (no QP change) unless --bg-when-empty asks for the
        # background offset. Mixing frames with and without ROI side data
        # segfaulted ffmpeg 6.1 libx265 (rc=-11, preset medium, 2026-11-17).
        chain = addroi_chain(rects, args, args.order) if rects else (
            bg_only if args.bg_when_empty else
            "addroi=x=0:y=0:w=iw:h=ih:qoffset=0")
        f = f"[s{i}]trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS"
        if chain:
            f += "," + chain
        lines.append(f + f"[w{i}]")
        labels.append(f"[w{i}]")
        manifest.append({"window": i, "frames": [a, b - 1],
                         "regions": [list(r) for r in rects]})
    # Renumber timestamps after concat: with 1-frame windows the per-window
    # PTS reset leaves zero-length segments and the output rate conversion
    # then drops frames (found 2026-11-17 on a 2 fps NORMAL stream).
    lines.append("".join(labels) + f"concat=n={n_win}:v=1:a=0,"
                 f"setpts=N/({fps:.6f}*TB)[out]")
    script = os.path.join(tmp, "graph.txt")
    with open(script, "w") as fh:
        fh.write(";\n".join(lines))
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-i", args.source, "-filter_complex_script", script,
           "-map", "[out]", "-r", f"{fps:.6f}", "-frames:v", str(n_frames)]
    cmd += rate_codec_args(args, gop)
    cmd.append(args.output)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:   # keep ffmpeg's own diagnosis + signal number
        raise RuntimeError(f"ffmpeg graph encode rc={r.returncode}: "
                           f"{(r.stderr or '').strip()[-800:]}")
    return n_win, manifest


def encode(args):
    width, height, fps, n_frames = probe(args.source)
    frames_boxes = load_cache(args.cache, n_frames)
    gop = args.gop
    static_verdict = None
    if getattr(args, "auto_static", False):
        from scene_adaptivity import analyze_clip
        static_verdict = analyze_clip(args.source)
        if static_verdict["static"]:
            # W2 NORMAL-state static-camera config: long GOP == background
            # refresh period; scenecut already disabled; inter prediction
            # absorbs the static background almost for free.
            gop = args.static_gop
    tmp = tempfile.mkdtemp(prefix="native_roi_", dir=args.workdir)
    if getattr(args, "mode", "chunked") == "graph":
        n_chunks, manifest = encode_graph(args, width, height, fps, n_frames,
                                          frames_boxes, gop, tmp)
        return _finish(args, n_frames, fps, n_chunks, gop, static_verdict,
                       manifest, tmp)
    n_chunks = math.ceil(n_frames / gop)
    chunk_files, manifest = [], []

    for c in range(n_chunks):
        a, b = c * gop, min((c + 1) * gop, n_frames)
        boxes = [bx for f in range(a, b) for bx in frames_boxes[f]]
        rects = merge_boxes(boxes, args.max_regions, args.pad, width, height,
                            args.min_size) if boxes else []
        vf = [f"select=between(n\\,{a}\\,{b - 1})", "setpts=PTS-STARTPTS"]
        chain = addroi_chain(rects, args, args.order) if rects else None
        if chain:
            vf.append(chain)
        out = os.path.join(tmp, f"chunk_{c:04d}.mp4")
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
               "-i", args.source, "-vf", ",".join(vf),
               "-frames:v", str(b - a),
               "-c:v", args.codec, "-b:v", f"{args.bitrate}k",
               "-maxrate", f"{int(args.bitrate * 1.5)}k",
               "-bufsize", f"{args.bitrate * 2}k",
               "-g", str(gop), "-keyint_min", str(gop // 2),
               "-pix_fmt", "yuv420p", "-an",
               "-colorspace", "bt709", "-color_primaries", "bt709",
               "-color_trc", "bt709", "-color_range", "tv"]
        if args.codec == "libx265":
            cmd += ["-x265-params", "scenecut=0:open-gop=0:log-level=error"]
        else:
            cmd += ["-sc_threshold", "0"]
        cmd.append(out)
        subprocess.run(cmd, check=True)
        chunk_files.append(out)
        manifest.append({"chunk": c, "frames": [a, b - 1],
                         "regions": [[r[0], r[1], r[2], r[3], r[4]] for r in rects]})

    concat_list = os.path.join(tmp, "concat.txt")
    with open(concat_list, "w") as fh:
        for f in chunk_files:
            fh.write(f"file '{f}'\n")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "concat", "-safe", "0", "-i", concat_list,
                    "-c", "copy", args.output], check=True)
    return _finish(args, n_frames, fps, n_chunks, gop, static_verdict,
                   manifest, tmp)


def _finish(args, n_frames, fps, n_chunks, gop, static_verdict, manifest, tmp):
    # validate
    _, _, _, out_frames = probe(args.output)
    ok = out_frames == n_frames
    size = os.path.getsize(args.output)
    actual_kbps = size * 8 / (n_frames / fps) / 1000
    result = {"output": args.output, "codec": args.codec,
              "target_kbps": args.bitrate, "actual_kbps": round(actual_kbps, 1),
              "frames_expected": n_frames, "frames_out": out_frames,
              "valid": ok, "chunks": n_chunks, "order": args.order,
              "mode": getattr(args, "mode", "chunked"),
              "roi_window": getattr(args, "roi_window", None),
              "crf": getattr(args, "crf", None),
              "bg_when_empty": getattr(args, "bg_when_empty", False),
              "gop_used": gop, "static_verdict": static_verdict,
              "offsets": {"high": args.q_high, "med": args.q_med, "bg": args.q_bg},
              "chunk_manifest": manifest}
    with open(args.output + ".json", "w") as fh:
        json.dump(result, fh, indent=1)
    if not getattr(args, "keep_chunks", False):
        shutil.rmtree(tmp)
    print(json.dumps({k: result[k] for k in
                      ("output", "actual_kbps", "frames_out", "valid", "chunks")}))
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--codec", default="libx265", choices=["libx265", "libx264"])
    p.add_argument("--bitrate", type=int, default=600, help="target kbps")
    p.add_argument("--gop", type=int, default=60)
    p.add_argument("--max-regions", type=int, default=8)
    p.add_argument("--pad", type=int, default=8)
    p.add_argument("--min-size", type=int, default=64)
    p.add_argument("--q-high", type=float, default=-0.30)
    p.add_argument("--q-med", type=float, default=-0.15)
    p.add_argument("--q-bg", type=float, default=0.25)
    p.add_argument("--order", default="roi_first", choices=["roi_first", "bg_first"])
    p.add_argument("--auto-static", action="store_true",
                   help="analyze the source; if the camera is static, use "
                        "--static-gop as GOP/background-refresh period")
    p.add_argument("--static-gop", type=int, default=300,
                   help="GOP (frames) for static scenes, ~10 s at 30 fps")
    p.add_argument("--mode", default="chunked", choices=["chunked", "graph"],
                   help="chunked = GOP-aligned closed-GOP segments (Method E "
                        "evidence); graph = single pass, ROI windows "
                        "independent of GOP")
    p.add_argument("--roi-window", type=int, default=15,
                   help="graph mode: frames per ROI update window")
    p.add_argument("--crf", type=float, default=None,
                   help="constant-quality rate control instead of --bitrate")
    p.add_argument("--preset", default=None, help="encoder preset (default: codec default)")
    p.add_argument("--bg-when-empty", action="store_true",
                   help="graph mode: apply --q-bg to windows with no ROI")
    p.add_argument("--workdir", default=None)
    p.add_argument("--keep-chunks", action="store_true")
    args = p.parse_args()
    sys.exit(encode(args))


if __name__ == "__main__":
    main()
