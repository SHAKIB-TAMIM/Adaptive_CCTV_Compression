#!/usr/bin/env python3
"""
Where an encoder's packets go: into a fragmented MP4 that survives a power cut
and, if asked, the same packets as MPEG-TS to a UDP port. What is sent is then
what is stored, and nothing is encoded twice (hold_recorder, event_archive).
"""

# The tables that describe the stream, by default sent ten times a second: for a
# quiet camera as much as its video. A receiver that joins waits for a key frame
# (with which they are always sent) anyway.
MPEGTS = "f=mpegts:onfail=ignore:pat_period=2:sdt_period=10"


def udp_url(port, host="127.0.0.1"):
    return f"udp://{host}:{int(port)}?pkt_size=1316"


def output_args(path, movflags, send_to=None, frag_s=None):
    """ffmpeg's output arguments. The file is the same with and without send_to;
    a receiver that cannot be reached does not stop it."""
    opts = {"movflags": movflags, "flush_packets": "1"}
    if frag_s:
        opts["frag_duration"] = str(int(frag_s * 1e6))
    if not send_to:
        return [x for k, v in opts.items() for x in (f"-{k}", v)] + [path]
    mp4 = ":".join(f"{k}={v}" for k, v in opts.items())
    name = "'" + path.replace("'", r"'\''") + "'"
    return ["-flags", "+global_header", "-map", "0:v", "-f", "tee",
            f"[f=mp4:{mp4}]{name}|[{MPEGTS}]{send_to}"]
