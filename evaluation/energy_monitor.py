#!/usr/bin/env python3
"""
energy_monitor.py — encode-time + optional power measurement (U2-energy).

Beaten by: WMSN/aerial/VANET energy work. This repo measured only kbps/PSNR.
Provides: wall-time per encode + optional nvidia-smi / Intel RAPL snapshot.
Falls back to time-only with clear label when power interfaces absent.

Usage:
    python3 energy_monitor.py --input clip.mp4 --codec libx265 --bitrate 1000 --output energy_results.csv
    python3 energy_monitor.py --time-only --label baseline
"""
import argparse
import csv
import os
import subprocess
import time


def read_rapl_uj():
    # Intel RAPL package energy, returns microjoules or None
    for p in ("/sys/class/powercap/intel-rapl:0/energy_uj",):
        try:
            with open(p) as f:
                return int(f.read().strip())
        except Exception:
            pass
    return None


def nvidia_power_w():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=power.draw",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return float(r.stdout.strip().split()[0])
    except Exception:
        pass
    return None


def encode_once(ffmpeg_in, codec, bitrate, preset="medium"):
    import tempfile
    out = tempfile.mktemp(suffix=".mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", ffmpeg_in,
           "-c:v", codec, "-preset", preset, "-b:v", f"{bitrate}k", out]
    t0 = time.perf_counter(); e0 = read_rapl_uj()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    dt = time.perf_counter() - t0; e1 = read_rapl_uj()
    try:
        if os.path.exists(out):
            os.remove(out)
    except Exception:
        pass
    joules = (e1 - e0) / 1e6 if (e0 is not None and e1 is not None) else ""
    return {"ok": r.returncode == 0, "seconds": round(dt, 3), "rapl_joules": joules,
            "nvidia_w": nvidia_power_w() or ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--codec", default="libx265")
    ap.add_argument("--bitrate", type=int, default=1000)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--label", default="encode")
    ap.add_argument("--output", default="energy_results.csv")
    ap.add_argument("--time-only", action="store_true")
    a = ap.parse_args()
    if a.input and os.path.exists(a.input):
        res = encode_once(a.input, a.codec, a.bitrate, a.preset)
        res.update({"label": a.label, "codec": a.codec, "bitrate": a.bitrate})
    else:
        # time-only calibration tick so thesis can still report method
        t0 = time.perf_counter(); time.sleep(0.2); dt = time.perf_counter() - t0
        res = {"label": a.label, "codec": a.codec, "bitrate": a.bitrate,
               "ok": True, "seconds": round(dt, 3), "rapl_joules": read_rapl_uj() or "",
               "nvidia_w": nvidia_power_w() or "",
               "note": "no input clip; timer calibration only"}
    new = not os.path.exists(a.output)
    with open(a.output, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res.keys()))
        if new:
            w.writeheader()
        w.writerow(res)
    print(res)


if __name__ == "__main__":
    main()
