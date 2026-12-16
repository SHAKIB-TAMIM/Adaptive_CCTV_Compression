"""Task 4.5: whole-system energy of the node, from the laptop's battery gauge.

`experiments/ops/bench_cores_energy.sh energy` waits until the laptop has run on
battery for 60 s, pauses this repository's other jobs (SIGSTOP) and samples
current_now x voltage_now every 2 s (`power_samples.csv`): idle for 120 s; the
node in its deployment profile (C65: ONNX Runtime detector, preview every 3rd
analysed frame) on one camera paced to 15 fps for 120 s, 720p motion_only and
then 360x240 CDnet pedestrians, sampled from 15 s to 110 s of each run; idle for
60 s after each run. An attempt with any sample on mains power is void.

Per run: P_node is the mean power over its window. P_idle is the mean of the
two idle windows that bracket it (before and after), each without its first
4 s, while the gauge still reads the load it has just left. The node's energy
per analysed frame is (P_node - P_idle) / analysed fps, with the fps taken from
the run's `results.json`. Its energy per CPU-second is (P_node - P_idle) /
(CPU % of one core / 100). Whole-system power includes the display, held on by
an idle inhibitor; the idle level still moved within the idle windows. The
range therefore takes each idle window's mean as P_idle in turn.

    python3 evaluation/energy_battery.py [--run experiments/node_bench_v3_20261211]
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

SKIP_IDLE_S = 4.0
RUNS = [("e_p720_paced", "idle_before", "idle_after_e_p720_paced"),
        ("e_p240_paced", "idle_after_e_p720_paced", "idle_after_e_p240_paced")]


def window_stats(samples, skip_s):
    t0 = samples[0][0]
    p = [w for t, w in samples if t - t0 >= skip_s]
    return {"n": len(p), "mean_w": round(st.mean(p), 3), "sd_w": round(st.stdev(p), 3),
            "min_w": round(min(p), 2), "max_w": round(max(p), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="experiments/node_bench_v3_20261211")
    a = ap.parse_args()
    run = Path(a.run)
    rows = list(csv.DictReader(open(run / "power_samples.csv")))
    if not rows or any(r["ac_online"] != "0" for r in rows):
        raise SystemExit(f"[energy] {run}/power_samples.csv has samples on mains power: void")
    raw = {}
    for r in rows:
        raw.setdefault(r["window"], []).append(
            (float(r["t"]), int(r["current_uA"]) * int(r["voltage_uV"]) / 1e12))
    windows = {w: window_stats(s, SKIP_IDLE_S if w.startswith("idle") else 0.0)
               for w, s in raw.items()}
    idle = [v["mean_w"] for w, v in windows.items() if w.startswith("idle")]
    out = {"source": str(run / "power_samples.csv"), "skip_idle_s": SKIP_IDLE_S,
           "windows": windows, "runs": {}}
    for node, before, after in RUNS:
        res = json.load(open(run / node / "results.json"))["results"][0]
        fps = res.get("fps_loop_per_camera", res["fps_per_camera"])[0]   # older runs lack the first
        cores = res["cpu_pct_of_one_core"] / 100
        p_node = windows[node]["mean_w"]
        p_idle = (windows[before]["mean_w"] + windows[after]["mean_w"]) / 2
        d, lo, hi = p_node - p_idle, p_node - max(idle), p_node - min(idle)
        out["runs"][node] = {
            "clip": res["clip"], "analysed_fps": fps,
            "cpu_pct_of_one_core": res["cpu_pct_of_one_core"],
            "cpu_s_per_frame": res["cpu_s_per_frame"],
            "p_node_w": p_node, "p_idle_w": round(p_idle, 3),
            "delta_w": round(d, 3), "delta_w_range": [round(lo, 3), round(hi, 3)],
            "j_per_frame": round(d / fps, 4),
            "j_per_frame_range": [round(lo / fps, 4), round(hi / fps, 4)],
            "j_per_cpu_s": round(d / cores, 3),
            "j_per_cpu_s_range": [round(lo / cores, 3), round(hi / cores, 3)]}
    (run / "energy_battery.json").write_text(json.dumps(out, indent=1) + "\n")
    for w, v in windows.items():
        print(f"[energy] {w:26s} n={v['n']:2d}  {v['mean_w']:.2f} W (sd {v['sd_w']:.2f})")
    for node, r in out["runs"].items():
        print(f"[energy] {node}: {r['analysed_fps']} fps, node {r['p_node_w']:.2f} W, "
              f"idle {r['p_idle_w']:.2f} W -> +{r['delta_w']:.2f} W "
              f"[{r['delta_w_range'][0]:.2f}, {r['delta_w_range'][1]:.2f}], "
              f"{r['j_per_frame']:.3f} J/frame [{r['j_per_frame_range'][0]:.3f}, "
              f"{r['j_per_frame_range'][1]:.3f}], {r['j_per_cpu_s']:.2f} J per CPU-s")
    print(f"[energy] wrote {run / 'energy_battery.json'}")


if __name__ == "__main__":
    main()
