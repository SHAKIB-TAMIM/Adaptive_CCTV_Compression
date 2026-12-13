#!/usr/bin/env python3
"""Paper figures (task 6.6), drawn only from the final evidence files.

    python3 evaluation/make_paper_figures.py [--out paper/figures]

fig_roi.pdf        (a) ROI BD-rate vs uniform per held-out scene, balanced and
                   aggressive offsets, mean with 95 % bootstrap CI (C47);
                   (b) bitrate cut at matched ROI quality vs ROI coverage (C33, C34)
fig_storage.pdf    storage cut vs uniform recording, continuous stream plus one
                   H.264 archive per CRITICAL onset, as a function of the onset
                   rate (C44, C46)
fig_forensics.pdf  (a) worst content residual of each benign transform vs the
                   threshold tau (C50); (b) tamper detection vs black-box size (C51)

Colours: categorical slots 1-2 of the reference palette (validated: CVD dE 26.6);
marker shape and line style repeat the identity, so the figures survive grayscale.
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

E = "experiments"
STATS = f"{E}/stats_20261207/g1_test.json"
VERDICT = f"{E}/g1_calibration_20261117/g1_verdict.csv"
COVER = f"{E}/g1_calibration_20261117/g1_map_ci.json"
ARCHIVE = f"{E}/archive_cost_20261206/results.json"
# the same archive term on the MEVA re-run with the calibrated (learned) risk rule; cameras appear as they finish
ARCHIVE_CAL = f"{E}/archive_cost_cal_20261213/results.json"
FOREN = f"{E}/forensics_v2_20261207/summary.json"
RULE = f"{E}/forensics_v2_20261207/rule.json"

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
BAL, AGG = "S3[qh-0.05,qbg0.05]", "S3[qh-0.05,qbg0.15]"
SCENE = {"day_person": "day person", "highway": "highway", "night": "night",
         "pedestrians": "pedestrians", "streetCorner": "street corner",
         "ucf_fight": "UCF fight", "ucf_normal15": "UCF normal 15",
         "ucf_normal50": "UCF normal 50"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def fig_roi(out):
    st = json.load(open(STATS))
    bal, agg = st["arms"][BAL]["roi_psnr"], st["arms"][AGG]["roi_psnr"]
    scenes = sorted(st["sequences"], key=lambda s: bal["per_scene"][s], reverse=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw={"width_ratios": [1.1, 1]})

    y = list(range(len(scenes)))
    a.scatter([bal["per_scene"][s] for s in scenes], y, s=22, color=BLUE, marker="o",
              label="balanced ($q_b=+0.05$)", zorder=3, edgecolor="white", linewidth=0.6)
    a.scatter([agg["per_scene"][s] for s in scenes], y, s=20, color=ORANGE, marker="s",
              label="aggressive ($q_b=+0.15$)", zorder=3, edgecolor="white", linewidth=0.6)
    m = len(scenes) + 0.6
    for arm, col, mk, dy in ((bal, BLUE, "o", 0.18), (agg, ORANGE, "s", -0.18)):
        lo, hi = arm["ci95_boot"]
        a.errorbar(arm["mean"], m + dy, xerr=[[arm["mean"] - lo], [hi - arm["mean"]]], fmt=mk,
                   color=col, ms=4.5, capsize=2, elinewidth=1.2, mec="white", mew=0.6, zorder=3)
    a.axhline(len(scenes) - 0.2, color=GRID, linewidth=0.6)
    a.axvline(0, color=INK2, linewidth=0.6)
    a.set_yticks(y + [m])
    a.set_yticklabels([SCENE[s] for s in scenes] + ["mean (95 % CI)"])
    a.set_xlabel("ROI BD-rate vs uniform (%)  (negative = fewer bits)")
    lo_x = min(min(bal["per_scene"].values()), min(agg["per_scene"].values()), agg["ci95_boot"][0])
    a.set_xlim(10 * int(lo_x // 10) - 2, 5)
    a.legend(loc="lower left", frameon=False, handletextpad=0.3)
    a.set_title("(a) ROI BD-rate per held-out scene", loc="left")
    style(a)

    cov = json.load(open(COVER))["scene_coverage"]
    rows = list(csv.DictReader(open(VERDICT)))
    for arm, col, mk, lab in ((BAL, BLUE, "o", "balanced"), (AGG, ORANGE, "s", "aggressive")):
        pts = [(cov[r["scene"]]["roi_area_pct"], float(r["bitrate_cut_interp_pct"]), r["scene"])
               for r in rows if r["arm"] == arm and r["bitrate_cut_interp_pct"] not in ("", "None")]
        b.scatter([p[0] for p in pts], [p[1] for p in pts], s=22, color=col, marker=mk, label=lab,
                  zorder=3, edgecolor="white", linewidth=0.6)
        if arm == BAL:
            for x, yv, s in pts:
                b.annotate(SCENE[s], (x, yv), xytext=(3, -2), textcoords="offset points",
                           fontsize=6, color=INK2)
    b.axhline(40, color=INK, linewidth=0.8, linestyle="--")
    b.text(70, 41.5, "G1 target: 40 % cut", ha="right", fontsize=6.5, color=INK)
    b.set_xlabel("ROI coverage (% of the frame)")
    b.set_ylabel("cut at matched ROI quality (%)")
    b.set_xlim(0, 72)
    b.legend(loc="lower left", frameon=False, handletextpad=0.3)
    b.set_title("(b) Matched-quality cut vs ROI coverage", loc="left")
    style(b, "both")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{out}/fig_roi.pdf")
    plt.close(fig)


def fig_storage(out):
    d = json.load(open(ARCHIVE))["storage"]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    r_max = 75.0
    spec = (("G423", "corridor (G423)", BLUE, "-", "o"), ("G299", "gym, 1080p (G299)", ORANGE, "--", "s"))
    notes = {}
    for cam, lab, col, ls, mk in spec:
        c = d[cam]
        base = c["arms"]["W3-tuned"]["none"]["cut_pct"]
        per = c["per_onset_mb"]["video"] / (c["uniform_gb_per_hour"] * 1000.0) * 100.0
        ax.plot([0, r_max], [base, base - per * r_max], color=col, linestyle=ls, linewidth=1.6,
                label=f"{lab}: {per:.1f} % per onset/h")
        r0 = c["onsets_per_hour"]
        meas = c["arms"]["W3-tuned"]["video"]
        lo, hi = meas["ci95"]
        ax.errorbar(r0, meas["cut_pct"], yerr=[[meas["cut_pct"] - lo], [hi - meas["cut_pct"]]],
                    fmt=mk, color=col, ms=5, capsize=2, elinewidth=1.1, mec="white", mew=0.6, zorder=4)
        notes[cam] = (base / per, r0, meas["cut_pct"])
    ax.axhline(0, color=INK2, linewidth=0.6)
    ax.axhline(70, color=INK, linewidth=0.8, linestyle=":")
    ax.text(r_max, 74, "G2 target: 70 % cut", ha="right", fontsize=6.5, color=INK)
    be, r0, y0 = notes["G423"]
    ax.annotate(f"measured: {r0:.1f} onsets/h, {y0:+.0f} %", (r0, y0), xytext=(-14, -5),
                textcoords="offset points", ha="right", fontsize=6.5, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.6})
    be2, r2, y2 = notes["G299"]
    ax.annotate(f"measured: {r2:.1f} onsets/h, {y2:+.0f} %", (r2, y2), xytext=(12, 14),
                textcoords="offset points", fontsize=6.5, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.6})
    # calibrated rule: its own continuous-stream cut (thin dash-dot line) and measured point (open marker)
    cal = json.load(open(ARCHIVE_CAL))["storage"] if os.path.exists(ARCHIVE_CAL) else {}
    for cam, lab, col, ls, mk in spec:
        if cam not in cal:
            continue
        c = cal[cam]
        base = c["arms"]["W3-tuned"]["none"]["cut_pct"]
        per = c["per_onset_mb"]["video"] / (c["uniform_gb_per_hour"] * 1000.0) * 100.0
        ax.plot([0, r_max], [base, base - per * r_max], color=col, linestyle="-.", linewidth=0.9,
                label=f"{lab.split(' (')[0].split(',')[0]}, calibrated rule")
        r0, meas = c["onsets_per_hour"], c["arms"]["W3-tuned"]["video"]
        lo, hi = meas["ci95"]
        ax.errorbar(r0, meas["cut_pct"], yerr=[[meas["cut_pct"] - lo], [hi - meas["cut_pct"]]],
                    fmt=mk, color=col, ms=5, capsize=2, elinewidth=1.1, mfc="white", mec=col, mew=1.1,
                    zorder=5)
        ax.annotate(f"calibrated rule: {r0:.1f} onsets/h, {meas['cut_pct']:+.0f} %", (r0, meas["cut_pct"]),
                    xytext=(12, 1), textcoords="offset points", fontsize=6.5, color=INK,
                    arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.6})
        notes[cam + " calibrated"] = (base / per, r0, meas["cut_pct"])
    ax.text(1, -330, f"break-even: {be:.1f} (corridor), {be2:.1f} (gym) onsets/h",
            fontsize=6.5, color=INK2)
    ax.set_xlim(0, r_max)
    ax.set_ylim(-340, 100)
    ax.set_xlabel("CRITICAL onsets per hour")
    ax.set_ylabel("storage cut vs uniform (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.065), frameon=False, handlelength=2.2,
              labelspacing=0.3)
    style(ax, "both")
    fig.savefig(f"{out}/fig_storage.pdf")
    plt.close(fig)
    return notes


def fig_forensics(out):
    s = json.load(open(FOREN))
    tau = json.load(open(RULE)).get("tau", 31)
    benign = ["remux", "x264_crf23", "x264_crf30", "x264_crf35", "x265_crf28", "vp9", "av1",
              "mjpeg", "half_x264_crf28"]
    names = {"remux": "remux", "x264_crf23": "x264 CRF 23", "x264_crf30": "x264 CRF 30",
             "x264_crf35": "x264 CRF 35", "x265_crf28": "x265 CRF 28", "vp9": "VP9",
             "av1": "AV1", "mjpeg": "MJPEG", "half_x264_crf28": "half size + x264"}
    benign.sort(key=lambda k: s[k]["max_residual_max"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.4), gridspec_kw={"width_ratios": [1.15, 1]})
    y = range(len(benign))
    a.barh(list(y), [s[k]["max_residual_max"] for k in benign], height=0.62, color="#9c9c9c")
    a.axvline(tau, color=INK, linewidth=1.0, linestyle="--")
    a.text(tau + 0.8, len(benign) - 1.2, f"$\\tau = {tau:g}$", fontsize=7, color=INK)
    a.set_yticks(list(y))
    a.set_yticklabels([names[k] for k in benign])
    a.set_xlabel("worst content residual, 80 benign copies (luma levels)")
    a.set_xlim(0, 40)
    a.set_title("(a) Benign transforms stay below the threshold", loc="left")
    style(a)

    boxes = [("box0.0025", 0.25), ("box0.005", 0.5), ("box0.01", 1.0), ("box0.02", 2.0), ("box5", 5.0)]
    xs = [x for _, x in boxes]
    det = [s[k]["verdict_correct"] / s[k]["archives"] for k, _ in boxes]
    rec = [s[k]["frame_recall_mean"] for k, _ in boxes]
    b.plot(xs, [100 * v for v in det], color=BLUE, marker="o", linewidth=1.6, ms=5,
           mec="white", mew=0.6, label="archives detected")
    b.plot(xs, [100 * v for v in rec], color=ORANGE, marker="s", linestyle="--", linewidth=1.6,
           ms=4.5, mec="white", mew=0.6, label="tampered frames located")
    for (k, x), v in zip(boxes, det):
        b.annotate(f"{s[k]['verdict_correct']}/{s[k]['archives']}", (x, 100 * v), xytext=(0, 5),
                   textcoords="offset points", ha="center", fontsize=6.5, color=INK)
    b.set_xscale("log")
    b.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    b.set_xticks(xs)
    b.set_xticklabels(["0.25", "0.5", "1", "2", "5"])
    b.set_xlabel("black-box area (% of the frame, log scale)")
    b.set_ylabel("detected / located (%)")
    b.set_ylim(70, 106)
    b.legend(loc="lower right", frameon=False)
    b.set_title("(b) Tamper detection vs box size", loc="left")
    style(b, "both")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{out}/fig_forensics.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default="paper/figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_roi(a.out)
    notes = fig_storage(a.out)
    fig_forensics(a.out)
    for cam, (be, r0, y0) in notes.items():
        print(f"{cam}: break-even {be:.2f} onsets/h; measured {r0} onsets/h -> {y0:+.1f} %")
    print("wrote", ", ".join(sorted(f for f in os.listdir(a.out) if f.endswith(".pdf"))))


if __name__ == "__main__":
    main()
