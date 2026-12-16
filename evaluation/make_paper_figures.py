#!/usr/bin/env python3
"""Paper figures (task 6.6), drawn only from the final evidence files.

    python3 evaluation/make_paper_figures.py [--out paper/figures]

fig_roi.pdf        (a) ROI BD-rate vs uniform per held-out scene, balanced and
                   aggressive offsets, mean with 95 % bootstrap CI over all scenes
                   (C47, C86) and over the fixed cameras (C93, C94);
                   (b) bitrate cut at matched ROI quality vs ROI coverage (C33, C34)
fig_storage.pdf    (a) hand-set rule: storage cut vs uniform recording, continuous
                   stream plus one H.264 archive per CRITICAL onset, as a function
                   of the onset rate (C44, C46, C57); (b) calibrated rule: what the
                   three cameras store, by state (C78, C81, C89, C91)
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
# the six scenes added later (C85, C86): open markers
NEW = f"{E}/new_scenes_20261211/run"
# the same results on the fixed cameras only: 6 of the eight, 12 of the fourteen (C93, C94)
FIXED = f"{E}/fixed_camera_20261216/results.json"
# the hand-set rule's final state (corridor complete, gym stopped after 25 of 44 clips)
ARCHIVE = f"{E}/archive_cost_handset_final_20261216/results.json"
# the calibrated (learned) rule: archive term and onset rates on MEVA, the full ADOC day, bytes by state
ARCHIVE_CAL = f"{E}/archive_cost_cal_gym/results.json"
MEVA_CAL = f"{E}/meva_longrun_cal_20261211/summary.json"
ADOC = f"{E}/adoc_24h_20261211/adoc_read.json"
BY_STATE = f"{E}/storage_by_state_20261216/results.json"
FOREN = f"{E}/forensics_v2_20261207/summary.json"
RULE = f"{E}/forensics_v2_20261207/rule.json"

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
# surveillance states are ordered, so they take one hue from light to dark
STATE_RAMP = {"normal": "#bfd8d2", "alert": "#6fa79c", "critical": "#23594f"}
BAL, AGG = "S3[qh-0.05,qbg0.05]", "S3[qh-0.05,qbg0.15]"
# * = filmed by a moving camera (C93); the G1 gate had registered both clips as static
SCENE = {"day_person": "day person*", "highway": "highway", "night": "night drive*",
         "pedestrians": "pedestrians", "streetCorner": "street corner",
         "ucf_fight": "UCF fight", "ucf_normal15": "UCF normal 15",
         "ucf_normal50": "UCF normal 50", "meva_G328": "MEVA G328", "meva_G339": "MEVA G339",
         "meva_G424": "MEVA G424", "meva_G436": "MEVA G436", "pets2006": "PETS2006",
         "winterStreet": "winter street"}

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
    old, new = json.load(open(STATS)), json.load(open(f"{NEW}/stats_test.json"))
    pooled = json.load(open(f"{NEW}/stats_pooled14.json"))
    fixed = json.load(open(FIXED))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 4.1), gridspec_kw={"width_ratios": [1.1, 1]})
    arms = ((BAL, BLUE, "o", "balanced ($q_b=+0.05$)", 0.18), (AGG, ORANGE, "s", "aggressive ($q_b=+0.15$)", -0.18))

    # bottom to top: the eight G1 scenes, their mean and that of the six fixed cameras among
    # them, the six new scenes, the mean of all 14 and of the twelve fixed cameras
    ticks, names, top, lo_x = [], [], 0.0, 0.0
    for st, mean_of, is_new, mean_name, fix in (
            (old, old, False, "mean of 8 (95 % CI)", ("6 fixed", "mean of 6 fixed")),
            (new, pooled, True, "mean of 14 (95 % CI)", ("12 fixed", "mean of 12 fixed"))):
        bal = st["arms"][BAL]["roi_psnr"]["per_scene"]
        scenes = sorted(st["sequences"], key=lambda q: bal[q], reverse=True)
        y = [top + k for k in range(len(scenes))]
        m = y[-1] + 1.5
        for arm, col, mk, lab, dy in arms:
            per = st["arms"][arm]["roi_psnr"]["per_scene"]
            a.scatter([per[q] for q in scenes], y, s=20, marker=mk, zorder=3, linewidth=0.9 if is_new else 0.6,
                      facecolor="white" if is_new else col, edgecolor=col if is_new else "white",
                      label=None if is_new else lab)
            for row, mean in ((m, mean_of["arms"][arm]["roi_psnr"]),
                              (m + 1.1, fixed[fix[0]]["bd_vs_uniform"][arm]["roi_psnr"])):
                lo, hi = mean["ci95_boot"]
                a.errorbar(mean["mean"], row + dy, xerr=[[mean["mean"] - lo], [hi - mean["mean"]]], fmt=mk,
                           color=col, ms=4.5, capsize=2, elinewidth=1.2, mec="white", mew=0.6, zorder=3)
                lo_x = min(lo_x, lo)
            lo_x = min(lo_x, *[per[q] for q in scenes])
        ticks += y + [m, m + 1.1]
        names += [SCENE[q] for q in scenes] + [mean_name, fix[1]]
        top = m + 2.8
        if not is_new:
            a.axhline(m + 1.95, color=GRID, linewidth=0.8)
    a.axvline(0, color=INK2, linewidth=0.6)
    a.set_yticks(ticks)
    a.set_yticklabels(names)
    a.set_ylim(-4.1, ticks[-1] + 0.8)
    a.set_xlabel("ROI BD-rate vs uniform (%)  (negative = fewer bits)")
    a.set_xlim(10 * int(lo_x // 10) - 2, 5)
    a.scatter([], [], s=20, marker="o", facecolor="white", edgecolor=INK2, linewidth=0.9, label="open: scene added later")
    a.plot([], [], linestyle="none", marker="$*$", color=INK2, markersize=4, label="filmed by a moving camera")
    a.legend(loc="lower left", frameon=False, handletextpad=0.3, labelspacing=0.25)
    a.set_title("(a) ROI BD-rate per held-out scene", loc="left")
    style(a)

    offset = {"pets2006": (5, 4), "meva_G424": (3, -11), "meva_G339": (5, -6), "winterStreet": (5, 5),
              "meva_G436": (5, 6), "ucf_normal15": (5, -4), "ucf_normal50": (-5, -2)}
    left = ("meva_G424", "ucf_normal50")   # labels that end at the marker
    for cov_path, ver_path, is_new in ((COVER, VERDICT, False), (f"{NEW}/g1_map_ci.json", f"{NEW}/g1_verdict.csv", True)):
        cov = json.load(open(cov_path))["scene_coverage"]
        rows = list(csv.DictReader(open(ver_path)))
        for arm, col, mk, lab, _ in arms:
            pts = [(cov[r["scene"]]["roi_area_pct"], float(r["bitrate_cut_interp_pct"]), r["scene"])
                   for r in rows if r["arm"] == arm and r["bitrate_cut_interp_pct"] not in ("", "None")]
            b.scatter([q[0] for q in pts], [q[1] for q in pts], s=20, marker=mk, zorder=3,
                      linewidth=0.9 if is_new else 0.6, facecolor="white" if is_new else col,
                      edgecolor=col if is_new else "white")
            if arm == BAL:
                for x, yv, q in pts:
                    b.annotate(SCENE[q], (x, yv), xytext=offset.get(q, (4, -2)), textcoords="offset points",
                               ha="right" if q in left else "left", fontsize=6, color=INK2)
    b.axhline(40, color=INK, linewidth=0.8, linestyle="--")
    b.text(72, 37.4, "G1 target: 40 % cut", ha="right", fontsize=6.5, color=INK)
    b.set_xlabel("ROI coverage (% of the frame)")
    b.set_ylabel("cut at matched ROI quality (%)")
    b.set_xlim(0, 81)
    b.set_title("(b) Matched-quality cut vs ROI coverage", loc="left")
    style(b, "both")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{out}/fig_roi.pdf")
    plt.close(fig)


def fig_storage(out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.75), gridspec_kw={"width_ratios": [1, 1.12]})
    notes = storage_vs_onsets(a)
    storage_by_state(b)
    fig.tight_layout(w_pad=1.3)
    fig.savefig(f"{out}/fig_storage.pdf")
    plt.close(fig)
    return notes


def storage_vs_onsets(ax):
    """Hand-set rule: the stream's cut minus one archive per onset."""
    d = json.load(open(ARCHIVE))["storage"]
    r_max, notes = 75.0, {}
    for cam, lab, col, ls, mk in (("G423", "corridor", BLUE, "-", "o"), ("G299", "gym", ORANGE, "--", "s")):
        c = d[cam]
        base = c["arms"]["W3-tuned"]["none"]["cut_pct"]
        per = c["per_onset_mb"]["video"] / (c["uniform_gb_per_hour"] * 1000.0) * 100.0
        ax.plot([0, r_max], [base, base - per * r_max], color=col, linestyle=ls, linewidth=1.6,
                label=f"{lab}: {per:.1f} % per onset/h")
        r0, meas = c["onsets_per_hour"], c["arms"]["W3-tuned"]["video"]
        lo, hi = meas["ci95"]
        ax.errorbar(r0, meas["cut_pct"], yerr=[[meas["cut_pct"] - lo], [hi - meas["cut_pct"]]],
                    fmt=mk, color=col, ms=5, capsize=2, elinewidth=1.1, mec="white", mew=0.6, zorder=4)
        notes[cam] = (base / per, r0, meas["cut_pct"])
    ax.axhline(0, color=INK2, linewidth=0.6)
    ax.axhline(70, color=INK, linewidth=0.8, linestyle=":")
    ax.text(r_max, 76, "G2 target: 70 % cut", ha="right", fontsize=6.5, color=INK)
    for cam, xy, ha in (("G423", (-9, -3), "right"), ("G299", (8, 11), "left")):
        _, r0, y0 = notes[cam]
        ax.annotate(f"{r0:.1f} onsets/h, {y0:+.0f} %".replace("-", "\u2212"), (r0, y0), xytext=xy,
                    textcoords="offset points", ha=ha, fontsize=6.5, color=INK)
    ax.text(1.5, -327, f"break-even: {notes['G423'][0]:.1f} (corridor), {notes['G299'][0]:.1f} (gym)",
            fontsize=6.5, color=INK2)
    ax.set_xlim(0, r_max)
    ax.set_ylim(-340, 100)
    ax.set_xlabel("CRITICAL onsets per hour")
    ax.set_ylabel("storage cut vs uniform (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.15), frameon=False, handlelength=1.9, labelspacing=0.25,
              fontsize=6.5)
    ax.set_title("(a) Hand-set rule: cut vs onset rate", loc="left")
    style(ax, "both")
    return notes


def storage_by_state(ax):
    """Calibrated rule: what each camera stores, in % of uniform recording."""
    state = json.load(open(BY_STATE))["cameras"]
    cal, meva = json.load(open(ARCHIVE_CAL))["storage"], json.load(open(MEVA_CAL))
    adoc = json.load(open(ADOC))
    walk = adoc["storage"]["day+night"]["arms"]["W3-tuned"]["with_archives"]
    rows = [("corridor", "G423", meva["G423"]["critical_onsets_per_hour"], cal["G423"]["arms"]["W3-tuned"]["video"]),
            ("gym", "G299", meva["G299"]["critical_onsets_per_hour"], cal["G299"]["arms"]["W3-tuned"]["video"]),
            ("walkway, 24 h", "ADOC", adoc["occupancy"]["learned"]["day+night"]["onsets_per_hour"], walk)]
    for y, (_, cam, _, total) in enumerate(rows):
        arm, left = state[cam]["arms"]["W3-tuned"], 0.0
        parts = [(arm["pct_of_uniform"][s], STATE_RAMP[s], None, s.upper()) for s in STATE_RAMP]
        parts.append((arm["archives_pct_of_uniform"], "white", "/////", "event clips"))
        for width, face, hatch, lab in parts:
            ax.barh(y, width, left=left, height=0.5, facecolor=face, hatch=hatch, linewidth=0.6,
                    edgecolor=STATE_RAMP["critical"] if hatch else "white", zorder=2,
                    label=lab if y == 0 else None)
            left += width
        lo, hi = (100 - v for v in reversed(total["ci95"]))
        ax.errorbar(left, y, xerr=[[left - lo], [hi - left]], fmt="none", ecolor=INK, elinewidth=0.9,
                    capsize=2, zorder=4)
        cut = total["cut_pct"]
        ax.text(hi + 3, y, f"{abs(cut):.1f} % {'less' if cut > 0 else 'more'}", va="center", fontsize=7, color=INK)
    ax.axvline(100, color=INK2, linewidth=0.8, zorder=1)
    ax.axvline(30, color=INK, linewidth=0.8, linestyle=":", zorder=3)
    ax.text(31.5, -0.62, "G2 target", fontsize=6.5, color=INK, va="center")
    ax.text(101.5, -0.62, "uniform recording", fontsize=6.5, color=INK2, va="center")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{name}\n{rate:.3g} onsets/h" for name, _, rate, _ in rows])
    ax.set_ylim(2.5, -0.85)
    ax.set_xlim(0, 218)
    ax.set_xlabel("storage (% of uniform recording)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), frameon=True, facecolor="white", edgecolor="none",
              framealpha=1.0, handlelength=1.3, handletextpad=0.5, labelspacing=0.25)
    ax.set_title("(b) Calibrated rule: storage by state", loc="left")
    style(ax, "x")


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
