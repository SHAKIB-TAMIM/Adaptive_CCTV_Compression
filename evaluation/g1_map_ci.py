#!/usr/bin/env python3
"""
G1 robustness: how much of the mAP@0.5 drop in g1_verdict.csv is
measurement noise? Uses only the Faster R-CNN detections cached by the
verdict run (frcnn/*.json); the detector is not re-run.

For every matched (scene, arm) of the verdict:
  * point estimates are recomputed and must reproduce the verdict's mAP;
  * paired frame bootstrap (2000 resamples, seed 0): the same resampled
    frames and pseudo ground truth score both the uniform@CRF28 reference
    encode and the arm's matched encode -> 95 % CI of the mAP drop;
  * pooled AP@0.5 (all kept classes in one ranked list, class-aware
    matching) -> less sensitive to rare classes than the class-mean mAP;
  * resolution: the mAP swing one instance of the rarest reference class
    can cause (100 / (classes * instances of that class), in points).

Per-frame matching is independent of other frames (greedy VOC matching in
score order within a frame), so each frame's TP/FP flags are computed once
and bootstrap samples only re-rank them.

Usage:
  python3 evaluation/g1_map_ci.py --out experiments/g1_calibration_20261117
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import independent_map as im  # noqa: E402

B, SEED = 2000, 0


def frame_flags(ref_fr, test_fr):
    """{label: (n_gt, [(score, tp), ...])} for one frame, matching exactly
    as independent_map.ap50 does."""
    out = {}
    for c in {d["label"] for d in ref_fr} | {d["label"] for d in test_fr}:
        gts = [d["bbox"] for d in ref_fr if d["label"] == c]
        preds = sorted([(d["score"], d["bbox"]) for d in test_fr if d["label"] == c],
                       reverse=True)
        used, fl = [False] * len(gts), []
        for s, bb in preds:
            best, bj = 0.0, -1
            for j, g in enumerate(gts):
                v = im._iou(bb, g)
                if v > best:
                    best, bj = v, j
            if best >= 0.5 and not used[bj]:
                used[bj] = True
                fl.append((s, 1))
            else:
                fl.append((s, 0))
        out[c] = (len(gts), fl)
    return out


def _ap(npos, ranked):
    """VOC all-point AP from [(score, pos, tp)] (pos breaks ties like the
    verdict's global sort on (score, frame index))."""
    ranked = sorted(ranked, reverse=True)
    tp = np.cumsum([t for _, _, t in ranked]) if ranked else np.array([0])
    fp = np.cumsum([1 - t for _, _, t in ranked]) if ranked else np.array([0])
    recall = tp / npos
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def scores(flags, frames):
    """(class-mean mAP, pooled AP) over the given frame list (may repeat)."""
    per_c, pooled, npos_all = {}, [], 0
    for pos, f in enumerate(frames):
        for c, (n, fl) in flags[f].items():
            npos, lst = per_c.setdefault(c, [0, []])
            per_c[c][0] = npos + n
            lst.extend((s, pos, t) for s, t in fl)
    aps = []
    for c, (npos, lst) in per_c.items():
        if npos == 0:
            continue
        aps.append(_ap(npos, lst))
        pooled.extend(lst)
        npos_all += npos
    if not aps:
        return None, None
    return float(np.mean(aps)), _ap(npos_all, pooled)


def coverage(out, scene, win=15, max_regions=8, pad=8, min_size=64, cache_path=None,
             split="test"):
    """Mechanism stats for one segment (default TEST), using the exact ROI regions the
    G1 S3 encodes used (native_roi_encoder graph mode: per 15-frame window,
    union of all cached boxes -> merge_boxes; every cached box, 'low'
    included, becomes an ROI because addroi_chain maps it to q_med):
      roi_area_pct     mean share of the frame inside an ROI region;
      unprotected_pct  share of Faster R-CNN reference objects (the G1
                       pseudo ground truth) less than half covered by an
                       ROI region, i.e. coded at the BACKGROUND offset.
    cache_path: another box cache in the same format (e.g. the motion boxes
    of an M-motion arm); default the S3 detection cache.
    split="dev": ROI area only (the coverage rule's band, no reference objects)."""
    import cv2
    import native_roi_encoder as nre
    cache = json.loads(Path(cache_path or out / "caches" / f"{scene}__{split}.json").read_text())
    cap = cv2.VideoCapture(str(out / "segments" / f"{scene}__{split}.mp4"))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    per = {e["frame_idx"]: e.get("boxes", []) for e in cache}
    masks, areas = [], []
    for a in range(0, n, win):
        b = min(a + win, n)
        boxes = [bx for f in range(a, b) for bx in per.get(f, [])]
        rects = nre.merge_boxes(boxes, max_regions, pad, W, H, min_size) if boxes else []
        m = np.zeros((H, W), bool)
        for x1, y1, x2, y2, _ in rects:
            m[int(y1):int(y2), int(x1):int(x2)] = True
        masks.append(m)
        areas.append((b - a) * m.mean())
    if split != "test":
        return {"frame_wh": [W, H], "roi_area_pct": round(100 * sum(areas) / n, 2)}
    ref = json.loads((out / "frcnn" / f"frcnn_ref_{scene}__test.json").read_text())
    tot, unprot, by_cls = 0, 0, {}
    for fi, dets in zip(ref["idx"], ref["dets"]):
        m = masks[fi // win]
        for d in dets:
            x1, y1, x2, y2 = (int(round(v)) for v in d["bbox"])
            sub = m[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
            cov = float(sub.mean()) if sub.size else 0.0
            c = im.KEEP[d["label"]]
            t, u = by_cls.get(c, (0, 0))
            tot += 1
            if cov < 0.5:
                unprot += 1
                u += 1
            by_cls[c] = (t + 1, u)
    return {"frame_wh": [W, H], "roi_area_pct": round(100 * sum(areas) / n, 2),
            "ref_objects": tot,
            "unprotected_pct": round(100 * unprot / tot, 1) if tot else None,
            "unprotected_by_class": {c: f"{u}/{t}" for c, (t, u) in sorted(by_cls.items())}}


def load(path):
    return json.loads(Path(path).read_text())["dets"]


def test_cache(frcnn, stem):
    hits = sorted(frcnn.glob(f"frcnn_test_{stem}_*.json"))
    if len(hits) != 1:
        raise SystemExit(f"expected one detection cache for {stem}, found {len(hits)}")
    return load(hits[0])


def stem(scene, arm, crf):
    return f"{scene}__{arm.replace('[', '_').replace(']', '').replace(',', '_')}__crf{crf}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    frcnn = out / "frcnn"
    verdict = list(csv.DictReader(open(out / "g1_verdict.csv")))
    rng = np.random.default_rng(SEED)
    rows = []
    for v in verdict:
        if v["matched"] != "True":
            continue
        sc, arm = v["scene"], v["arm"]
        ref = load(frcnn / f"frcnn_ref_{sc}__test.json")
        uni = test_cache(frcnn, stem(sc, "A0-uniform", v["ref_crf"]))
        enc = test_cache(frcnn, stem(sc, arm, v["crf"]))
        fu = [frame_flags(r, t) for r, t in zip(ref, uni)]
        fa = [frame_flags(r, t) for r, t in zip(ref, enc)]
        F = list(range(len(ref)))
        mu, pu = scores(fu, F)
        ma, pa = scores(fa, F)
        # must reproduce the verdict's numbers (the verdict rounds each
        # per-class AP to 4 dp before averaging -> up to ~1.5e-4 apart)
        assert abs(mu - float(v["ref_map50"])) < 2e-4, (sc, arm, mu, v["ref_map50"])
        assert abs(ma - float(v["map50"])) < 2e-4, (sc, arm, ma, v["map50"])
        d_map, d_pool = [], []
        for _ in range(B):
            idx = rng.integers(0, len(F), len(F)).tolist()
            bu, bpu = scores(fu, idx)
            ba, bpa = scores(fa, idx)
            if bu is None:
                continue
            d_map.append(100 * (bu - ba))
            d_pool.append(100 * (bpu - bpa))
        counts = {}
        for fr in ref:
            for d in fr:
                counts[im.KEEP[d["label"]]] = counts.get(im.KEEP[d["label"]], 0) + 1
        rows.append({
            "scene": sc, "arm": arm, "crf": int(v["crf"]),
            "bitrate_cut_pct": float(v["bitrate_cut_pct"]),
            "bitrate_cut_interp_pct": float(v["bitrate_cut_interp_pct"])
            if v["bitrate_cut_interp_pct"] else None,
            "map_drop_pts": round(100 * (mu - ma), 2),
            "map_drop_ci95": [round(float(np.percentile(d_map, 2.5)), 2),
                              round(float(np.percentile(d_map, 97.5)), 2)],
            "pooled_ap_ref": round(pu, 4), "pooled_ap": round(pa, 4),
            "pooled_drop_pts": round(100 * (pu - pa), 2),
            "pooled_drop_ci95": [round(float(np.percentile(d_pool, 2.5)), 2),
                                 round(float(np.percentile(d_pool, 97.5)), 2)],
            "ref_instances": counts,
            "resolution_pts": round(100 / (len(counts) * min(counts.values())), 2),
            "g1_scene_pass": v["g1_scene_pass"] == "True",
        })
        r = rows[-1]
        print(f"{sc:13s} {arm:22s} drop {r['map_drop_pts']:7.2f} CI {r['map_drop_ci95']} "
              f"pooled {r['pooled_drop_pts']:7.2f} CI {r['pooled_drop_ci95']} "
              f"res {r['resolution_pts']}", flush=True)

    summ = {}
    for arm in sorted({r["arm"] for r in rows}):
        rr = [r for r in rows if r["arm"] == arm]
        summ[arm] = {
            "scenes": len(rr),
            "detection_kept_point": sum(r["map_drop_pts"] <= 1 for r in rr),
            "detection_kept_ci_upper_le1": sum(r["map_drop_ci95"][1] <= 1 for r in rr),
            "detection_loss_significant": sum(r["map_drop_ci95"][0] > 1 for r in rr),
            "pooled_kept_point": sum(r["pooled_drop_pts"] <= 1 for r in rr),
            "pooled_loss_significant": sum(r["pooled_drop_ci95"][0] > 1 for r in rr),
            "median_resolution_pts": float(np.median([r["resolution_pts"] for r in rr])),
            # upper bound on G1 if the mAP criterion were dropped entirely
            "scenes_cut_ge40_ladder": sum(r["bitrate_cut_pct"] >= 40 for r in rr),
            "scenes_cut_ge40_interp": sum((r["bitrate_cut_interp_pct"] or -1e9) >= 40 for r in rr),
            "g1_pass_possible_ignoring_map": sum((r["bitrate_cut_interp_pct"] or -1e9) >= 40
                                                 for r in rr) >= 5,
        }
    cov = {}
    for sc in sorted({r["scene"] for r in rows}):
        cov[sc] = coverage(out, sc)
        c = cov[sc]
        print(f"{sc:13s} ROI area {c['roi_area_pct']:6.2f}%  unprotected ref objects "
              f"{c['unprotected_pct']}% {c['unprotected_by_class']}", flush=True)
    with open(out / "g1_map_ci.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "g1_map_ci.json").write_text(json.dumps({"bootstrap": {"resamples": B, "seed": SEED},
                                                    "per_arm": summ, "scene_coverage": cov,
                                                    "rows": rows}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
