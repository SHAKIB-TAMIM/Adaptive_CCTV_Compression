# Journal Publication Upgrade Plan

**Goal:** Transform the capstone prototype into a journal-publishable contribution:
a risk-aware adaptive CCTV compression system that demonstrably saves remarkable
bandwidth AND storage on realistic surveillance content, with task-aware
(detection-preserving) evaluation and forensic integrity.

**Target claim (the paper's headline, to be earned by experiments):**
> "On N static-camera surveillance sequences, the proposed risk-aware pipeline
> reduces bitrate by 40–60% at matched ROI quality with ≤1 pt detection-mAP
> drop, and reduces 24-hour storage by 80–95% versus uniform continuous
> encoding, while preserving tamper-evident event integrity."

**Candidate venues (pick in Phase 0):**
- Journal of Real-Time Image Processing (Springer) — best fit for edge prototype
- Journal of Visual Communication and Image Representation (Elsevier)
- Signal Processing: Image Communication (Elsevier)
- IEEE Access (broad scope, fast)
- IEEE TCSVT (stretch; only if results are very strong)

---

## Phase 0 — Scoping decisions ✅ DECIDED 2026-11-10
- [x] 0.1 Target venue: **Journal of Real-Time Image Processing (Springer)**;
      fallback IEEE Access if speed becomes critical.
- [x] 0.2 Contribution list frozen as proposed: (i) encoder-native risk-aware
      ROI rate control, (ii) state-driven spatio-temporal adaptation with event
      buffering, (iii) task-aware + forensic joint evaluation protocol,
      (iv) open reproducibility package.
- [x] 0.3 Go/no-go gates G1–G3 confirmed as written below.
- [x] 0.4 Own static-camera footage: yes, multiple scenes (quiet + busy,
      incl. night session).

## Phase 1 — Repair the evidence base (prerequisite, ~1 week)
The current thesis mixes superseded v4 numbers with validated v5 numbers.
The journal manuscript must be born from ONE consistent evidence set.
- [ ] 1.1 Declare `experiments/phase4_sota_v5_common_ladder_20261024/` the
      canonical Phase 4 run; mark v4/v3 dirs as superseded (README in each).
- [ ] 1.2 Reconcile all numbers: Abstract, §3.8.4, Table 3.1, §10.1,
      §10.5.1–10.5.3, §10.6, §10.7, §11.1–11.2 → v5 values
      (+0.393–0.645 dB ROI-PSNR, −8.62%/−8.14% ROI BD-rate, 32 outputs,
      11,793.7 s). State BD-rate sign convention once.
- [ ] 1.3 Fix Figure 10.2 placeholder (insert experiments/phase2_calibration/
      roc_pr_full_apparent.png) and listed typos.
- [ ] 1.4 Build a claims matrix (claim → evidence file → script → commit hash)
      as the manuscript's backbone.

## Phase 2 — Core algorithm upgrades (the publication-maker, ~3–4 weeks)

### W1. Encoder-native ROI QP (replaces downscale-and-restore)
- [ ] 2.1 Implement ROI via ffmpeg `addroi` filter (AVRegionOfInterest side
      data) with libx264/libx265; fall back to x265 `--qpfile` per-frame/CTU
      offsets if addroi support is insufficient.
- [ ] 2.2 Map allocator output → per-region QP offsets (HIGH: −2..0,
      MEDIUM: 0..+2, background: +6..+12 by state).
- [ ] 2.3 Validate: no more global-PSNR collapse; background degrades
      gracefully; single encode pass.

### W2. Static-camera temporal redundancy exploitation
- [ ] 2.4 Background model (temporal median / MOG2) per camera; detect
      static-camera mode automatically (global-motion estimate).
- [ ] 2.5 Long-GOP + scenecut-off + high background QP in NORMAL state;
      periodic background refresh (e.g., every 10 s).
- [ ] 2.6 Optional codec-independent mode: composite = cached background +
      ROI overlay (document as a storage-tier option, not the main path).

### W3. Risk-state spatio-TEMPORAL adaptation (storage headline)
- [ ] 2.7 Adaptive frame rate per state: NORMAL 1–5 fps, ALERT 10–15 fps,
      CRITICAL native fps + full resolution (pre/post event buffer unchanged).
- [ ] 2.8 24-hour duty-cycle storage model + ≥2 real multi-hour recordings
      (one quiet, one busy) → measured GB/day vs uniform baseline.
- [ ] 2.9 Prove zero missed CRITICAL events under frame-rate reduction
      (event recall vs ground-truth event list).

### W4. Make the evaluated method = the designed method
- [ ] 2.10 Wire `evaluation/rate_allocator.py` (RateAllocator) into the
      evaluated pipeline as Method E; keep fixed-scale heuristic as ablation.

## Phase 3 — Dataset & baseline expansion (~2 weeks, overlaps Phase 2)
- [ ] 3.1 Assemble ≥6–10 sequences: CDnet-2014 static scenes (baseline/
      highway, pedestrians, streetCornerAtNight + more), VIRAT or UA-DETRAC
      clips, own static-mount recordings (day/night/crowded/empty).
      Keep motion_only.mp4 as the adversarial/worst-case sequence (honesty
      narrative survives).
- [ ] 3.2 Calibration labels across ≥3 videos with positives in each →
      non-degenerate LOVO.
- [ ] 3.3 Baselines: (A) uniform; (B) encoder-native ROI with naive full-
      detector boxes (no risk state); (C) fixed-ROI (center/zone); (D) prior
      fg/bg split; (E) proposed full system. Codecs: H.264, HEVC, AV1
      (SVT-AV1; `run_av1_benchmark.py` exists).

## Phase 4 — Task-aware + rigorous metrics (~2 weeks)
- [ ] 4.1 Detection-preservation metric: mAP of an INDEPENDENT detector
      (e.g., YOLOv8s or Faster R-CNN) on decoded vs source frames —
      removes the "same detector = consistency only" criticism.
- [ ] 4.2 Proper BD-rate per sequence with overlap gating (reuse validate_bd.py);
      report mean ± 95% CI across sequences; Wilcoxon signed-rank vs uniform.
- [ ] 4.3 Systems metrics: end-to-end latency breakdown, FPS, CPU/RAM,
      energy (energy_monitor.py), multi-camera scalability (scripts exist).
- [ ] 4.4 Forensic upgrade (novelty bump): add perceptual-hash (pHash)
      secondary chain for recompression-tolerant verification alongside the
      exact-byte SHA-256 chain; re-run Phase 3 protocol + new tamper types.

## Phase 5 — Ablations (~1 week)
- [ ] 5.1 Ablate: risk states on/off, temporal adaptation on/off, ROI QP
      on/off, allocator vs fixed scales, hysteresis on/off, TTL persistence
      on/off. (ablation_study.py exists as scaffold.)
- [ ] 5.2 Sensitivity: risk thresholds, QP offsets, background refresh period.

## Phase 6 — Manuscript (~2–3 weeks)
- [ ] 6.1 Rewrite in journal structure (not capstone chapters): Intro,
      Related Work (condense 45 refs, add 2024–2026 VCM/ROI works), Method,
      Experiments, Discussion, Limitations, Conclusion.
- [ ] 6.2 Headline results from Phases 2–5; motion_only becomes the honest
      failure-mode analysis subsection.
- [ ] 6.3 Reproducibility package: public repo tag, scripts, seeds, data
      pointers, claims matrix as supplementary.
- [ ] 6.4 Internal review pass + supervisor review + submission.

---

## Gates (go/no-go after Phase 4)
- **G1 (bandwidth):** ≥40% bitrate reduction vs uniform at matched ROI-PSNR
  and ≤1 pt independent-mAP drop, on ≥5 static sequences.
- **G2 (storage):** ≥70% 24-hour storage reduction with 100% CRITICAL event
  recall.
- **G3 (validity):** BD-rate gates pass on all primary sequences.
- **Fallback if gates fail:** reposition as a systems + forensic-integrity +
  evaluation-methodology paper (IEEE Access / JRTIP systems track) rather
  than a compression-gain paper.

## Estimated total: 10–13 weeks part-time.
Order of execution: Phase 1 → W1 → W2+W3 (parallel) → Phase 3 → Phase 4 →
Phase 5 → Phase 6. Phase 0 decisions first, in the next working session.
