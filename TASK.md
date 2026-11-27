# TASK.md — Journal Upgrade Task Tracker

> Working checklist for the journal-publication upgrade. Source plan: [docs/UPGRADE_PLAN.md](docs/UPGRADE_PLAN.md)
> Legend: `[ ]` pending · `[x]` done · `[~]` in progress · `[-]` skipped/descoped
> Rule: one task is completed → it gets marked here in the same session, with date.

**Last updated:** 2026-11-27 (Phases 0–1 complete ✅; Phase 2 done except 2.14 — MEVA long-run in progress; gates: G1 FAIL, G3 PASS, G2 pending)

---

## Phase 0 — Scoping decisions ✅ (completed 2026-11-10)
- [x] 0.1 Choose target journal → **Journal of Real-Time Image Processing (Springer)**. Fallback if speed becomes critical: IEEE Access.
- [x] 0.2 Freeze contribution list → **frozen as proposed**: (i) encoder-native risk-aware ROI rate control; (ii) state-driven spatio-temporal adaptation with tamper-evident event buffering; (iii) joint task-aware + forensic evaluation protocol; (iv) open reproducibility package. (Audio pipeline stays a system feature, not a claimed contribution.)
- [x] 0.3 Confirm go/no-go gates → **confirmed as proposed**: G1 ≥40% bitrate cut @ matched ROI quality, ≤1 pt mAP drop, ≥5 static scenes; G2 ≥70% 24h storage cut @ 100% CRITICAL recall; G3 BD-rate validity on all primary sequences. Fallback: systems+forensics repositioning.
- [x] 0.4 Own static-camera footage → **yes, multiple scenes** (≥2 locations: quiet + busy, incl. at least one night session). Feeds tasks 2.14 and 3.3.

## Phase 1 — Repair the evidence base ✅ (completed 2026-11-10)
- [x] 1.1 `experiments/phase4_sota_v5_common_ladder_20261024/CANONICAL.md` written; SUPERSEDED.md added to all 8 older/diagnostic phase4 dirs
- [x] 1.2 Abstract rewritten to v5 (modest positive ROI result, −8.62%/−8.14% BD-rate, costs stated)
- [x] 1.3 §3.8.4 → common ladder, 32 outputs, 11,793.7 s, --skip-det note; Table 3.1 → signed BD-rates + convention + outputs + runtime rows
- [x] 1.4 §10.1 → v5 run shape + both git commits (7e08016 Phases 1–3, 5d42689 Phase 4); §10.5.1 → v5 operating points incl. per-target ROI gains
- [x] 1.5 Table 10.5 → v5 CSV values; RESULT text now agrees with table (+0.62 dB @600kbps, costs quantified)
- [x] 1.6 §10.5.3 → −8.62%/−8.14% with v5 gate details; global BD-rate withheld (2 anchor points < 4-point gate); C N/A reason corrected
- [x] 1.7 §10.6 reframed (modest positive bounds literature claims; dangling sentence fixed); §10.7 adds skipped recount + demotes v4 figures explicitly
- [x] 1.8 §11.1 RQ3 now coherent v5 (positively within bounded scope); §11.2 updated (recount, withheld global BD, v4 figures demoted)
- [x] 1.9 Figure 10.2 renders in rebuilt PDF (was a build-time placeholder; verified visually p.47)
- [x] 1.10 Typos fixed: Rrame→Frame, nite→night (×2), pers cene→per scene, §9.5 sentence completed; "RESULTS:BD-rate" spacing fixed; "CPUo nly" was only in old build
- [x] 1.11 `docs/claims_matrix.md` created (C1–C22 + demoted list + rules)
- [x] 1.12 PDF rebuilt (pdflatex+bibtex, 0 errors, 0 missing refs/files); Phase-4 figures regenerated from v5 runs.csv; pages 13–14, 45–52, 54–55 visually verified → `Final_Thesis_Paper_1/FINAL_THESIS_BOOK_ADAPTIVE_CCTV_ROI_OPTIMIZED/main.pdf`

## Phase 2 — Core algorithm upgrades

### W1. Encoder-native ROI QP
- [x] 2.1 Spike PASSED (2026-11-10): ffmpeg 6.1.1 `addroi` works with BOTH libx265 and libx264 (no qpfile fallback needed). @600kbps/motion_only, qoffset −0.6 center box: x265 ROI-PSNR 38.96→40.15 (+1.2 dB); x264 35.12→42.96 (+7.8 dB at lower actual rate). x264 responds much more strongly (16px MB granularity vs 64px CTU). Offsets need calibration (−0.6 too aggressive for global quality).
- [x] 2.2 `evaluation/native_roi_encoder.py` implemented (2026-11-10): detection-cache → GOP-aligned chunked addroi chains → closed-GOP segments → lossless concat; box merge (pad 8px, min-size 64px for CTU, ≤8 regions); validated 235/235 frames out. Region ordering resolved empirically: **roi_first** (ROI regions before full-frame bg region) is correct and is the default; bg_first inverts the effect (ROI 30.18 dB — never use).
- [x] 2.3 Priority→qoffset mapping implemented: HIGH −0.30, MED −0.15, BG +0.25 (CLI-tunable `--q-high/--q-med/--q-bg`); calibration of values deferred to 5.6 as planned
- [x] 2.4 Integrated as `E-native_roi` in `evaluation/phase4_sota.py` (2026-11-10): METHOD_TARGETS + BD_ELIGIBLE + dispatch + `encode_native_roi()` wrapper; validated under the locked protocol (`experiments/phase4_methodE_smoke_20261110/`): @600k motion_only → 624.6 kbps, ROI-PSNR **36.03 vs uniform 34.73 (+1.30 dB at −11.2% rate)**, valid HEVC Main/yuv420p/BT.709, 0 failures. Doubles Method D's gain at lower cost. Defaults keep A–D behavior unchanged (E is opt-in via --methods).
- [x] 2.5 Validation COMPLETE (2026-11-10). (a) motion_only @600k under locked phase4 metrics: E 624.6 kbps ROI-PSNR 36.03 vs uniform 703.1/34.73 → +1.30 dB at −11.2% rate. (b) **Static clip** (day_person 720p/300fr excerpt, YOLO cache 647 boxes): native 244.0 kbps ROI 39.59 vs uniform 257.1/36.63 → **+2.96 dB ROI at −5% rate** — static-camera content more than doubles the ROI gain, confirming the paper's central premise. BG penalty (29.5 dB) is the uncalibrated q_bg=+0.25; W2/5.6 address it. Evidence: `experiments/phase4_methodE_smoke_20261110/` (incl. excerpt, cache, static_clip_results.txt, validation_run.log)
- [x] 2.6 (2026-11-27) `edge-node/roi_recorder.py` + `capture_stream.py --record-dir`: stored stream recorded as closed-GOP segments with encoder-native ROI from the node's own detections (NORMAL ROI + BG offset, ALERT ROI, CRITICAL full quality), SHA-256 per segment. End-to-end check of the REAL node (`evaluation/live_roi_smoke.py`: stub server, neutral-offset twin recorder): 2 scenes, **all checks PASS** (445/445 and 510/510 kept frames in hash-verified decodable segments; per-state size/fps; region policy); **bit-reproducible** (178/178 segment hashes). ROI vs neutral: ALERT **+1.18 dB ROI** at +13 % bytes; NORMAL +1.07 dB ROI at −15 % bytes; empty-scene NORMAL −48 % bytes (−2.7 dB BG). Found & fixed two pre-existing live-node performance bugs: (1) optimizer ±1 kbps jitter restarted ffmpeg every ~2 frames (184/192 starts per run → 10/16); (2) `RateAllocator.build_rd_model` was O(n²) in ROIs (~650 crop statistics/frame in a crowd; 846 → 31 ms/frame), fixed with **bit-identical outputs** (`evaluation/test_rate_allocator_equivalence.py`, 400/400 cases) so no published allocator/Method D number changes. `experiments/phase2_live_roi_20261127/SUMMARY.md`

### W2. Static-camera temporal redundancy
- [x] 2.7 (2026-11-16) `evaluation/scene_adaptivity.py`: phase-correlation global motion + MOG2 + temporal-median BG; aspect-preserving analysis (fixed portrait-4K squash). **14/14** static/moving correct (9 static incl. CDnet/UCF, 5 moving incl. 3 synthetic pan/shake + crowd.mp4). Evidence: `experiments/phase2_w2w3_20261116/static_detection.csv`
- [x] 2.8 (2026-11-16) NORMAL config = GOP 300 (~10 s refresh) + scenecut off + native ROI + BG offset on all windows. New single-pass `--mode graph` in `native_roi_encoder.py` decouples ROI updates (15-frame windows) from GOP; `--crf`, `--bg-when-empty`. Live node: per-state GOP in seconds, NORMAL scenecut=0.
- [x] 2.9 (2026-11-17) 140-encode CRF ladder, 4 static clips × 5 arms, 0 failures. Long-GOP alone: **−5.6…−21.3 % global BD-rate** (all 4 clips). NORMAL w/ mild offsets: **ROI BD −21.9/−33.7/−64.6 %**, global +23/+19 % busy scenes, −1.6/−6.7 % sparse. W1 default offsets ≈ ±13–15 QP → global BD +218…+850 % (must calibrate, 5.6). G1 not yet met (1/3 scenes ≥40 %, need ≥5 scenes + mAP). `static_rd/`
- [x] 2.10 (2026-11-20, verdict 2026-11-27) Composite mode `S4-composite` in `evaluation/g1_calibration.py` (causal temporal-median BG, 10 s refresh, ROI pasted, x265). On 8 held-out scenes: ROI BD **−32.97 %** (7/8 valid), but full-frame/BG BD not computable (cached BG caps PSNR, 0/8 overlap) and **significant detection loss on 5/7 scenes** (pooled AP; night −65 pts — anything the ROI detector misses is erased). → **archival tier only, never default.** `experiments/g1_calibration_20261117/SUMMARY.md`

### W3. Risk-state temporal adaptation (storage headline)
- [x] 2.11 (2026-11-16) `edge-node/temporal_policy.py` + `capture_stream.py`: analysis & pre-buffer at native fps, STORED stream decimated by integer stride (NORMAL ~2, ALERT ≥10, CRITICAL native); one encoder restart per state (res+fps+GOP). Unit tests 6/6; live UDP smoke 96/96 frames. ⚠ 2026-11-27: with the optimizer on (default) the live encoder ALSO restarted on every ±1 kbps bitrate change (pre-existing) — fixed under 2.6; now startup + 1 per state change + ≤1 retune / 2 s.
- [x] 2.12 (2026-11-17) Time-based pre (15 s) / post (10 s) windows, full-rate: **65/65 pre, 65/65 post** archives complete. Fixed pre-existing bug: re-trigger inside a post window truncated the earlier archive (31/65 before fix; live node fixed too).
- [x] 2.13 (2026-11-17) Measured per-state rates (CRF 28) × ASSUMED occupancy: 24 h cut quiet 55–72 %, busy 33–52 %; ceiling 58–75 %. **G2 (≥70 %) only on sparse scenes, quiet profile.** NORMAL 2 fps saves far less than 93 % (inter-frame redundancy lost); CRITICAL GOP 0.67 s costs +28–70 %. `state_rates/`
- [ ] 2.14 Record/obtain ≥2 multi-hour real recordings (one quiet, one busy); measure GB/day vs uniform
- [x] 2.15 (2026-11-17) Replay of live logic, 11 clips × 2 hours: W3 **65/65 recall, 0 s delay**; legacy loop slow-down 59/65 (≤2.0 s late); analysis-coupled 42/65 (≤3.1 s) → justifies decoupled design. `event_recall/`

### W4. Evaluate the designed method
- [x] 2.16 (2026-11-20, verdict 2026-11-27) RateAllocator evaluated as its own method `S5-allocator[qbg0.05]` (rate-density → qoffset, clip [−0.30, q_bg]) on the G1 TEST split: ROI BD **−17.45 %** (3/8 valid), full-frame **+83.37 %**, G1 0/8, significant detection loss 2/8. Offsets saturate at −0.30 → matched points at CRF 32–40. **Dominated by fixed S3 offsets → fixed offsets stay the method; allocator becomes the ablation/negative arm (5.4).**

### Gate measurements (Phase 2 evidence; formal go/fallback decision stays at 5.7)
- [x] **G3 — PASS** (2026-11-20): proposed S3 offsets, ROI + full-frame + background BD-rate valid on **8/8** held-out static scenes, both pre-registered candidates (`validate_bd.bd_rate_independent`, ≥4 pts in ≥1 dB overlap).
- [x] **G1 — FAIL** (2026-11-27, pre-registered rule): G1-primary `S3[qh-0.05,qbg0.15]` **0/8**, balanced `S3[qh-0.05,qbg0.05]` **1/8** scenes (need ≥5). Supported instead: ROI BD −31.2 % / −37.1 % (8/8 valid); cut at *exactly* matched ROI quality 32.9 % / 38.3 % mean (≥40 % on 3 / 4 scenes); balanced shows no significant detection loss on 8/8 (pooled AP, paired bootstrap). Causes: (i) matched-quality cut bounded by background share (ρ = −0.71 / −0.93 vs ROI coverage; ≥40 % only at ≤ ~20 % coverage); (ii) in sparse/night scenes ~50 % of objects lie outside YOLOv8n's ROI and get background QP. Robust to mAP noise (fails on the rate criterion alone); 20-frame mAP cannot resolve 1 pt (median 16.7 pts/instance). `experiments/g1_calibration_20261117/SUMMARY.md`
- [~] **G2** — measured on real recordings by 2.14 (MEVA long-run in progress).

## Phase 3 — Datasets & baselines
- [ ] 3.1 Select + download CDnet-2014 static scenes (≥4 scenes incl. night)
- [ ] 3.2 Select VIRAT or UA-DETRAC clips (≥2)
- [ ] 3.3 Record own static-mount footage (day/night/crowded/empty) — depends on 0.4
- [ ] 3.4 Normalize all sequences (resolution/fps/duration manifest + checksums)
- [ ] 3.5 Calibration labels across ≥3 videos with positives in each (non-degenerate LOVO)
- [ ] 3.6 Implement baseline B: encoder-native ROI with naive detector boxes (no risk state)
- [ ] 3.7 Implement baseline C: fixed-zone ROI
- [ ] 3.8 Codec matrix run: H.264 + HEVC (+ AV1 via SVT-AV1, reuse `run_av1_benchmark.py`)

## Phase 4 — Task-aware & rigorous metrics
- [~] 4.1 Independent-detector mAP metric (YOLOv8s or Faster R-CNN) on decoded vs source — core done 2026-11-20: `evaluation/independent_map.py` (Faster R-CNN R50-FPN v2, pseudo-GT on source, AP@0.5, detection cache) + `evaluation/g1_map_ci.py` (pooled AP, paired bootstrap CI). Open: ≥100 frames/segment so a 1 pt margin is measurable.
- [ ] 4.2 Per-sequence BD-rate with overlap gating (`validate_bd.py`), mean ± 95% CI across sequences
- [ ] 4.3 Significance tests (Wilcoxon signed-rank vs uniform)
- [ ] 4.4 Latency breakdown + FPS + CPU/RAM on edge hardware
- [ ] 4.5 Energy measurement (`evaluation/energy_monitor.py`)
- [ ] 4.6 Multi-camera scalability run (`evaluation/scalability_test.py`)
- [ ] 4.7 pHash secondary forensic chain (recompression-tolerant) alongside SHA-256
- [ ] 4.8 Re-run Phase 3 forensic protocol + new tamper types against dual chain

## Phase 5 — Ablations & sensitivity
- [ ] 5.1 Ablation: risk states on/off
- [ ] 5.2 Ablation: temporal adaptation on/off
- [ ] 5.3 Ablation: ROI QP on/off
- [ ] 5.4 Ablation: RateAllocator vs fixed scales
- [ ] 5.5 Ablation: hysteresis + ROI TTL on/off
- [ ] 5.6 Sensitivity: risk thresholds, QP offsets, BG refresh period
- [ ] 5.7 **GATE CHECK:** evaluate G1/G2/G3 → go / fallback decision

## Phase 6 — Manuscript
- [ ] 6.1 Journal-structure outline (Intro/Related/Method/Experiments/Discussion/Limitations)
- [ ] 6.2 Related work refresh: add 2024–2026 VCM/ROI-coding references, condense the 45
- [ ] 6.3 Method section rewrite (native ROI QP + temporal adaptation + allocator)
- [ ] 6.4 Experiments section from Phases 2–5 evidence (claims matrix enforced)
- [ ] 6.5 motion_only worst-case/failure-mode subsection (honesty narrative)
- [ ] 6.6 Figures/tables regenerated from final evidence files only
- [ ] 6.7 Reproducibility package: repo tag, scripts, seeds, data pointers, supplementary
- [ ] 6.8 Internal consistency audit (numbers vs evidence, like Phase 1 but for the manuscript)
- [ ] 6.9 Supervisor review round + revisions
- [ ] 6.10 Format for chosen venue + cover letter + submit

---

## Progress log
| Date | Task(s) | Notes |
|------|---------|-------|
| 2026-11-10 | — | Tracker created from docs/UPGRADE_PLAN.md. Review of thesis vs codebase completed (v4/v5 evidence mix identified as blocking issue). |
| 2026-11-10 | 0.1–0.4 | **Phase 0 complete.** Venue: J. Real-Time Image Processing. Contributions frozen (4, as proposed). Gates G1–G3 confirmed as proposed. Own footage: yes, multiple scenes incl. night. Next: Phase 1 (evidence repair). |
| 2026-11-10 | 1.1–1.12 | **Phase 1 complete.** Thesis LaTeX fully reconciled to canonical v5 evidence (abstract, ch3, ch9, ch10, ch11, appendix A). v4/v5 contradiction eliminated; BD-rate sign convention stated; Fig 10.2 renders; Phase-4 figures regenerated from v5 runs.csv; claims matrix at docs/claims_matrix.md; CANONICAL/SUPERSEDED markers in all experiments/phase4_* dirs; rebuilt main.pdf error-free and visually verified. Note: rebuilt PDF is the new baseline — root "Final_Thesis_Paper_1 (2).pdf" is now outdated. Next: Phase 2 W1 (task 2.1 ffmpeg addroi spike). |
| 2026-11-10 | 2.1–2.3, 2.5(part) | **W1 core proven.** addroi spike passed on libx265+libx264; `evaluation/native_roi_encoder.py` built (GOP-chunked addroi, roi_first ordering, priority→qoffset map); smoke: +1.01 dB ROI-PSNR at −11% bitrate vs uniform @600k on motion_only — already beats legacy Method D per bit. Next: 2.4 (phase4_sota integration as Method E), finish 2.5 on a static clip. |
| 2026-11-10 | 2.4, 2.5 | **W1 evaluation path complete** (2.6 live-node integration still pending). Method E integrated into phase4_sota.py and validated under the locked protocol: +1.30 dB ROI at −11.2% rate (motion_only) and +2.96 dB ROI at −5% rate (static day_person excerpt) vs uniform. Static content doubles the gain — core paper premise confirmed. Evidence: experiments/phase4_methodE_smoke_20261110/. Next: W2 (2.7–2.9 background modeling) and W3 (2.11+ adaptive frame rate). |
| 2026-11-17 | 2.7–2.9, 2.11–2.13, 2.15 | **W2 + W3 core complete.** Evidence: `experiments/phase2_w2w3_20261116/SUMMARY.md`; claims C23–C30 added. Encoder: graph mode + 2 bugs fixed (1-frame-window frame loss; libx265 segfault on mixed ROI side data — neutral ROI workaround). Live node: temporal policy + concurrent post windows fix. Honest status: long-GOP is a clean win; ROI offsets must be calibrated (defaults far too strong); G2 storage gate met only for sparse/quiet scenes; G1 unproven. Open: 2.6 (native ROI in live node), 2.10 (optional composite), 2.14 (needs user's multi-hour recordings), 2.16. ⚠ `/evaluation/` & `/experiments/` are git-ignored → no W1–W3 code is versioned. |
| 2026-11-27 | 2.6, 2.10, 2.16, G1, G3 | **Phase 2 complete except 2.14/G2.** G1 **FAIL** under the pre-registered rule (balanced 1/8, primary 0/8 scenes; matched-quality cut bounded by background share, ρ = −0.71/−0.93 vs ROI coverage; ~50 % of objects outside YOLOv8n's ROI at night) — robust to mAP noise. G3 **PASS** (BD valid 8/8). 2.10 composite → archival tier only (detection loss 5/7); 2.16 allocator dominated by fixed offsets. 2.6 live ROI recording verified end-to-end on the real node (all checks pass, bit-reproducible); two pre-existing live-node performance bugs fixed with unchanged outputs (encoder restart thrashing 184/192 → 10/16 starts; O(n²) allocator 846 → 31 ms/frame). 2.14 MEVA long-run (2 cams × 1 day) running → G2. Evidence: `experiments/g1_calibration_20261117/SUMMARY.md`, `experiments/phase2_live_roi_20261127/SUMMARY.md`; claims C31–C43. |
