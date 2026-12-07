# Claims Matrix — Thesis / Manuscript Evidence Traceability

Every quantitative claim in the thesis (and any derived manuscript) must trace to one row here.
Canonical Phase 4 evidence: `experiments/phase4_sota_v5_common_ladder_20261024/` (git `5d426893d`, see its CANONICAL.md).
Phases 1–3 evidence: `experiments/phase{1,2,3}_*` (git `7e08016`).

| # | Claim | Value | Evidence file | Producing script | Commit |
|---|-------|-------|---------------|------------------|--------|
| C1 | Phase 1 total sampled inferences | 514, 0 skipped/failed, 88.7 s | `experiments/phase1_public/provenance.json` | `evaluation/phase1_public_eval.py` | 7e08016 |
| C2 | highway risk / agreement | 0.563 ± 0.234 / 0.976 (40TP/0FP/1FN) | `experiments/phase1_public/cdnet_scene_results.csv` | `evaluation/phase1_public_eval.py` | 7e08016 |
| C3 | pedestrians risk / agreement | 0.492 ± 0.264 / 0.778 (21TP/6FP/0FN) | same as C2 | same | 7e08016 |
| C4 | streetCornerAtNight risk / det. rate / agreement | 0.024 ± 0.056 / 0.121 / 0.803 (10TP/108TN/8FP/21FN) | same as C2 | same | 7e08016 |
| C5 | UCF Normal_015 / Normal_050 / Fighting002 risk | 0.467 ± 0.360 / 0.994 ± 0.033 / 0.068 ± 0.135 | `experiments/phase1_public/ucf_video_results.csv` | same | 7e08016 |
| C6 | Phase 2 label basis | 64 s, 17 pos (all from day_person), 47 neg | `experiments/phase2_calibration/calibration_results.json` | `evaluation/phase2_calibration.py` | 7e08016 |
| C7 | Phase 2 full-set descriptive fit | a=−2.0055, b=3.4353, thr 0.35; AUC≈0.9962, F1≈0.919, Brier≈0.088 | `calibration_metrics.csv`, `coefficients.csv`, `threshold_grid.csv` | same | 7e08016 |
| C8 | LOVO fold outcomes | F1 spec 1.0 (26/26 TN); F2 18FP/3TN; F3 degenerate; Brier 0.0536/0.1422/—/0.0878 | `calibration_results.json`, `calibration_metrics.csv` | same | 7e08016 |
| C9 | Phase 3 cases, all expectations met | 5/5 cases met; 5/5 direct tamper detection, precision 1.0, recall 1.0, 0 false alarms | `experiments/phase3_forensics/cases.csv`, `localization.csv`, `custody.json` | `evaluation/phase3_forensics.py` | 7e08016 |
| C10 | Phase 4 run shape | 32 valid outputs (24 primary, 8 control); 11,793.7 s; 0 failures | `…v5_common_ladder_20261024/provenance.json` (`counts`, `runtime_s`) | `evaluation/phase4_sota.py` | 5d42689 |
| C11 | Phase 4 ladder | common 300/600/1200/1800/2400/3600 primary; 300/1200 control | `provenance.json` (`targets_primary_used`) | same | 5d42689 |
| C12 | RD operating points (all 4 methods) | per Table/§10.5.1 text | `…v5_common_ladder_20261024/runs.csv` | same | 5d42689 |
| C13 | Matched 600 kbps rows | A 703.1/39.43/34.73/41.23; B 731.9/36.99/35.34/37.75; C 771.1/13.57/37.24/12.77; D 728.7/37.99/35.35/39.05 (kbps/PSNR/ROI/BG) | `…/matched_bitrate.csv` | same | 5d42689 |
| C14 | ROI-PSNR gains D vs A per target | +0.393/+0.616/+0.641/+0.645/+0.590/+0.481 dB | `runs.csv` (derived); `.agent/CURRENT_TASK.md` Findings | same | 5d42689 |
| C15 | ROI-PSNR BD-rate vs uniform | Proposed −8.62% (11.76 dB overlap, 5/5 in, RMSE 0.0009/0.0025); ROI-QP −8.14% (11.73 dB, 5/5, 0.0009/0.0032) | `…/bd_diagnostics.json`; reproduced by `evaluation/validate_bd.py` | same | 5d42689 |
| C16 | Global-PSNR BD-rate | WITHHELD — anchor has only 2 points in shared interval (<4-point gate) | `bd_diagnostics.json` (`metrics.psnr`, reported_metric=false) | same | 5d42689 |
| C17 | FG/BG split BD-rate | N/A — 3 test points inside shared ROI interval; no common global support | `bd_diagnostics.json` (ineligible) | same | 5d42689 |
| C18 | Global/BG PSNR cost of Proposed vs Uniform | 0.768–5.441 dB global; 1.268–6.615 dB background; actual rate +1.25–3.64% | `runs.csv` (derived); `.agent/CURRENT_TASK.md` | same | 5d42689 |
| C19 | Control clip behaviour | Proposed ≈ Uniform within 0.01 dB; ROI-QP degraded (29.75 vs 33.99 dB @1200) | `runs.csv` (day_empty rows) | same | 5d42689 |
| C20 | Output validity | 32/32 HEVC Main, yuv420p, BT.709, video-only | `independent_ffprobe_validation.json` | `validate_v5_outputs.py` (snapshot in v5 dir) | 5d42689 |
| C21 | v4→v5 correction effect | core PSNR −0.046…+0.053 dB; guard ring +2.597…+10.646 dB; ROI-PSNR +0.204…+2.909 dB | `v4_v5_paired_comparison.csv` | `compare_v4_v5.py` (snapshot in v5 dir) | 5d42689 |
| C22 | Detector recount | skipped in v5 (`--skip-det`); v4 recount 1.0 = internal consistency only | `provenance.json` (command); v4 dir SUPERSEDED.md | same | 5d42689 |

### Phase 2 W2/W3 (2026-11-16/17) — evidence `experiments/phase2_w2w3_20261116/` (see SUMMARY.md); code in commit 8e4b5a6

| # | Claim | Value | Evidence file | Producing script | Commit |
|---|-------|-------|---------------|------------------|--------|
| C23 | Static-camera detection accuracy | 14/14 (9 static, 5 moving incl. 3 synthetic pan/shake); motion_only.mp4: median global shift 5.13 px, p90 13.14 px (static thresholds: median < 0.75 px, p90 < 2.0 px, `scene_adaptivity.py`) | `static_detection.csv` | `evaluation/w2_static_detect_eval.py` | 8e4b5a6 |
| C24 | Long-GOP (10 s, scenecut off) global BD-rate vs uniform, static scenes | −7.16 / −21.27 / −9.40 / −5.60 % (highway / pedestrians / streetCornerAtNight / day_empty) | `static_rd/bd_rate.csv` | `evaluation/w2_static_rd.py` | 8e4b5a6 |
| C25 | NORMAL config (mild offsets) ROI-PSNR BD-rate | −21.92 / −33.70 / −64.64 % (highway / pedestrians / night); global +23.40 / +19.30 / −1.62 %, empty −6.66 % | `static_rd/bd_rate.csv` | same | 8e4b5a6 |
| C26 | W1 default offsets over-aggressive on static scenes | S3-normal global BD +218.32 % (highway), +482.19 % (pedestrians) | `static_rd/bd_rate.csv` | same | 8e4b5a6 |
| C27 | CRITICAL event recall under W3 temporal policy | 65/65 (100 %), 0.0 s onset delay; legacy 59/65, coupled 42/65 | `event_recall/summary.json`, `recall.csv` | `evaluation/w3_event_recall.py` | 8e4b5a6 |
| C28 | Event archive integrity under W3 (offline replay of archive timestamps; the live archive format is H.264 since 2.17, see C45) | pre 65/65, post 65/65 full-rate & full-span | `event_recall/archives.json` | same | 8e4b5a6 |
| C29 | Per-state stored rates (CRF 28; continuous stream only, event archives excluded — see C44–C46) | see `state_rates/state_rates.csv` (e.g. highway 174.1 uniform → 65.7 NORMAL kbps) | `state_rates/state_rates.csv` | `evaluation/w3_state_rates.py` | 8e4b5a6 |
| C30 | 24 h storage reduction (measured rates × ASSUMED occupancy; excl. event archives — see C46) | quiet profile 55.3–72.1 %, busy 33.3–52.2 %; ceiling 58.2–74.8 % | `state_rates/storage_24h.csv`, `occupancy_sweep.csv` | same + `storage_duty_cycle.py` | 8e4b5a6 |

### Phase 2 completion (2026-11-17…27) — G1/G3, tasks 2.6, 2.10, 2.16 — evidence `experiments/g1_calibration_20261117/` (C31–C39) and `experiments/phase2_live_roi_20261127/` (C40–C43), see their SUMMARY.md; code uncommitted (new files)

Held-out TEST split, 8 static scenes; candidates pre-registered in `PREREGISTRATION.md` before any TEST encode. "Significant loss" = paired-bootstrap 95 % CI entirely above 1 pt.

| # | Claim | Value | Evidence file | Producing script | Commit |
|---|-------|-------|---------------|------------------|--------|
| C31 | S3 ROI BD-rate vs uniform (x265 medium, GOP 300), TEST | balanced `S3[qh-0.05,qbg0.05]` −31.15 % (8/8 valid); G1-primary `S3[qh-0.05,qbg0.15]` −37.08 % (8/8); full-frame −10.28 % / +7.14 % | `summary_test.json`, `bd_test.csv` | `evaluation/g1_calibration.py --stage test` | uncommitted |
| C32 | G3 — BD validity of the proposed method | PASS: ROI, full-frame and background BD-rate valid on 8/8 TEST scenes for both S3 candidates | `bd_test.csv` | same | uncommitted |
| C33 | G1 verdict (pre-registered rule) | FAIL: G1-primary 0/8, balanced 1/8 scenes (≥5 needed). Cut at matched ROI quality, mean: 18.2 / 26.9 % (ladder point), 32.9 / 38.3 % (interpolated); ≥40 % interpolated on 3 / 4 scenes | `g1_verdict.csv`, `g1_verdict.json`, `g1_map_ci.json` | `g1_calibration.py --stage map`, `independent_map.py`, `g1_map_ci.py` | uncommitted |
| C34 | Matched-quality cut is bounded by ROI coverage | Spearman ρ(ROI area, interpolated cut) = −0.71 (p = 0.047) balanced, −0.93 (p = 0.001) primary; ≥40 % only at ROI coverage ≤ ~20 % | `g1_map_ci.json` (`scene_coverage`), `g1_verdict.csv` | `evaluation/g1_map_ci.py` | uncommitted |
| C35 | Detection preservation, independent detector (Faster R-CNN R50-FPN v2, pooled AP@0.5, 2000 paired resamples) | balanced: significant loss on 0/8 scenes (night +4.7 [−0.3, 9.9] pts); primary: 1/8 (night +10.1 [4.7, 15.8]) | `g1_map_ci.json` | same | uncommitted |
| C36 | Resolution of 20-frame class-mean mAP | one instance of the rarest class = median 16.7 pts (1.7–25) → a ≤1 pt criterion is not measurable at this sample size | `g1_map_ci.csv` (`resolution_pts`) | same | uncommitted |
| C37 | ROI recall limits sparse/night scenes | reference objects outside every ROI region: night 48/90, streetCorner 7/14 (highway 0/94, ucf_normal50 3/427) | `g1_map_ci.json` (`scene_coverage`) | same | uncommitted |
| C38 | 2.10 composite mode (cached background + ROI) | ROI BD −32.97 % (7/8 valid); full-frame/background BD not computable (0/8 overlap); significant pooled-AP loss on 5/7 scenes (night −65 pts) → archival tier only | `bd_test.csv`, `summary_test.json`, `g1_map_ci.json` | `g1_calibration.py`, `g1_map_ci.py` | uncommitted |
| C39 | 2.16 RateAllocator as its own method | ROI BD −17.45 % (3/8 valid); full-frame +83.37 % (8/8); G1 0/8; significant pooled-AP loss 2/8 → dominated by fixed S3 offsets | `summary_test.json`, `g1_verdict.csv`, `g1_map_ci.json` | same | uncommitted |
| C40 | 2.6 live-node ROI recording: integrity | 2 scenes × (before/after fix): all checks pass — 445/445 and 510/510 kept frames in hash-verified, decodable, contiguous segments; per-state size/fps per policy; CRITICAL segments region-free; 178/178 segment hashes reproduced bit-exactly on re-run | `experiments/phase2_live_roi_20261127/*/summary.json` | `evaluation/live_roi_smoke.py` | uncommitted |
| C41 | 2.6 live ROI effect vs neutral twin (same frames; x265 veryfast CRF 28; single operating point) | pedestrians ALERT +1.18 dB ROI-PSNR, +0.31 dB BG, +13.2 % bytes; NORMAL +1.07 dB ROI, −1.03 dB BG, −15.0 % bytes; empty-scene NORMAL −48.0 % bytes at −2.73 dB BG | `fixed_pedestrians/summary.json`, `fixed_empty_crowd/summary.json` | same | uncommitted |
| C42 | Live (UDP) encoder restarts, optimizer on | before fix 184 / 192 starts per run (≈ 1 per 2 CRITICAL frames; pre-existing since 5d42689); after fix 10 / 16 (startup + 1 per state change + ≤ 1 retune per 2 s) | before: `run.log`, `pedestrians/run.log` ("Starting:" lines); after: `fixed_*/summary.json` (`encoder_starts`) | same | uncommitted |
| C43 | RateAllocator per-frame cost: O(n²) → O(n) in ROIs, outputs unchanged | `build_rd_model`/`allocate` bit-identical on 400/400 randomized cases vs frozen pre-fix copy; 25-ROI crowd 846.5 → 30.9 ms/frame; live crowd excerpt (120 frames, cProfile, CPU shared with MEVA): complexity calls 76,373 → 2,851, wall 267.5 → 160.2 s, recordings bit-identical | `experiments/phase2_live_roi_20261127/profile_crowd/allocator_equivalence.txt`, `prof.out`, `prof_after.out`, `run*/summary.json` | `evaluation/test_rate_allocator_equivalence.py`, `evaluation/live_roi_smoke.py` | uncommitted |

### Task 2.17 (2026-12-06) — event archives — evidence `experiments/archive_cost_20261206/` (see SUMMARY.md); code uncommitted

| # | Claim | Value | Evidence file | Producing script | Commit |
|---|-------|-------|---------------|------------------|--------|
| C44 | Event-archive size per CRITICAL onset (25 s = 15 s pre + 10 s post at 15 fps; MEVA 1080p; 3 windows per camera) | legacy q95 JPEG: G299 300.2 MB, G423 116.5 MB; video (x264 CRF 18 veryfast, 2 s closed GOP, fragmented MP4): G299 13.9 MB, G423 11.5 MB (21.6× / 10.1× smaller); PSNR to source JPEG 43.1 / 46.9 dB, video 40.2 / 41.7 dB; archive encode speed 12–20 fps on the shared CPU (load ~9), ~45 fps idle (`archive_cost_20261206/SUMMARY.md`) | `results.json` (`per_onset`) | `evaluation/archive_cost.py` | uncommitted |
| C45 | Live node with video event archives (real node end to end, CDnet pedestrians) | all checks pass; 2/2 CRITICAL onsets → 2 archives, both verify (hash chain; 218 / 145 frames decoded = listed); no frame-id gaps; pre 15.15 / 14.71 s, post 10.14 / 10.01 s from the onset frame. Unit tests 7/7 incl. tamper (clip byte, metadata edit, deletion) and crash (killed encoder leaves the completed 2 s fragments decodable) | `live_smoke_pedestrians/summary.json`; `evaluation/test_event_archive.py` | `evaluation/live_roi_smoke.py` | uncommitted |
| C46 | W3 storage cut with the event-archive term (MEVA storage-measured clips, current risk model; G299 interim, 8 clips) | G423 (68.6 onsets/h): tuned 63.7 % → +JPEG −3446 % / +video −282 %; design 51.0 % → −3459 % / −295 %. G299 (14.0/h): tuned 6.9 % → −410 % / −12.4 %; design −41.1 % → −458 % / −60.4 %. Video-archive cost per onset/h: 5.0 % (G423) / 1.4 % (G299) of uniform | `results.json` (`storage`) | `evaluation/archive_cost.py` | uncommitted |

### Tasks 4.2 / 4.3 (2026-12-07) — BD-rate statistics across sequences — evidence `experiments/stats_20261207/` (derived from `experiments/g1_calibration_20261117/bd_test.csv`); code uncommitted

| # | Claim | Value | Evidence file | Producing script | Commit |
|---|-------|-------|---------------|------------------|--------|
| C47 | S3 BD-rate vs uniform across the 8 G1 TEST scenes: mean, 95 % CI (bootstrap over scenes, 10,000 resamples, seed 0), exact two-sided Wilcoxon signed-rank (n = 8: smallest attainable p = 0.0078) | balanced `S3[qh-0.05,qbg0.05]`: ROI −31.15 % [−39.71, −22.60], 8/8 negative, p = 0.0078; full frame −10.28 % [−20.48, −1.76], 6/8, p = 0.0547; background −3.99 % [−16.75, 7.15], p = 0.945. G1-primary `S3[qh-0.05,qbg0.15]`: ROI −37.08 % [−47.73, −26.00], 8/8, p = 0.0078; full frame +7.14 % [−6.72, 20.12], p = 0.383; background +21.39 % [0.37, 42.36], p = 0.148. Balanced − primary (paired): ROI +5.93 pts (p = 0.039), full frame −17.42 pts (p = 0.0078), background −25.37 pts (p = 0.0078) | `g1_test.json`, `g1_test.md` | `evaluation/stats_report.py` | — |
| C48 | 5.4 ablation: allocator-driven offsets (`S5-allocator[qbg0.05]`) vs fixed offsets (balanced `S3[qh-0.05,qbg0.05]`), G1 TEST, paired exact Wilcoxon | S3 − allocator: full frame -93.65 pts BD (S3 lower on 8/8, p = 0.0078); background -117.05 pts (8/8, p = 0.0078); ROI -6.27 pts on the 3 scenes valid for both (p = 0.5). With C39: the allocator saturates at −0.30 and is dominated by fixed offsets; allocator offsets alone vs uniform (`stats_20261207/g1_test.json`): ROI −17.45 % (3/8 valid), full frame +83.37 %, background +113.07 % | `g1_test.json` (`pairs`) | `evaluation/stats_report.py` | — |
| C49 | 5.5 ablation: ROI TTL and state hysteresis (W3 event-recall clips, 11 clips × 2 hours, cached detections, 20.05 min) | shipped (TTL 30, hyst 8): 13.61 state changes/min, 3.24 CRITICAL onsets/min, 65/65 events; no hysteresis: 14.21 changes/min, onsets and recall unchanged; no TTL: 623.73 changes/min (46×), 238.86 onsets/min (74×), 4,790 CRITICAL episodes < 1 s, 31/65 reference events recalled; neither: 902.77 changes/min | `experiments/ablation_hyst_ttl_20261207/summary.json`, `rows.csv` | `evaluation/ablation_hyst_ttl.py` | — |

### Tasks 4.7 / 4.8 (2026-12-07) — two-tier forensic verification on video event archives — evidence `experiments/forensics_v2_20261207/` (see SUMMARY.md, PREREGISTRATION.md); code uncommitted

| # | Claim | Value | Evidence file | Producing script | Commit |
|---|-------|-------|---------------|------------------|--------|
| C50 | Content-tier threshold, set on DEV only (8 DEV archives × 10 benign transforms; pre-registered rule: worst benign residual + 2 levels) | τ = 31 luma levels (DEV worst 28.5, half size + x264 CRF 28), k_grad 0; DEV spatial recall 0.975; benign gain 0.958–1.028, offset −5.8…+0.5 | `calibration.json`, `rule.json` | `evaluation/forensics_v2.py` | — |
| C51 | TEST verdicts (8 scenes; 10 benign transforms, 11 tamper types; 179 cases) | benign 80/80 correct, 0 flagged frames of 23,800 (worst residual 23.1 < 31); all 96 perceptible tampers detected (96/99 tamper archives); the 3 others are imperceptible edits (edit residual ≤ τ: static freeze 5.0; 0.25 % / 0.5 % boxes on a dark area 16.0 / 30.0) reported content_intact; SHA-256 tier alone fails all 179 non-copy cases | `summary.json`, `cases_test.csv` | same | — |
| C52 | TEST localisation | frame precision 1.0 for every tamper type; recall: 5 % box 1.0, 2 % 1.0, 1 % 0.883, 0.5 % and 0.25 % 0.875, inpaint 1.0, splice 1.0, reorder 0.975, freeze 0.775; flagged cells touch the edit rectangle in 100 % of flagged frames; deletions at the exact range in 7/8 scenes (the 8th, static: right count over identical frames), insertions 8/8 exact; verification 3.0 s mean per 300-frame archive; signature 1,024 B per frame | `cases_test.jsonl` | same | — |

### Task 6.5 (2026-12-07) — worst case: the current method on motion_only — evidence `experiments/worstcase_motion_only_20261207/`; code uncommitted

| # | Claim | Value | Evidence file | Producing script | Commit |
|---|-------|-------|---------------|------------------|--------|
| C53 | S3 on motion_only.mp4 (1280×720, 235 frames, camera and foreground motion; classified moving, C23), G1 harness arms and CRF ladder | BD vs uniform: S1 long GOP ROI −1.43 % / full −0.72 % / BG −0.28 %; balanced S3 ROI −16.51 % / full +6.95 % / BG +25.70 %; primary S3 ROI −25.24 % / full +35.92 % / BG +87.41 % (vs S1: balanced ROI −15.26 % / full +7.78 %). Cut at exactly the uniform-CRF-28 ROI quality (35.18 dB, log-rate interpolation as C33): balanced 17.53 %, primary 26.40 %, S1 2.35 % (cheapest ladder point: 5.3 % / 17.6 %); all BD valid | `bd_test.csv`, `bd_test_vs_S1.csv`, `rows_test.json` | `experiments/worstcase_motion_only_20261207/run_worstcase.py` (G1 harness) | — |

### Tasks 5.1 / 5.2 / 5.6 (2026-12-07) — from existing evidence — `experiments/ablations_existing_20261207/SUMMARY.md`

| # | Claim | Value | Evidence file | Producing script | Commit |
|---|-------|-------|---------------|------------------|--------|
| C54 | 5.1 risk states on/off: stored rate per state vs uniform (CRF 28, design policy, 4 clips) | NORMAL 0.252–0.418×, ALERT 0.878–1.043×, CRITICAL 1.148–1.695×; net on MEVA: corridor −51.0 % / −63.7 % (design / tuned, stream only), gym interim +41.1 % more / 6.9 % less; with archives see C46 | `phase2_w2w3_20261116/state_rates/state_rates.csv`, `derived.json` | `state_rates` study (2.13) | — |
| C55 | 5.2 temporal adaptation on/off | analysis: decoupled 65/65 events (0 s), analysis following the stored rate 42/65, legacy slow-down 59/65 (C27); storage: NORMAL decimation 0.25–0.42× uniform (C29) vs ROI coding alone −10.3 % full-frame BD (C47) | C27, C29, C47 sources | — | — |
| C56 | 5.6 QP-offset sensitivity (G1 DEV, 9 sets, mean over 8 scenes) | ROI BD −23.34 % (q_h −0.05, q_b 0) to −34.82 % (−0.05, +0.15); full-frame −12.23 % to +87.31 % (−0.20, +0.15); q_h −0.20 loses validity on 1–2 scenes | `g1_calibration_20261117/summary_dev.json`, `derived.json` | `evaluation/g1_calibration.py` | — |
| C57 | Break-even onset rate of the state-driven recorder with H.264 event archives (tuned policy; continuous-stream cut ÷ archive cost per onset/h) | corridor G423: 63.7 % ÷ 5.04 % = 12.6 onsets/h; gym G299: 6.9 % ÷ 1.37 % = 5.0 onsets/h; measured 68.6 / 14.0 onsets/h → −282.3 % / −12.4 % | `archive_cost_20261206/results.json` (`storage`); `paper/figures/fig_storage.pdf` | `evaluation/make_paper_figures.py` | uncommitted |
| C58 | 2.14 MEVA G423 corridor, final multi-hour run (current risk model, continuous stream only, excl. event archives — see C46) | 44/44 clips, 3.65 h; occupancy NORMAL/ALERT/CRITICAL 61.3 / 12.9 / 25.9 %; 266 CRITICAL onsets (73.0 /h); storage measured on 16 clips, 1.31 h (90 onsets, 68.6 /h; 23.0 % CRITICAL): W3-tuned cut 63.7 % (49.3–75.7), W3-design 51.0 %; per hour (tuned) 09: 61.4, 10: 63.4, 11: 44.4, 16: 97.2 (1 clip, 10 min), 17: 81.2 %. (`archive_cost.py`'s own bootstrap of the same cut: [50.3, 75.9], C46) | `phase2_meva_longrun_20261117/SUMMARY.md`, `summary.json`, `G423/clips.jsonl` | `evaluation/w3_meva_longrun.py` | 09cdded1d |

## Demoted / superseded (must NOT appear as findings)
- +67.72% / +73.39% ROI-PSNR BD-rate; +116.27% / +87.14% global BD-rate (v4 regime)
- 31.5 dB vs 34.7 dB matched-bitrate ROI-PSNR (v4 regime)
- 10,812 s / 33 encodes (v4 run shape)
- `storage_duty_cycle.py` built-in scenarios (placeholder rates, e.g. "quiet_corridor") — never measured
- C30 must always carry "assumed occupancy" until task 2.14 supplies real 24 h state timelines
- W3 storage cuts without the event-archive term (C30, MEVA 51.0 / 63.7 %, G2 interim) must be labelled "continuous stream only, excl. event archives"; with archives see C46 (2.17)
- 87.95% / 83.15% BD-rate reduction, >95% recall, 20.4 FPS, 217 kbps, 0.913 SSIM (exploratory regimes)

## Rules
1. A number may be written in the thesis/manuscript only if it appears in (or is arithmetically derived from) an evidence file listed above.
2. BD-rate sign convention: **negative = fewer bits than uniform at equal quality** (state once per document).
3. New experiments append rows; they never overwrite existing rows — superseded rows move to the Demoted list with the reason.
