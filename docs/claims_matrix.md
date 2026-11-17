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

### Phase 2 W2/W3 (2026-11-16/17) — evidence `experiments/phase2_w2w3_20261116/` (see SUMMARY.md); code uncommitted (`/evaluation/` git-ignored)

| # | Claim | Value | Evidence file | Producing script | Commit |
|---|-------|-------|---------------|------------------|--------|
| C23 | Static-camera detection accuracy | 14/14 (9 static, 5 moving incl. 3 synthetic pan/shake) | `static_detection.csv` | `evaluation/w2_static_detect_eval.py` | uncommitted |
| C24 | Long-GOP (10 s, scenecut off) global BD-rate vs uniform, static scenes | −7.16 / −21.27 / −9.40 / −5.60 % (highway / pedestrians / streetCornerAtNight / day_empty) | `static_rd/bd_rate.csv` | `evaluation/w2_static_rd.py` | uncommitted |
| C25 | NORMAL config (mild offsets) ROI-PSNR BD-rate | −21.92 / −33.70 / −64.64 % (highway / pedestrians / night); global +23.40 / +19.30 / −1.62 %, empty −6.66 % | `static_rd/bd_rate.csv` | same | uncommitted |
| C26 | W1 default offsets over-aggressive on static scenes | S3-normal global BD +218.32 % (highway), +482.19 % (pedestrians) | `static_rd/bd_rate.csv` | same | uncommitted |
| C27 | CRITICAL event recall under W3 temporal policy | 65/65 (100 %), 0.0 s onset delay; legacy 59/65, coupled 42/65 | `event_recall/summary.json`, `recall.csv` | `evaluation/w3_event_recall.py` | uncommitted |
| C28 | Event archive integrity under W3 | pre 65/65, post 65/65 full-rate & full-span | `event_recall/archives.json` | same | uncommitted |
| C29 | Per-state stored rates (CRF 28) | see `state_rates/state_rates.csv` (e.g. highway 174.1 uniform → 65.7 NORMAL kbps) | `state_rates/state_rates.csv` | `evaluation/w3_state_rates.py` | uncommitted |
| C30 | 24 h storage reduction (measured rates × ASSUMED occupancy) | quiet profile 55.3–72.1 %, busy 33.3–52.2 %; ceiling 58.2–74.8 % | `state_rates/storage_24h.csv`, `occupancy_sweep.csv` | same + `storage_duty_cycle.py` | uncommitted |

## Demoted / superseded (must NOT appear as findings)
- +67.72% / +73.39% ROI-PSNR BD-rate; +116.27% / +87.14% global BD-rate (v4 regime)
- 31.5 dB vs 34.7 dB matched-bitrate ROI-PSNR (v4 regime)
- 10,812 s / 33 encodes (v4 run shape)
- `storage_duty_cycle.py` built-in scenarios (placeholder rates, e.g. "quiet_corridor") — never measured
- C30 must always carry "assumed occupancy" until task 2.14 supplies real 24 h state timelines
- 87.95% / 83.15% BD-rate reduction, >95% recall, 20.4 FPS, 217 kbps, 0.913 SSIM (exploratory regimes)

## Rules
1. A number may be written in the thesis/manuscript only if it appears in (or is arithmetically derived from) an evidence file listed above.
2. BD-rate sign convention: **negative = fewer bits than uniform at equal quality** (state once per document).
3. New experiments append rows; they never overwrite existing rows — superseded rows move to the Demoted list with the reason.
