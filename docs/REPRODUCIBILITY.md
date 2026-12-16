# Reproducibility guide (task 6.7, draft)

Draft written 2026-12-07; it is finalised with the release tag at submission. Every number in the manuscript is a row of `docs/claims_matrix.md`. That row names its evidence file and the script that produced it. This guide covers the environment, the data, the seeds and the command behind each result group.

## Environment

| Item | Version |
|---|---|
| CPU | Intel Core i3-6006U, 2 cores / 4 threads, 2.0 GHz; no GPU. All timings and real-time figures come from this machine. |
| OS | Linux 7.0.0-44 (Ubuntu) |
| Python | 3.12.3 |
| numpy / OpenCV / scipy / scikit-learn / pandas | 2.4.6 / 5.0.0 / 1.18.0 / 1.9.0 / 3.0.5 |
| torch / torchvision (CPU) | 2.14.0 / 0.29.0 |
| ultralytics (YOLOv8n) | 8.4.140; weights `models/yolov8n.pt`, SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` |
| Independent detector | torchvision Faster R-CNN R50-FPN v2 (COCO weights) |
| FFmpeg | 6.1.1 (Ubuntu build) with libx264, libx265, libvpx-vp9, libsvtav1 1.7.0, libdav1d |

Note for verification: OpenCV's bundled decoder returned no frames for AV1 on this machine, so the forensic verifier decodes with the system `ffmpeg`.

## Data

- **Local sequences:** listed in `docs/sequences.csv` with resolution, frame rate, frame count and SHA-256 (`evaluation/sequence_manifest.py` rebuilds it).
- **CDnet 2014:** baseline/highway, baseline/pedestrians, nightVideos/streetCornerAtNight [+ PETS2006, winterStreet: task 3.1].
- **UCF-Crime:**
  - three local videos (Fighting002, Normal_Videos_015, Normal_Videos_050);
  - the risk calibration reads the official test-set videos from `UCF_Crimes.zip` by HTTP range (`evaluation/ucf_crime_fetch.py`) and keeps only per-frame features. Manifest: `experiments/risk_calibration_20261206/features/ucf_manifest.json` (140 anomaly + 60 normal videos, seed 0).
- **MEVA:** public bucket `s3://mevadata-public-01`, 2018-03-07, cameras G423 and G299. Each 5-minute clip is streamed and deleted after measurement (`evaluation/w3_meva_longrun.py`); the clip lists are in `experiments/phase2_meva_longrun_20261117/<camera>/clip_list.json`.
- **Thesis clips:** `data/thesis_clips/` (day_empty, day_person, night, crowd, motion_only).

## Seeds and fixed choices

- **Bootstrap seed 0 everywhere:**
  - clip bootstrap of storage cuts (2000 resamples);
  - BD-rate CIs across scenes (10,000 resamples);
  - paired mAP CIs.
- **UCF-Crime:** normal-video sample seed 0; CAL/TEST split seed 0, stratified by category, 50/50.
- **G1 harness:** 8 scenes with DEV segments before TEST segments in each recording; CRF ladder 20, 24, 28, 32, 36, 40.
- **Pre-registrations, written before the results they govern:**
  - `experiments/g1_calibration_20261117/PREREGISTRATION.md`
  - `experiments/baselines_20261207/PREREGISTRATION.md`
  - `experiments/forensics_v2_20261207/PREREGISTRATION.md`
  - the protocol header of `evaluation/risk_calibration.py`

## Result groups → commands

| Claims | Result | Command (from the repository root) |
|---|---|---|
| C23–C30 | Static-camera detection, long-GOP / ROI RD, W3 event recall, per-state rates | see `experiments/phase2_w2w3_20261116/SUMMARY.md` (scripts in `evaluation/`: `scene_adaptivity.py`, `native_roi_encoder.py`, `w3_event_recall.py`, `state_rates`) |
| C31–C39 | G1 / G3: ROI coding on the 8 registered scenes (six fixed cameras, C93), matched quality, detection loss, composite, allocator | `python3 evaluation/g1_calibration.py --stage dev --out <dir>`; `--stage test --arms ...`; `--stage map` |
| C40–C43 | Live node ROI recording, first checks (C40, C41 replaced by C95) | `python3 evaluation/live_roi_smoke.py --out <dir> --input <clip>` |
| C44–C46 | Event-archive size and storage with archives | `python3 evaluation/archive_cost.py --out <dir> --source G299=<clip> --source G423=<clip>` |
| C47–C48 | BD-rate CIs, Wilcoxon tests, allocator ablation | `python3 evaluation/stats_report.py --bd <bd_test.csv> --out <prefix> [--pair A:B]` |
| C49 | Hysteresis / ROI TTL ablation | `python3 evaluation/ablation_hyst_ttl.py --out <dir>` |
| C50–C52 | Forensic two-tier verification | `python3 evaluation/forensics_v2.py --out <dir> --stage all` |
| C53 | Worst case (motion_only) | `python3 experiments/worstcase_motion_only_20261207/run_worstcase.py` |
| MEVA storage (2.14, G2) | Multi-hour storage, W3 arms, archives | `python3 evaluation/w3_meva_longrun.py --camera G423 --out <dir> [--risk-model <settings>]`, then `python3 evaluation/w3_meva_summary.py --run <dir>` |
| Risk calibration (3.5) | CRITICAL rule on UCF-Crime | `python3 evaluation/risk_features.py ucf --out <dir> --work <empty dir>`, then `python3 evaluation/risk_calibration.py --ucf <dir> --out <dir> [--final]` |
| C54–C56 | Ablations from existing evidence (risk states, temporal adaptation, QP-offset grid) | `experiments/ablations_existing_20261207/SUMMARY.md` (derived from the C29, C27, G1 DEV evidence) |
| C57 | Break-even onset rate; paper figures | `python3 evaluation/make_paper_figures.py --out paper/figures` |
| C58 | MEVA G423 final multi-hour run | `python3 evaluation/w3_meva_longrun.py --camera G423 --out experiments/phase2_meva_longrun_20261117` |
| C59–C60 | Baselines B / C vs S3; ROI offsets on / off (vs long GOP) | `bash experiments/baselines_20261207/run_baselines.sh`, then `python3 evaluation/g1_map_ci.py --out experiments/baselines_20261207` and `python3 evaluation/stats_report.py --bd experiments/baselines_20261207/bd_test.csv --out <prefix> --pair 'S3[qh-0.05,qbg0.05]:B-det[q-0.1]'` (same for `bd_test_vs_S1.csv`; pairs in `experiments/stats_20261207/`) |
| C61–C62 | Real-time node benchmark, 1–4 cameras (the prototype's UDP stream, without the recorder; **replaced by C96**) | `python3 evaluation/node_benchmark.py --out <dir> --clip <clip> --cameras 1,2,3,4 --duration 60 [--unpaced]` (idle machine; configurations in `experiments/ops/bench_after_baselines.sh`) |
| C63 | ONNX Runtime detector backend vs PyTorch (identical detections) | `python3 edge-node/export_onnx.py` (no downloads; also done on first use of `--detector yolo-onnx`), then `python3 evaluation/test_onnx_detector.py --out <dir>` |
| C64 | Exact optimiser / compose speed-ups (bit-identical) | `python3 evaluation/test_rate_allocator_equivalence.py` (prints the speed-up) |
| C65 | Real-time node, v2: node defaults and deployment profile (ONNX Runtime, preview every 3rd frame); the prototype's UDP stream, **replaced by C96** | `python3 evaluation/node_benchmark.py --out <dir> --clip <clip> --cameras 1,2,3,4 --duration 60 [--unpaced] [--detector yolo-onnx --preview-every 3]` (idle machine; configurations in `experiments/ops/bench_v2_after_queue.sh`) |
| C66 | Coalesced event archives: archived time, one archive per onset vs coalesced, on the cached onset sequences | `python3 evaluation/archive_coalescing.py --ucf experiments/risk_calibration_20261206/features --meva experiments/risk_calibration_20261206/features_meva --out experiments/archive_coalescing_20261207` (seconds; add `--settings risk_model_<name>.json` for a calibrated model); MEVA corridor: `python3 evaluation/archive_cost.py --out <dir> --per-onset-from experiments/archive_cost_20261206/results.json` once the long-run rows carry `critical_onset_s` |
| C67 | Motion-triggered recording baseline vs the shipped rule (UCF-Crime, MEVA, 65 event-recall events) | `python3 evaluation/motion_baseline.py --ucf experiments/risk_calibration_20261206/features --meva experiments/risk_calibration_20261206/features_meva --det-dir experiments/phase2_w2w3_20261116/event_recall --out experiments/motion_baseline_20261207` (calibrated models: `--settings risk_model_<name>.json`; interim settings only with `--videos cal`) |
| C68 | DCT perceptual-hash baselines and near-threshold edits vs the content tier (forensics_v2 DEV/TEST archives) | `python3 evaluation/forensics_baselines.py --out experiments/forensics_baselines_20261207` (needs `experiments/forensics_v2_20261207` and the G1 segment frames; about 50 min on the 4-thread CPU with the background jobs running) |
| C69 | Codec matrix: the G1 TEST arms with libx264 | `python3 evaluation/g1_calibration.py --stage test --out experiments/codec_matrix_x264_20261207 --workers 2 --codec libx264 --arms "A0-uniform;S1-longgop;S3[qh-0.05,qbg0.05];S3[qh-0.05,qbg0.15]"`, then `python3 evaluation/stats_report.py --bd experiments/codec_matrix_x264_20261207/bd_test.csv --out experiments/codec_matrix_x264_20261207/stats_vs_A0 --pair "S3[qh-0.05,qbg0.05]:S3[qh-0.05,qbg0.15]"` and the same on `bd_test_vs_S1.csv` → `stats_vs_S1` without the pair (as in `experiments/ops/queue_cpu_jobs.sh`) |
| C70 | Smart-codec emulation (motion-driven ROI, pre-registered) | `bash experiments/smartcodec_20261208/run_smartcodec.sh` (DEV grid → pick → TEST → matched quality and Faster R-CNN → statistics → pooled-AP CIs → ROI coverage; resumes from cached rows and detections; about 10 h on the i3 with other jobs running); outputs `stats_test.json`, `stats_test_vs_S1.json`, `g1_verdict.json`, `g1_map_ci.json`, `roi_coverage_test.json` |
| C71 | Coverage-based offset rule, secondary in-sample read on the existing TEST scenes | `bash experiments/coverage_rule_20261210/run_secondary.sh` (encodes `S3[qh-0.05,qbg0.0]` on TEST, links the other arms from `baselines_20261207`, matched quality, Faster R-CNN, pooled-AP CIs, then `secondary_read.py`; ~1.5 h); output `secondary_read.json` |
| C72 | Smaller-device proxy: the node under a CPU quota of 2 and 1 logical CPUs (the prototype's UDP stream, **replaced by C97**) | `bash experiments/ops/bench_cores_energy.sh cores` (pauses this repository's other jobs for ~8 min; needs the user systemd manager's cpu controller, `systemd-run --user --scope -p CPUQuota=...`) |
| C73 | Final risk calibration (UCF-Crime, 99 / 101 split) and its sweep | `python3 evaluation/risk_calibration.py --ucf experiments/risk_calibration_20261206/features --meva experiments/risk_calibration_20261206/features_meva --out experiments/risk_calibration_20261206 --final` (features: `risk_features.py ucf`, ~10 h of download) |
| C74 | Motion-triggered recording vs the calibrated rule (TEST half) | `python3 evaluation/motion_baseline.py` with the arguments in `experiments/ops/night_queue_20261210.sh` ("motion baseline, final settings") |
| C75 | Coalesced archives under each risk model | `python3 evaluation/archive_coalescing.py` with the arguments in `experiments/ops/night_queue_20261210.sh` ("archive coalescing, final settings") |
| C76 | 100-frame detection check (4.1) | `python3 evaluation/g1_calibration.py --stage map --out experiments/g1_map100_20261207 --map-frames 100`, then `python3 evaluation/g1_map_ci.py --out experiments/g1_map100_20261207` (`experiments/ops/queue_cpu_jobs.sh`) |
| C77 | Node energy from the battery gauge (4.5); an earlier version of the node, with the prototype's UDP stream and no recorder. For the recording node: unplug, then `bash experiments/ops/energy_recording_node.sh` (about 11 minutes; not run yet) | `bash experiments/ops/bench_cores_energy.sh energy` (waits until the laptop has run on battery for 60 s, pauses this repository's other jobs, sets aside any attempt that sees mains power), then `python3 evaluation/energy_battery.py` |
| C78 | MEVA corridor with the calibrated rule: day summary and storage cut with the archive term | `bash experiments/ops/run_g2_calibrated.sh` (G423 then G299), then `bash experiments/ops/corridor_reads_20261213.sh` (`w3_meva_summary.py`, `archive_cost.py --per-onset-from experiments/archive_cost_20261206/results.json`) |
| C79 | Coalesced archives on the corridor | `experiments/ops/corridor_reads_20261213.sh` (`archive_coalescing.py` on the G423 feature links) |
| C80 | Motion-triggered recording on the corridor (storage only) | `experiments/ops/corridor_reads_20261213.sh` (`motion_baseline.py --meva` on the G423 feature links; the MEVA-only mode needs the 2026-12-13 version) |
| C81 | ADOC full day: storage cut with coalesced archives, G2 (pre-registered, `experiments/adoc_24h_20261211/PROTOCOL.md`) | `bash experiments/ops/run_adoc.sh` (one `evaluation/adoc_longrun.py` worker per 6 h part, then `evaluation/adoc_read.py --run <dir>/run --data <dir>/data --out <dir>/adoc_read.json`); needs ADOC v1.1 (licence form, University of Houston) |
| C82 | ADOC states and onsets per model, day / night | same run (`adoc_read.json` `occupancy`) |
| C83 | ADOC event read (coverage of the 855 annotated events) | same run (`adoc_read.json` `events`) |
| C84 | ADOC night diagnosis (post-hoc) | `python3 evaluation/adoc_night_diag.py --run experiments/adoc_24h_20261211 --out experiments/adoc_24h_20261211/night_diag.json` (about 2 min; cuts are deleted) |
| C85 | Coverage rule's pre-registered test on six new scenes | `bash experiments/new_scenes_20261211/run_new_scenes.sh` (downloads approved 2026-12-11; `prepare_sources.sh`, then `g1_calibration.py --scenes new --stage test` and `--stage map`, `g1_map_ci.py`, `experiments/coverage_rule_20261210/secondary_read.py --dev dev_coverage.json --out rule_test.json`) |
| C86 | New-scene generalisation and 14-scene pooled statistics | same run as C85 (`run_new_scenes.sh`: TEST baselines B / C-zone / M-motion, `--stage map`, `g1_map_ci.py`, then `stats_report.py` on `bd_test*.csv` and `bd_pooled14*.csv`) |
| C87 | Detection loss under both measures | no run: the `map_drop_ci95` and `pooled_drop_ci95` columns of the five `g1_map_ci.csv` files named in the row |
| C88 | What the ROI coverage explains, 14 scenes (exploratory) | `python3 evaluation/coverage_explanation.py --out experiments/coverage_explanation_20261216/results.json` |
| C89 | MEVA gym with the calibrated rule: day summary and storage cut with the archive term | `bash experiments/ops/run_g2_calibrated.sh` (G423 then G299); `experiments/ops/fill_g299.sh` fills missing gym clips and runs the gym's reads |
| C90 | Coalesced archives and motion-triggered recording in the gym | `fill_g299.sh` (`archive_coalescing.py`, `motion_baseline.py` with the corridor's rates), then `python3 evaluation/motion_baseline.py --meva experiments/meva_longrun_cal_20261211/features_G299 --settings experiments/risk_calibration_20261206/risk_model_orig-tau.json --settings experiments/risk_calibration_20261206/risk_model_learned.json --rates experiments/meva_longrun_cal_20261211/summary.json:G299 --out experiments/motion_baseline_gym_ownrates` |
| C91 | Storage by state on the three long-run cameras; both risk rules on the same gym clips (post hoc) | `python3 evaluation/storage_by_state.py --out experiments/storage_by_state_20261216` |
| C92 | Hand-set rule in the gym, final state | `python3 evaluation/archive_cost.py --out experiments/archive_cost_handset_final_20261216 --per-onset-from experiments/archive_cost_20261206/results.json --meva experiments/phase2_meva_longrun_20261117` |
| C93 | Which ROI scenes are filmed by fixed cameras; the static-camera test re-scored | `python3 evaluation/camera_motion_check.py --out experiments/camera_motion_20261216` (14 scenes), the same with `--c23` (the test's 14 clips) and `--ucf` (shots kept for the calibration, from `ref_features/`) |
| C94 | ROI results on the fixed cameras only (no encoding) | `python3 evaluation/fixed_camera_reread.py --motion experiments/camera_motion_20261216/results.json --out experiments/fixed_camera_20261216` |
| C95 | Live ROI recorder with the final node: integrity, effect against the same frames without ROI | `bash experiments/ops/live_check_final_20261216.sh` (three runs each on two clips), i.e. `python3 evaluation/live_roi_smoke.py --out <dir> --input <clip>` |
| C96 | Speed of the node as the paper describes it: every frame analysed, ROI recorder, event archives, preview, no UDP stream (`--record --no-stream`) | `bash experiments/ops/bench_node_v4_20261216.sh`, then `bench_sustained_20261216.sh` (five minutes of CRITICAL), `bench_meva_20261216.sh` (real 1080p cameras), `bench_meva720_20261217.sh` (the same at 720p), `bench_memory2_20261217.sh` (ten minutes of memory), `x265_alone_20261216.py`. **Leave the machine alone while they run**: even printing long output in another window lowers the rates |
| C97 | Smaller-device proxy with that node | last block of `bench_node_v4_20261216.sh` (needs the user systemd manager's cpu controller) |
| C98 | Both risk rules on trees in strong wind, nobody in view | `python3 evaluation/wind_false_alarm.py --out experiments/wind_false_alarm_20261217` |
| 3.8 / 4.1 | Codec matrix (x264); 100-frame mAP | `python3 evaluation/g1_calibration.py --stage test --codec libx264 --out <dir>`; `python3 evaluation/g1_calibration.py --stage map --map-frames 100 --out <dir>` (queue: `experiments/ops/queue_cpu_jobs.sh`) |
| Paper consistency (6.8) | Every number traced to a claims row | `python3 evaluation/audit_paper_numbers.py` (exit 0 = all traced or accepted) |

## Tests

```bash
python3 evaluation/test_event_archive.py
python3 evaluation/test_onnx_detector.py
python3 evaluation/test_rate_allocator_equivalence.py
python3 evaluation/test_risk_model.py
python3 evaluation/test_camera_manager.py
```

`test_temporal_policy.py`, `test_roi_recorder.py` and `test_phase4_sota.py` also run with pytest, or through a small runner that calls their `test_*` functions (pytest is not installed on the evaluation machine).

## Still to do at submission (6.7 final)

- **Release repository:** do not make this repository public as it is. Commits up to 08d4c99b6 contain the authors' own camera footage (`server/recordings`, `server/events`; untracked since 2026-12-16). Publish from a fresh repository made from the release commit:
  - without `data/public/`, which holds third-party videos: link to their sources instead;
  - after a decision on the dashboard screenshots in `outputs/` and the thesis figures, some of which show recognisable faces.
- **Release tag:** tag the release commit and record it in the claims matrix's "Commit" column.
- **Pre-registrations into git:** `experiments/` is git-ignored. Publish the evidence files the claims cite (summaries, CSV/JSON, pre-registrations) as supplementary material, without the videos.
- **Paper files into git:** `paper/` is git-ignored apart from the four section files from September. Force-add the paper sources, or move them to a tracked folder.
