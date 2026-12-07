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
| C31–C39 | G1 / G3: ROI coding on 8 static scenes, matched quality, detection loss, composite, allocator | `python3 evaluation/g1_calibration.py --stage dev --out <dir>`; `--stage test --arms ...`; `--stage map` |
| C40–C43 | Live node ROI recording | `python3 evaluation/live_roi_smoke.py --out <dir> --input <clip>` |
| C44–C46 | Event-archive size and storage with archives | `python3 evaluation/archive_cost.py --out <dir> --source G299=<clip> --source G423=<clip>` |
| C47–C48 | BD-rate CIs, Wilcoxon tests, allocator ablation | `python3 evaluation/stats_report.py --bd <bd_test.csv> --out <prefix> [--pair A:B]` |
| C49 | Hysteresis / ROI TTL ablation | `python3 evaluation/ablation_hyst_ttl.py --out <dir>` |
| C50–C52 | Forensic two-tier verification | `python3 evaluation/forensics_v2.py --out <dir> --stage all` |
| C53 | Worst case (motion_only) | `python3 experiments/worstcase_motion_only_20261207/run_worstcase.py` |
| MEVA storage (2.14, G2) | Multi-hour storage, W3 arms, archives | `python3 evaluation/w3_meva_longrun.py --camera G423 --out <dir> [--risk-model <settings>]`, then `python3 evaluation/w3_meva_summary.py --run <dir>` |
| Risk calibration (3.5) | CRITICAL rule on UCF-Crime | `python3 evaluation/risk_features.py ucf --out <dir> --work <empty dir>`, then `python3 evaluation/risk_calibration.py --ucf <dir> --out <dir> [--final]` |
| Baselines (3.6 / 3.7) | B / C vs S3 | `bash experiments/baselines_20261207/run_baselines.sh` |

## Tests

```bash
python3 evaluation/test_event_archive.py
python3 evaluation/test_risk_model.py
python3 evaluation/test_camera_manager.py
```

`test_temporal_policy.py`, `test_roi_recorder.py`, `test_rate_allocator_equivalence.py` and `test_phase4_sota.py` also run with pytest, or through a small runner that calls their `test_*` functions (pytest is not installed on the evaluation machine).

## Still to do at submission (6.7 final)

- **Release tag:** tag the release commit and record it in the claims matrix's "Commit" column.
- **Pre-registrations into git:** `experiments/` is git-ignored. Publish the evidence files the claims cite (summaries, CSV/JSON, pre-registrations) as supplementary material, without the videos.
- **Paper files into git:** `paper/` is git-ignored apart from the four section files from September. Force-add the paper sources, or move them to a tracked folder.
