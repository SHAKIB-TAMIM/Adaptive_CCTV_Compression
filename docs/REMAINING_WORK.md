# Remaining work plan

Written 2026-12-07 from `TASK.md`: 35 unfinished tasks, 13 in progress and 22 not started. Each task lists what "done" means and what blocks it. The order follows the machine's three bottlenecks: the network (~100–200 KB/s, the UCF and MEVA downloads first), the CPU (4 cores, shared by the running jobs) and the tasks that only you can do. Background jobs restart after a power-off with `bash experiments/ops/resume_jobs.sh`.

## Status 2026-12-07 12:25

- **Done since the plan:** 4.7, 4.8 (C50–C52), 5.4 (C48), 5.5 (C49), 6.5 (C53).
- **Drafted:** 6.2 (related work; verify the new bib fields), 6.3 (method; waits for 3.5), 6.7 (reproducibility guide).
- **Prepared:** 4.4–4.6 (`evaluation/node_benchmark.py`, needs an idle machine; RAPL energy needs root read access).
- **Still running:** baselines (DEV 506/576 → TEST → detection loss), UCF features (72/200), G299 waiting.

## Status 2026-12-07 17:21

- **Done since 13:00:** 5.1, 5.2 (C54, C55); 6.6 figures (three, from evidence files; C57); 6.8 audit script (287 numbers, all traced or accepted; fixed the corridor-hours wording, added C58); 6.10 cover letter draft; thesis book: new Chapter 11 "Extended evaluation after the thesis", conclusion and abstract updated, PDF rebuilt (87 pages).
- **Running (automatic, resumed after the 15:23 reboot):** baselines TEST (then detection loss) → benchmark → codec matrix x264 → 100-frame mAP; UCF features 106/200 → G299 after UCF.
- **Then me:** write up 3.6/3.7/5.3/4.2/4.3, 4.4/4.6, 3.8, 4.1 into the paper and Chapter 11; rerun `make_paper_figures.py` and `audit_paper_numbers.py`; recompile both PDFs.

## Execution plan, 2026-12-07 13:00 (13 in progress + 15 not started)

| Task | Action | Owner / when |
|---|---|---|
| 3.6 / 3.7 / 5.3 / 4.2 / 4.3 | baselines TEST + detection loss (running) → stats vs A0 and vs S1 → write-up; 5.3 = S3 vs S1 (same GOP) | automatic → me |
| 4.4 / 4.6 | `node_benchmark.py` runs on the idle machine right after the baselines (pauses UCF, ~6 min) → write-up | automatic → me |
| 3.8 | codec matrix: the G1 arms with libx264 on the 8 TEST scenes, queued after the benchmark; AV1 cannot carry ROI side data in FFmpeg 6.1 (libsvtav1), so AV1 is not a method arm | queued |
| 4.1 | Faster R-CNN on 100 frames per segment at the matched points (S3 vs uniform), queued after 3.8 | queued |
| 5.1 / 5.2 | analyse existing evidence: states off = uniform stored stream vs W3 (MEVA); temporal adaptation of analysis on vs off (C27), of storage via per-state rates (C29) | now |
| 5.6 | QP-offset grid (G1 DEV, 9 sets) and GOP length (C24) now; risk-threshold sweep with 3.5 | now + 3.5 |
| 6.6 | figures from evidence files | now |
| 6.8 | scripted audit: every number in the paper traced to the claims matrix | now |
| 6.10 | cover letter draft now; Springer template needs a download (your OK); submission is yours | now + you |
| Thesis book | new chapter with the post-thesis work + rebuilt PDF | now |
| 3.5 / 2.14 / G2 / 6.3 | UCF features (running) → calibration → MEVA re-run with the calibrated rule | ~2 days, network |
| 3.1 / 3.2 | CDnet / VIRAT downloads | after 3.5 + MEVA, network |
| 3.3 / 6.9 | your recordings; supervisor review | you |
| 4.5 | RAPL energy needs root read access; CPU-seconds per frame from 4.4 meanwhile | you |
| 3.4 / 6.2 / 6.7 | manifest done for the current set; verify 11 bib entries; release tag at submission | me, at submission |

## Wave 0: running now (automatic)

| Task | Job | Done when | Time left (2026-12-07 10:00) |
|---|---|---|---|
| 4.8 | Forensic protocol v2, TEST battery (`forensics_v2.py`) | 184 cases verified, `summary.json` written | ~3 h |
| 3.6 / 3.7 | Baselines B / C: DEV tuning, pick, TEST, Faster R-CNN (`run_baselines.sh`) | `g1_verdict.json` in `experiments/baselines_20261207` | ~3–5 h |
| 3.5 | UCF-Crime feature download (`risk_features.py ucf`) | 200 / 200 feature files | ~6–10 h |
| 2.14 | G299 MEVA run, old model (paused at 25 / 44) | 44 / 44 clips | starts after UCF; ~9 h of link |

## Wave 1: now, by me (little CPU, no download)

| Task | Work | Done when |
|---|---|---|
| 5.4 Allocator vs fixed scales | Close with existing evidence: 2.16 (C39) + paired test (S3 balanced − allocator: full frame −93.65 pts, p = 0.0078) | TASK.md + claims row |
| 5.5 Hysteresis + ROI TTL on / off | Replay the 11 W3 clips from cached detections with hysteresis 0 and / or TTL 0: state changes per minute, CRITICAL onsets, event recall vs the reference | `experiments/ablation_hyst_ttl_*` + claims row |
| 6.5 motion_only worst case | Subsection from the Phase 4 v5 evidence (C12–C19, C21) | `paper/sections/section_worstcase.tex` |
| 6.2 Related work | Condense the 45 thesis references plus the new method references into one section; verify the new bib fields | `section_related_work.tex` rewritten |
| 6.7 Reproducibility | Draft: scripts per result, seeds, data pointers (`docs/sequences.csv`), environment, how to rerun each experiment | `docs/REPRODUCIBILITY.md` (finalised with the tag in Wave 8) |
| 4.4–4.6 prep | Check `latency_monitor.py`, `energy_monitor.py` and `scalability_test.py` against the current node (W3, archives, risk model) so they run unattended on an idle machine | each script runs a short smoke |
| 6.3 tidy | Clean the TASK.md note; the method text is waiting only on 3.5 | — |

## Wave 2: when the forensic run ends

| Task | Work | Done when |
|---|---|---|
| 4.7 / 4.8 | Analyse `cases_test.jsonl`: verdict accuracy, benign false alarms, localisation, box-size curve, temporal localisation, perceptibility; SUMMARY.md, claims rows, method §evidence numbers | TASK.md `[x]` |

## Wave 3: when the baselines end (then the CPU is free)

| Task | Work | Done when |
|---|---|---|
| 3.6 / 3.7 | Write up: B and C vs S3 (BD vs A0 and vs S1, matched-quality cut, detection loss) | `[x]` + claims |
| 4.2 / 4.3 | `stats_report.py` on the baselines tables (vs A0 and vs S1), paired S3 − B, S3 − C | `[x]` once 3.8 is in too |
| 5.3 ROI QP on / off | S3 vs S1-longgop (same GOP, no ROI) from the baselines TEST run | `[x]` + claims |
| 3.8 Codec matrix | S3 vs uniform with libx264 and libx265 (+ SVT-AV1 if `addroi` works with it; otherwise uniform only) on the 8 G1 TEST scenes; CRF ladder; BD + stats | `experiments/codec_matrix_*` + claims |
| 4.1 mAP resolution | Faster R-CNN on ≥ 100 frames per segment at the matched points of S3 / B / C, so a 1 pt margin is measurable | `[x]` + claims |

## Wave 4: when the UCF features are in (the critical path to G2)

| Task | Work | Done when |
|---|---|---|
| 3.5 | `risk_calibration.py` interim (CAL only), then `--final`; pick orig-tau or learned by the pre-registered rule | `risk_model_<name>.json`, SUMMARY.md, claims |
| 2.14 remainder | Decide: finish G299 with the old model (~9 h of link) or skip to the re-run | your call at that point |
| G2 (daytime) | MEVA re-run of G423 + G299 with `--risk-model` (W3 arms + archive term; ~11 GB, ~1 day) | storage cut incl. archives, CRITICAL recall |
| 5.6 Sensitivity | Thresholds / hold / debounce (calibration sweeps), QP offsets (G1 DEV grid), background refresh / GOP length (static RD study) | table + claims |
| 6.3 | Fill the calibrated rule's parameters in the method section | no `\pending` left in §3 |

## Wave 5: when the network is free (after the MEVA re-run)

| Task | Work | Done when |
|---|---|---|
| 3.1 CDnet | Resolve the official URLs; fetch PETS2006 + winterStreet; add to the scene set | 5 CDnet scenes, 2 at night |
| 3.2 VIRAT | ≥ 2 static clips (VIRAT ground; or MEVA outdoor cameras if you agree) | clips + caches |
| 3.4 | Extend `docs/sequences.csv`; run S3 / uniform (and B / C) on the new scenes | `[x]` |

## Wave 6: idle machine (all background jobs finished)

| Task | Work |
|---|---|
| 4.4 | Latency per stage, FPS, CPU / RAM of the node (default and learned risk model) at 720p / 1080p |
| 4.5 | Encode energy / time per state (RAPL if readable, otherwise time-based) |
| 4.6 | 1–8 cameras through `camera_manager.py` on recorded files: FPS per camera, CPU, dropped frames |

## Wave 7: ablations and the gate check

| Task | Work |
|---|---|
| 5.1 Risk states on / off | Stored stream with fixed NORMAL policy vs state-driven (MEVA clips and the event-recall clips): storage and event evidence |
| 5.2 Temporal adaptation on / off | ROI recording at full rate vs W3 decimation (MEVA arms) |
| 5.7 Gate check | G1 (FAIL, final), G2 (daytime from Wave 4; 24 h needs 3.3), G3 (PASS) → go / fallback framing |

## Wave 8: manuscript

| Task | Work |
|---|---|
| 6.1 | Finalise the outline for the 5.7 framing |
| 6.4 | Experiments section from the claims matrix |
| 6.6 | Figures / tables regenerated from final evidence files only |
| 6.8 | Consistency audit: every number traced to a claims row |
| 6.7 | Finalise: repo tag, supplementary, data pointers |

## Only you

| Task | What is needed |
|---|---|
| 3.3 | Your own static-camera recordings (quiet + busy, at least one night). The only route to G2's 24 h figure, since MEVA is daytime only. Record any time; the node can record with `--record-dir`. |
| 6.9 | Supervisor review round |
| 6.10 | Venue formatting check, cover letter, submission |
| decisions | G299 remainder (Wave 4); VIRAT vs MEVA outdoor (Wave 5); the framing at 5.7 |
