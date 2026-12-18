# Remaining work plan

Written 2026-12-07 from `TASK.md`: 35 unfinished tasks, 13 in progress and 22 not started. Each task lists what "done" means and what blocks it. The order follows the machine's three bottlenecks: the network (~100–200 KB/s, the UCF and MEVA downloads first), the CPU (4 cores, shared by the running jobs) and the tasks that only you can do. Background jobs restart after a power-off with `bash experiments/ops/resume_jobs.sh`.

## Queue 2026-12-10 00:15 (run unattended overnight, one task after another)

**Status 2026-12-13 04:00:** the corridor (G423) with the calibrated rule finished 02:49 and is written up (C78–C80): 4 onsets in 3.65 h, stream 87.7 % smaller than uniform, 79.5 % with event archives (CI 65.7–89.9), so G2 passes there on the point estimate but not on the CI's lower end. Still running: ADOC 24 h (278/288 clips; its read follows by itself, about 08:00–10:00), the gym (G299) with the calibrated rule (1/44 clips, about Dec 14), and the new scenes (first TEST pass 168/180 encodes → matched quality + Faster R-CNN → the coverage rule's pre-registered read `rule_test.json`, then the three baselines, about Dec 14). Also done today: the storage figure shows the calibrated corridor, task 3.4 is closed, and the ADOC citation was checked against Crossref. Building the thesis now needs `TEXMFHOME=/mnt/sdb/documents/texmf`: `IEEEtran.bst` is only there, since `~/texmf` no longer exists.

**Status 2026-12-13 05:40:** ADOC finished 05:20 and is written up (C81–C84): G2's pre-registered 24 h test fails, −54.3 % with archives (CI −69.5 to −37.8); stream alone 35.0 % smaller; the walkway is busy (walkers in 98.3 % of daytime frames), the calibrated rule fires 143 onsets/h, and at night one fixed spot behind lit glass doors is detected as a person (post-hoc diagnosis, `evaluation/adoc_night_diag.py`). Left running: gym (G299) and the new scenes.

**Status 2026-12-13 15:00:** the six new scenes are finished and written up. The coverage rule's pre-registered test passed (C85), and the earlier ROI findings hold on the new scenes and pooled over 14 (C86). The fixed zone (C-zone) is nearly as good as per-frame regions on the new scenes alone. Still running: the gym (G299) with the calibrated rule (12/44 clips at 08:35); its write-up and the archive-cost rerun follow when `[g2cal] done` appears.

**Status 2026-12-16 16:15:** the gym run had stopped at 31/44 clips (network outage); its 13 missing clips are being fetched now, then the gym's reads run by themselves. Meanwhile: detection-loss wording corrected (C87), G1's explanation refined on 14 scenes (C88), ROI figure redrawn, abstract at 249 words. Left after the gym: its write-up, then your part (supervisor review 6.9, venue template and submission 6.10).

**Status 2026-12-16 19:52:** the gym is finished (44/44 clips) and written up: 61.8 % less storage than uniform recording with the event archives (C89), so G2 is final, not met. The reason is now measured (C91): critical events, not people in view. No experiment is running or planned. Left: your part (supervisor review 6.9; venue template and submission 6.10) and the release package at submission (6.7, from a fresh repository). When you are sure nothing has to be re-run, remove the `@reboot` line with `crontab -e`.

**Status 2026-12-17 01:40:** the consistency audit (6.8) is finished. Its last finding: the speed table had timed the prototype's network stream, not the recorder that the paper describes. The node was corrected and timed again (C96–C97): real time (15 fps) at 360×240 and in quiet 720p scenes, 13 fps in busy 720p scenes, 8.5–13.5 fps at 1080p, 5.4 fps at 1080p while the state stays CRITICAL. The abstract, the conclusion and the thesis say so. No experiment is running or planned; the `@reboot` line can go (`crontab -e`).

**Status 2026-12-18 13:45:** every test of the system update has finished and is written up (C100–C108). Storage of the ADOC day: 79.4 % less than uniform (C106), 81.2 % with the event clips of the graphics chip that `start.sh` uses, whose pictures are 2–3 dB lower in PSNR. Bandwidth: 41.94 % on 14 scenes, 32.89 % on G1's 8 (C107). Speed as `start.sh` runs: 1080p crowd 16.72 fps instead of 5.40, real 1080p cameras keep 15 fps, quiet 1080p with wind 11.74 instead of 13.24 (C108). With the node's x265 preset (veryfast instead of medium, sizes only) the same arm gives 41.71 % on 14 scenes and 32.57 % on G1's 8, with the same 8 scenes at 40 % or more (C107; `experiments/ops/hold_veryfast_20261218.sh`, run as the user unit `hold-vf-20261218`, which restarted once after the app's memory group was stopped at 10:57 by an out-of-memory check of mine). Open for me when asked: the manuscript and the thesis describe policy v1 (C1–C99) and need the v2 results (C100–C108), among them `section_discussion.tex:17`, which still says that audio, re-identification and camera control were not evaluated (now C102–C104); the CUET paper and poster. Open as before: Docker setup, the retention of `server/recordings/camera_0/2026-12-13`, region offsets not in the node.

**Status 2026-12-18 07:00 (system update for the missed targets and limitations, held-out tests):** recording policy v2 and alarm rule v2 are the node's default (policy v1 = every result up to C99). Tested once each on footage that had no part in the choices: small and colour manipulations (C100), live check of v2 (C101), camera control on a simulated camera (C102), sounds of danger (C103), person numbers (C104), alarm rule v2 (C105: 90.0 % of the UCF test incidents; walkway 7.5 alarms/h instead of 146, but there only 38 % of incidents caught). Two night steps stopped and were rerun on 18 Dec: the detection check of the bandwidth test (links to the reused encodes pointed one folder too high; no encode or setting changed) and the alarm test's walkway input check (corrected in `alarm_rule_v2.py`, `load_day`). Running: that detection check on the 8 G1 scenes (`experiments/ops/map_g1_rerun_20261218.sh`), the full-day storage of v2 (`day_rerun_20261218.sh`), then the speed runs by themselves (`after_all_20261218.sh` → `bench_node_v5_20261218.sh`). Open: the Docker setup cannot work as it stands (build context lacks `edge-node/`, `evaluation/` is not in the image, UDP to 127.0.0.1 between containers); the server's 7-day retention deletes the preview pictures of `server/recordings/camera_0/2026-12-13` (101 MB) at a server start from about 20–21 December unless `RETENTION_DAYS` is raised; the region-dependent quality of the bandwidth test's second arm is not in the node (ffmpeg's addroi is fixed per process; needs a small libx265 helper).

**Only you can settle, before submission:**

1. **Origin and licence of the thesis clips** (`data/thesis_clips`). One file carries a Vimeo tag and one shows recognisable faces, while thesis chapters 5 and 8 say the clips were recorded or compiled by the team. If they are downloads, those sentences need correcting and the paper has to name the sources.
2. Supervisor review (6.9).
3. Venue template and submission (6.10); the template download needs your OK.
4. Is the GitHub repository public? Older commits still contain camera footage, so the public release needs a fresh repository (6.7).
5. Optional: the energy of the recording node (C77 is for the earlier version). Unplug the charger and run `bash experiments/ops/energy_recording_node.sh`, about 11 minutes; then I write it up.
6. A backup: the manuscript (`paper/`) and all evidence (`experiments/`) are git-ignored and exist only on this laptop.

**2026-12-11 00:13:** the machine was off from 08:03 to 23:08 on 12-10, which stopped every job. Restarted with `bash experiments/ops/resume_jobs.sh` plus the night queue: UCF features 63/68 done (5 left), 4.1 on its last 2 of 8 scenes, G299 waits for UCF again, the night queue waits for UCF, then runs the calibration chain.

Closed tonight: 3.8 codec matrix, 4.2, 4.3 (C69); 4.13 smart-codec emulation (C70, 02:49 run end, written up).

**Running automatically** (each chained to its next step; detached from the chat):

| # | Task | Job and chaining | Then (me) |
|---|---|---|---|
| 1 | ~~Smart-codec emulation (weakness review)~~ done | `experiments/smartcodec_20261208/run_smartcodec.sh`: finished 02:49 | written up as C70 (paper `tab:roi`, Smart codecs paragraph; thesis Ch. 12) |
| 2 | 4.1 100-frame mAP | `g1_calibration.py --stage map --out experiments/g1_map100_20261207 --map-frames 100` (low priority) | **done 2026-12-11 22:16**, written up (C76) |
| 3 | ~~3.5 calibration~~ done 01:07 | `experiments/ops/night_queue_20261210.sh` finished: UCF features 200/200 → `risk_calibration.py --final` → `motion_baseline.py` (TEST half) → `archive_coalescing.py` | written up as C73 (calibration, 5.6 sweep, 6.3 parameters), C74 (motion-triggered recording vs the calibrated rule), C75 (coalescing per model); paper §3 / §5 / §6, thesis Ch. 12; learned model on the G299 clip: CRITICAL 2.2 % of the time, 3 onsets |
| 4 | ~~2.14 G299 (old rule)~~ skipped (your decision "5. B") | — | the connection went to the calibrated re-run (row G2 below) |
| 5 | ~~Coverage rule, secondary in-sample read~~ done 04:26 (C71) | `experiments/coverage_rule_20261210/run_secondary.sh` (started 02:56): encodes the missing S3[qh-0.05,qbg0.0] on the 8 existing TEST scenes, links the rest from `baselines_20261207` → matched quality, Faster R-CNN → `secondary_read.py` | report as in-sample only (the TEST results were known when the rule was written); the real test waits for the new scenes |

**Then, by me, in order:** pre-register the coverage-based offset rule from the DEV data (weakness review step 4); the G2 re-run (MEVA G423 + G299 with the calibrated model and `--features`, ~1 day of link) after G299 and the CRITICAL-share check; 4.10's corridor figure from its onsets; 4.9's optional speed-ups, each with an event-recall check; after every write-up: figures, number audit, both PDFs.

**Your answers, 2026-12-11 00:40:** (1) downloads approved, MEVA chosen over VIRAT → CDnet PETS2006 + winterStreet and four outdoor MEVA cameras (G328, G339, G424, G436) downloading, then `experiments/new_scenes_20261211/run_new_scenes.sh` (protocol fixed before any data: `PROTOCOL.md`); (2) recordings and second device left to me → the only public continuous 24-hour fixed-camera video found is ADOC ("A Day on Campus", ACCV 2020), which needs an access-request form in your name; second device: a 1-core / 1-thread proxy run (`experiments/ops/bench_cores_energy.sh cores`, after the UCF job); (3) energy left to me → RAPL needs root (sudo asks for a password), so power is measured from the battery gauge instead, automatically the next time the laptop runs on battery for a minute (`bench_cores_energy.sh energy`); (5) option B → G299's shipped-rule remainder skipped; the calibrated re-run (G423 + G299, all 44 clips) starts after the calibration. **Still needs you:** the ADOC access form (optional), the supervisor review (6.9), the Springer template download (6.10) and the release tag (6.7).

**Executed 2026-12-11 01:05–01:45:** smaller-device proxy redone with a kernel CPU quota (C72; the `taskset` attempt was invalid). Calibration chain finished → C73–C75 written up (paper §3, §5, §6; thesis Ch. 12). G2 calibrated MEVA re-run started. ADOC: your link → `adoc_v.1.1.zip` (1.94 GB, Google Drive) downloaded, four 6 h AVIs (2048×1536, 3 fps) and the event tracks extracted to `experiments/adoc_24h_20261211/data` (zip deleted); protocol fixed before any result (`experiments/adoc_24h_20261211/PROTOCOL.md`); harness `evaluation/adoc_longrun.py` (frame repetition to the 15 fps loop, storage capped at 3 fps; frame selection and cuts checked exact) and read `evaluation/adoc_read.py`; ADOC citation added to both bibliographies (the licence requires it).

**Auto-restart (2026-12-11, your request):** the user crontab runs `experiments/ops/resume_jobs.sh` 3 minutes after every boot (`crontab -l`; log `experiments/ops/autostart.log`); `DRY_RUN=1 bash experiments/ops/resume_jobs.sh` shows what it would start. Remove the entry with `crontab -e` when the experiments are finished.

## Status 2026-12-07 12:25

- **Done since the plan:** 4.7, 4.8 (C50–C52), 5.4 (C48), 5.5 (C49), 6.5 (C53).
- **Drafted:** 6.2 (related work; verify the new bib fields), 6.3 (method; waits for 3.5), 6.7 (reproducibility guide).
- **Prepared:** 4.4–4.6 (`evaluation/node_benchmark.py`, needs an idle machine; RAPL energy needs root read access).
- **Still running:** baselines (DEV 506/576 → TEST → detection loss), UCF features (72/200), G299 waiting.

## Plan 2026-12-07 20:15 (17 in progress + 9 not started; supersedes the 13:00 plan)

Since 17:21: baselines B/C finished (TEST 336 rows, detection loss, pooled-AP CIs), the real-time benchmark finished, the x264 codec matrix is running (67/192 encodes) with the 100-frame mAP queued behind it, UCF features 115/200.

**Executed 20:15–20:40:** 3.6, 3.7, 5.3, 4.4, 4.6 closed (C59–C62; paper §5 table, ablations, real-time table and discussion; thesis Chapter 11); 4.2 / 4.3 extended to the baselines; 6.2 closed (Crossref check, three page errors fixed); 6.7 guide extended; 6.8 audit rerun (401 numbers, exit 0); 3.5 interim calibration (CAL only, 117 UCF files) started 20:20. Left for the automatic jobs: 3.8 (89/192 encodes) → 4.1 (100-frame mAP) → write-up; UCF 118/200 → 3.5 final → 5.6 risk sweep, 6.3, then G2 / 2.14 (MEVA re-run, ~1 day of link) → 3.1 / 3.2 downloads. Yours: 3.3, 4.5 (RAPL), 6.9, 6.10, and the G299 decision.

### In progress (17)

| Task | State now | Next action | Owner, when | Done when |
|---|---|---|---|---|
| 2.14 multi-hour recordings | **done 2026-12-16**: corridor (C58, C78), gym (C89, hand-set rule on 25 of 44 clips by decision, C92), ADOC walkway 24 h (C81) | — | — | — |
| G2 storage gate | **not met, final 2026-12-16**: the pre-registered 24 h test (ADOC) costs 54.3 % more than uniform recording with archives (C81); calibrated rule: corridor 79.5 % less (C78, CI lower bound 65.7 %), gym 61.8 % less (C89); shipped rule fails on daytime footage (C46, C58, C92) | — | — | — |
| 3.4 sequence manifest | **done 2026-12-13**: `docs/sequences.csv` (31 rows) adds the six new scenes' DEV / TEST segments, the four ADOC parts (checksums only, per the licence) and the new-scene MEVA source list | — | — | every evaluated sequence listed with checksum |
| 3.5 risk calibration | done (C73) | — | — | `risk_model_learned.json` (τ 0.718, d 1, T_h 2 s); the re-thresholded hand-set score never met the budget |
| 3.6 baseline B | TEST done | write-up: BD vs A0 / S1, cut, detection loss, paired vs S3 | me, now | `[x]` + C59 |
| 3.7 baseline C | TEST done | same, zone and centre variants | me, now | `[x]` + C59 |
| 4.1 independent mAP | 20-frame (C35, C36) and 100-frame (C76) mAP done | — | done 2026-12-11 | pooled AP resolves 1 pt on 3/8 scenes; class-mean mAP reported as unresolved |
| 4.2 BD-rate + CIs | S3 (C47) and baselines (stats JSON) done | add the codec matrix when 3.8 ends | me | all arms and codecs in the stats JSON |
| 4.3 significance tests | same | same | me | same |
| 5.6 sensitivity | done: QP offsets (C56), GOP (C24), risk threshold / hold / debounce (C73, 81 points) | — | — | — |
| 6.2 related work | section written | verify the 11 new bib entries against Crossref | me, now | every entry checked (DOI, venue, year) |
| 6.3 method section | done: calibrated rule's parameters filled (C73) | — | — | no `\pending` in §3 |
| 6.4 experiments section | written | fill baselines (now), real time (now), codec matrix and mAP (later) | me | no `\pending` left |
| 6.6 figures / tables | 3 figures | rerun after each result batch | me | regenerated from final files |
| 6.7 reproducibility | guide drafted | add the new scripts now; tag at submission | me now, you at submission | tag + guide |
| 6.8 consistency audit | 287 numbers traced | rerun after each write-up | me | audit exits 0 on the final text |
| 6.10 venue + cover letter | cover letter drafted | Springer template (download needs your OK), submission | you | submitted |

### Not started (9)

| Task | Plan | Owner, when | Done when |
|---|---|---|---|
| 3.1 CDnet scenes | ~~done 2026-12-13~~: PETS2006 + winterStreet in the scene set; rule test (C85) and generalisation incl. baselines, 14-scene pooled statistics (C86) | — | done | ≥ 4 CDnet scenes incl. night in the BD tables |
| 3.2 VIRAT / UA-DETRAC | ~~done 2026-12-13~~: MEVA outdoor G328 / G339 / G424 / G436 (your OK), C85 / C86 | — | done | clips + caches + BD rows |
| 3.3 own footage | **24 h figure done with ADOC** (C81–C84, 2026-12-13): one busy campus camera; own quiet / night recordings would test the other end | — | optional | — |
| 3.8 codec matrix | x264 running (S3 / uniform / long GOP); x265 = G1; AV1 cannot carry ROI offsets in FFmpeg 6.1 → not a method arm | automatic → me, ~1 h | x264 + x265 BD tables + stats |
| 4.4 latency / FPS / CPU | benchmark finished | write-up now | me, now | `[x]` + C61 |
| 4.5 energy | **done 2026-12-12 (C77)**: battery-gauge run 10:51–11:00 (you unplugged), all samples on battery. The node adds +4.90 W / 0.512 J per analysed frame at 720p and +5.07 W / 0.435 J at 360×240. The 00:36 power-cut attempt was void: mains power was back before sampling, and `systemd-run --user` had no D-Bus session under the autostart. The script is fixed. RAPL stays root-only; it is no longer needed | — | J per analysed frame (whole system) |
| 4.6 multi-camera | benchmark finished (1–4 cameras) | write-up now | me, now | `[x]` + C62 |
| 5.3 ROI QP on / off | S3 vs long GOP alone (same GOP) from the baselines TEST run | me, now | `[x]` + C60 |
| 6.9 supervisor review | send the paper + thesis | you | review round closed |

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
| 4.1 | Faster R-CNN on 100 frames per segment at the matched points (S3 vs uniform) | done (C76) |
| 5.1 / 5.2 | analyse existing evidence: states off = uniform stored stream vs W3 (MEVA); temporal adaptation of analysis on vs off (C27), of storage via per-state rates (C29) | now |
| 5.6 | QP-offset grid (G1 DEV, 9 sets) and GOP length (C24) now; risk-threshold sweep with 3.5 | now + 3.5 |
| 6.6 | figures from evidence files | now |
| 6.8 | scripted audit: every number in the paper traced to the claims matrix | now |
| 6.10 | cover letter draft now; Springer template needs a download (your OK); submission is yours | now + you |
| Thesis book | new chapter with the post-thesis work + rebuilt PDF | now |
| 3.5 / 2.14 / G2 / 6.3 | UCF features (running) → calibration → MEVA re-run with the calibrated rule | ~2 days, network |
| 3.1 / 3.2 | CDnet / VIRAT downloads | after 3.5 + MEVA, network |
| 3.3 / 6.9 | your recordings; supervisor review | you |
| 4.5 | done 2026-12-12 from the battery gauge (C77) | — |
| 3.4 / 6.2 / 6.7 | manifest done for the current set; verify 11 bib entries; release tag at submission, from a fresh repository because this one's old commits hold camera footage | me, at submission |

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
| G2 (daytime) | MEVA re-run of G423 + G299 with `--risk-model` and `--features experiments/risk_calibration_20261206/features_meva` (W3 arms + archive term; the cached per-frame features give the motion-recording baseline and the coalesced archive charge on the corridor offline, `motion_baseline.py`, `archive_cost.py`; ~11 GB, ~1 day) | storage cut incl. archives, CRITICAL recall |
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
| 4.11 | Done 2026-12-07 (C67): motion-triggered recording baseline; the shipped rule is dominated on UCF-Crime. Open: re-run `motion_baseline.py` with the final calibrated settings (all videos) and, before the G2 re-run, the learned model's CRITICAL share on the G299 features (interim: CRITICAL most of the time on the one cached gym clip) |
| 4.12 | Done 2026-12-07 (C68): DCT perceptual-hash baselines and near-threshold edits; ours detects 30/32 small boxes vs 3/32 for the whole-frame pHash, block pHash detects nothing. Open: the mean-preserving paste defeats every content signature (a keyed cell layout is untested) |
| 4.10 | Done 2026-12-07 (C66): coalesced, by-reference event archives in both nodes; −42.5 % archived time on the cached real onset sequences (shipped risk model). Corridor figure done 2026-12-13 (C79: −20.6 % under the shipped rule; on C78's live onset times the two storage-clip onsets do not overlap) |
| 4.9 | Done 2026-12-07 (C63–C65): exact optimiser fast path, opt-in ONNX Runtime detector, preview rate; idle v2 benchmark (`experiments/ops/bench_v2_after_queue.sh`). Open, each needs an event-recall check first: detection worker thread, smaller detector input, deadline-based pacing (a paced 720p camera runs at 9.7 fps against 11.4 unpaced) |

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
