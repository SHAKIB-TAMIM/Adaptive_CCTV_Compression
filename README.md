# cctv

A camera node that records less while nothing happens, keeps the full picture around
an alarm and seals every event clip so that later changes show. How it was measured:
`docs/REPRODUCIBILITY.md`; every published number: `docs/claims_matrix.md`.

## Running the system

```bash
./start.sh
```

```bash
./stop.sh
```

`start.sh` starts the server (port 5000), the node for all cameras in
`configs/cameras.yaml` and the dashboard (http://localhost:3000). `stop.sh` first lets
the node finish its open event clips (up to 90 s): a clip without its manifest is no
evidence. Environment variables for `start.sh`:

| Variable | Default | Meaning |
|---|---|---|
| `CCTV_RECORD_DIR` | `server/recordings` | continuous video, one folder per camera |
| `CCTV_EVENT_DIR` | `server/events` | event clips with manifest |
| `CCTV_KEEP_GB` | `2` | per camera; beyond it the oldest continuous video is deleted, event clips never |
| `CCTV_CONFIG` | `configs/cameras.yaml` | the cameras |
| `CCTV_DISCOVER` | `1` | `0`: do not look for phone cameras on the network |
| `RETENTION_DAYS` | `7` | the server's preview pictures and CSV logs |
| `EVENT_RETENTION_DAYS` | `30` | event clips on the server |

What is recorded (policy v2, since 2026-12-17):

| State | Stored as | |
|---|---|---|
| NORMAL | continuous video, 640 px wide, 2 frames/s | still areas are held: what has not changed is not stored again |
| ALERT | continuous video, 854 px wide, every frame | the same; goes on for 10 s after the alert ends |
| CRITICAL | event clip only | every frame at the camera's size, from 15 s before the alarm to 10 s after it |

The network stream is the same video as the recording, packet for packet, so its
quality is fixed and the dashboard's quality sliders are switched off. They work when
the node runs without `--record-dir`.

Options of the node itself (`python3 edge-node/camera_manager.py --help`):
`--policy v1` records as before 2026-12-17, `--risk-model original` uses the hand-set
alarm rule, `--no-stream` only records, `--archive-encoder x264` makes event clips on
the processor.

Around the recording:

- **Person numbers.** Everybody in view gets a number, by position and movement
  (`edge-node/person_tracker.py`). It is not an identity: who comes back later, or
  appears on another camera, gets a new one. On a crowded campus walkway 98.6 % of a
  number's boxes showed the same person, and a person kept the number for 67 % of the time.
- **Camera control.** A camera with a `ptz` entry in `configs/cameras.yaml` (see
  `edge-node/ptz_controller.py`) follows a person. With a simulated camera, the only test
  so far, the person was in the middle half of the picture 82 % of the time.
  While a camera turns, nothing can be held still, so it records more.
- **Sounds** (`--audio`, off unless asked for). Screams, shots, explosions, breaking
  glass, alarms and sirens at this machine's microphone keep the camera at least in ALERT
  for 10 s; they raise no alarm by themselves. On labelled recordings it heard 81 % of the
  sirens, 72 % of the explosions, 56 % of the breaking glass and 33 % of the shots, and took
  none of 29 harmless sounds for danger. Screams were not tested.

Tests:

```bash
for t in evaluation/test_*.py; do python3 "$t" || echo "FAILED: $t"; done
```

```bash
(cd server && npm test)
```

## Reproducible RQ3 evaluation

Run the focused I420/ROI metric tests before encoding:

```bash
python3 -m unittest discover -s evaluation -p 'test_phase4_sota.py' -v
```

Use a new output directory for each run; the CLI writes run summaries and CSVs
to that directory. This example uses the same target rates for every primary
method:

```bash
python3 evaluation/phase4_sota.py \
  --output experiments/phase4_sota_run/primary \
  --targets 300,600,1200,1800,2400,3600 \
  --clips primary \
  --methods uniform,roi_qp,fg_bg,proposed \
  --skip-det

python3 evaluation/phase4_sota.py \
  --output experiments/phase4_sota_run/control \
  --clips control \
  --methods uniform,proposed \
  --skip-det
```

`--skip-det` skips only encoded-output detector-consistency scoring; source
frames are still detected once to build the cached ROI masks. The output
validates video-only HEVC Main, `yuv420p`, BT.709 limited-range metadata, frame
rate, resolution, and decoded frame count. `actual_kbps` is MP4 file size
(including container overhead) divided by source duration. See `runs.csv`,
`failures.csv`, `bd_diagnostics.json`, `provenance.json`, and the RD plots in
the selected output directory.
The x265 values are ABR bitrate requests with shared VBV constraints, not
strict CBR rates; use `actual_kbps` for rate-quality comparisons.

For this RQ3 comparison, Proposed uses the documented fixed risk-state
background scales (0.35/0.60/1.00), not `evaluation/rate_allocator.py`.
`ROI-QP` is the existing method label for background downscaling plus source
ROI restoration before uniform x265 encoding; it does not use encoder
per-region QP controls.

The evaluator dilates cached source boxes by 8 pixels for its protected-region
ROI-PSNR/SSIM. ROI methods restore that same clipped expanded region in the
Y/U/V input planes before encoding. `runs.csv` also reports strict
`roi_core_*` metrics over the detector boxes and `roi_guard_*` metrics over
the added 8-pixel ring, so boundary quality is visible separately. This
pre-encode restoration does not guarantee lossless ROI output: x265 still uses
one global ABR rate controller.
