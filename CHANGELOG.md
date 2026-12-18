# Changelog

## [Unreleased]

### Added
- Recording policy v2, now the default: still areas are held, an event is stored once,
  long key-frame interval, one quality everywhere (`edge-node/still_hold.py`,
  `motion_regions.py`, `hold_recorder.py`). `--policy v1` records as before.
- Alarm rule v2 (`configs/alarm_rule_v2.json`): a person or vehicle must be in the
  picture, and the limit rises where alarms would otherwise become frequent.
- Event clips on the graphics chip (`--archive-encoder gpu`), disk limit per camera
  (`--keep-gb`), playback of recorded video in the dashboard (`server/playback.js`).
- Finer frame signature for event clips, with colour (`yuv-64-v2`); older clips are
  still checked with theirs.

### Changed
- The network stream is the recording itself; a second encoder no longer runs.
- People are numbered by position and movement (`edge-node/person_tracker.py`). The
  comparison of colours it replaces (`reid_tracker.py`, removed) gave everybody the same
  number. Numbers across cameras are no longer claimed.
- Sounds are off unless asked for (`--audio`).
- The server keeps event clips 30 days and no longer stores preview pictures of cameras
  that record by themselves.

### Fixed
- Ctrl+C or SIGTERM could lose the end and the manifest of the last event clip.
- A slow or missing server held up the node; alarms sent meanwhile were lost.
- The server's automatic bandwidth control lowered the detection rate.
- A network camera that dropped out, or was off at the start, stayed dark until the node
  was restarted (`edge-node/camera_source.py`).
- `stop.sh` could kill a browser connected to the server, a program that uses the webcam,
  or a terminal whose command line contains the names of the system's programs.
- On the live screen a walking person left a trail of old boxes, and the box lagged behind.
- `deployment/docker-compose.yml` mounted the repository's `experiments/` where the server
  deletes folders after a week. The server now uses a folder of its own,
  `server/samples`.
- Camera control sent the place of a person in the picture as a share of the camera's
  whole turning range, with a new command for every frame, and never told HTTP cameras to
  stop. It now uses the field-of-view scale of ONVIF, one turn at a time.
- Sounds never reached the camera node, screams counted as talking, thunder and fireworks
  as explosions, and a sound was drawn as activity in the middle of the heat map.
- Names sent to the server could reach files outside its folders and, in `/reconstruct`,
  the command line; they are now reduced to letters, digits, `_`, `.` and `-`.

### Fixed
- RQ3 ROI reconstruction now reads standard planar I420 Y, U, and V planes
  correctly, and all comparison methods produce video-only HEVC Main/yuv420p
  outputs with verified BT.709 metadata.
- Removed the target-bitrate-dependent Proposed scale adjustment; the RQ3
  heuristic now uses the documented fixed risk-state scales.
- ROI PSNR/SSIM now use a union mask so overlapping detections are not counted
  multiple times; invalid or truncated encodes are excluded and recorded.
- ROI-path input restoration now uses the same clipped 8-pixel box expansion
  as the protected-region metric. Results also separate detector-box core and
  guard-ring PSNR/SSIM; the common x265 encode remains lossy and global.

### Documentation
- Updated the RQ3 addendum with the validated full v5 bitrate ladder,
  mask-correction comparison, ROI BD-rate, and background/full-frame trade-offs.
