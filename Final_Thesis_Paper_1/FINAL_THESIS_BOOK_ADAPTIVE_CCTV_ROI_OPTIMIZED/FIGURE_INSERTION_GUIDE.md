# FIGURE INSERTION GUIDE — Final Thesis Book (Adaptive CCTV ROI)

All figures except Fig. 8.1–8.2 are inserted and final. No vague placeholders
remain in Chapters 1–7 and 9–14; Chapter 8 specifies the two screenshots that
must be captured from the running stack.

| Figure | Title | Chapter | Source | Status | Action |
| ------ | ----- | ------- | ------ | ------ | ------ |
| Fig. 5.1 | Overall system architecture (3-tier TikZ) | Ch. 5.1 | `diagrams/architecture.tex` ← `edge-node/`, `server/server.js`, `dashboard/src/app/` | READY | none |
| Fig. 5.2 | End-to-end execution flowchart (TikZ) | Ch. 5.1 | `diagrams/workflow.tex` ← `edge-node/capture_stream.py` | READY | none |
| Fig. 5.3 | Risk-state machine (TikZ) | Ch. 5.3 | `diagrams/risk_states.tex` ← risk thresholds 0.30/0.65/0.50 in code | READY | none |
| Fig. 6.1 | ROI generation sub-pipeline (TikZ) | Ch. 6.1 | `diagrams/roi_pipeline.tex` ← `detector.py`, `capture_stream.py` | READY | none |
| Fig. 6.2 | ROI overlay, real YOLO cache boxes | Ch. 6.1 | `figures/fig_roi_overlay.png` ← `data/thesis_clips/motion_only.mp4` frame 100 + `experiments/phase4_sota/cache_motion_only.json` | READY | none |
| Fig. 6.3 | Uniform vs proposed frame compare | Ch. 6.2 | `figures/fig_compression_compare.png` ← `experiments/phase4_sota/motion_only_{A-uniform,D-proposed}_600kbps.mp4` + `roi_metrics.csv` | READY | none |
| Fig. 7.1 | Phase 1 risk/agreement overview | Ch. 7.2 | `figures/fig_phase1_overview.png` ← `cdnet_scene_results.csv`, `ucf_video_results.csv` | READY | none |
| Fig. 7.2 | Phase 2 ROC + PR (recomputed) | Ch. 7.3 | `figures/fig_phase2_roc_pr.png` ← `predictions.csv` (AUC 0.9962, AP 0.9903 verified) | READY | none |
| Fig. 7.3 | Phase 2 reliability diagram | Ch. 7.3 | `figures/fig_phase2_reliability.png` ← `calibration_table.csv` | READY | none |
| Fig. 7.4 | Hash-chain structure (TikZ) | Ch. 7.4 | `diagrams/forensic_chain.tex` ← `evaluation/forensic_chain.py` | READY | none |
| Fig. 7.5 | Tamper example, real frames | Ch. 7.4 | `figures/fig_tamper_example.png` ← `evidence_original/` + `evidence_tampered/ev_00050.jpg` | READY | none |
| Fig. 7.6 | Phase 4 global RD curve | Ch. 7.5 | `figures/fig_phase4_rd_psnr.png` ← `roi_metrics.csv` | READY | none |
| Fig. 7.7 | Phase 4 ROI RD curve | Ch. 7.5 | `figures/fig_phase4_rd_roi.png` ← `roi_metrics.csv` | READY | none |
| Fig. 7.8 | Phase 4 background RD curve | Ch. 7.5 | `figures/fig_phase4_rd_bg.png` ← `roi_metrics.csv` | READY | none |
| Fig. 7.9 | Matched-bitrate ROI chart | Ch. 7.5 | `figures/fig_phase4_matched.png` ← `roi_metrics.csv` 600-kbps rows | READY | none |
| Fig. 8.1 | Live monitoring dashboard | Ch. 8.4 | Capture: `dashboard/src/app/live/page.js` view with ROI overlays + state + metrics, 16:9, ~1300px, no browser chrome | NEEDS CAPTURE | run stack (`start.py`), open live route, screenshot |
| Fig. 8.2 | Metrics + forensic playback | Ch. 8.5 | Capture: `metrics/page.jsx` charts + `playback/page.js` `RecordingPlayback`, two cropped 16:9 panels | NEEDS CAPTURE | run stack with ≥1 recorded event, screenshot each panel |
| Fig. 9.1 | Gantt chart | Ch. 9.2 | `figures/gantt_chart_lightblue.pdf` (template illustration) | TEMPLATE | replace with actual timeline if required |

## Regeneration commands (repo root)

```bash
python3 FINAL_THESIS_BOOK_ADAPTIVE_CCTV_ROI/diagrams/generate_figures.py
python3 FINAL_THESIS_BOOK_ADAPTIVE_CCTV_ROI/diagrams/generate_frame_figures.py
```

Recomputed metrics print a self-check: `AUC=0.9962 (evidence: 0.9962)`,
`PR-AUC=0.9903 (evidence: 0.9903)`. If these ever differ, do NOT use the
figure — investigate the evidence first.
