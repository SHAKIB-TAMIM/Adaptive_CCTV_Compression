# FINAL QC REPORT — Adaptive CCTV ROI Thesis Book

Date: 2026-09-23. Folder: `FINAL_THESIS_BOOK_ADAPTIVE_CCTV_ROI/`.
Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main`
(TeX Live 2023, pdfTeX 1.40.25). Output: 69 pages, A4.

## Typography

- Font system (`pdffonts`-verified): NimbusRomNo9L Regular/Medium/Italic
  (Times clone, template authority) for all text, headings, captions, tables,
  TOC/LOF/LOT, front matter, bibliography; Computer Modern (CMR/CMMI/CMSY/
  CMEX) for math — identical in kind to the demo PDF; NimbusMon monospace
  for code/paths/URLs; serif (DejaVu Serif) inside generated matplotlib
  figures; TikZ diagrams inherit Times. The sole sans-serif embedding
  (DejaVuSans) comes from the inherited template Gantt PDF, which is
  flagged for replacement with the actual timeline.
- Chapter style (centered uppercase + rule), section hierarchy, caption style
  (`Figure X.Y:` / `Table X.Y:`), and front-matter order match the supervisor
  template. No per-file font overrides remain.
- Fixed during repair: `step` style name collided with TikZ's reserved grid
  key (renamed `proc`); math in section titles wrapped in `\texorpdfstring`;
  `\epath` (breakable typewriter) + `\UrlBreaks` for long evidence paths;
  widow/orphan penalties set.

## Layout

- Margins/geometry/spacing unchanged from template. All tables fit within
  text width (`\small` + `p{}` columns where needed). Equation 4.1 split over
  two lines. Chapter 4 closes with the fairness-lock table (no widow page).
- Page numbering: roman front matter → arabic body (duplicate-anchor warning
  eliminated via `hypertexnames=false`). TOC, LOF (19 entries), LOT correct
  and hyperlinked. No empty/duplicated pages found in page-by-page render
  inspection (all 69 pages rendered to PNG and reviewed).

## Content

- All 14 chapters + appendix complete. Numbers audited against evidence:
  Phase 1 (0.563/0.492/0.024 risks; 0.976/0.778/0.803 agreement; UCF 0.467/
  0.994/0.068; 514 inferences), Phase 2 (AUC 0.9962, F1 0.919, P 0.850,
  R 1.00, spec 0.936, PR-AP 0.990, Brier 0.088; LOVO degeneracies stated),
  Phase 3 (470/470 clean; 1 missing + 4 hash + 416 chain; 5/5 localized),
  Phase 4 (matched ROI-PSNR 34.7 vs 31.6 vs 31.5 dB; BD-rate withheld;
  consistency 1.0 labelled internal). Negative result preserved and headlined
  as such. Old exploratory figures (-87.95%, 20.4 FPS, etc.) appear nowhere
  as results. Risk≠anomaly, calibration limits, exact-byte-only forensics
  stated in abstract, results, and conclusion consistently.

## References

- 45/45 bibliography keys cited (script-verified); IEEEtran style; bibtex
  clean; zero undefined citations; zero undefined references.

## Figures

- Real TikZ architecture (5.1), flowchart (5.2), state machine (5.3), ROI
  pipeline (6.1), hash chain (7.4) — all code-verified, rendered legibly.
- Evidence-rendered PNGs: ROI overlay from live YOLO cache, uniform-vs-
  proposed frame compare from real encodes, Phase 1 overview, recomputed
  ROC/PR + reliability, tamper pair from real evidence, 3 RD curves, matched-
  bitrate chart. Reproduced by scripts in `diagrams/`.
- Outstanding: dashboard screenshots 8.1–8.2 (specified, require running
  stack); template Gantt retained as labelled illustration.

## Compilation (final run)

- exit 0; 0 LaTeX errors; 0 warnings (excl. standard over/underfull box
  notices — final run: none); 0 overfull boxes; 0 undefined references.

## Final Status

**READY FOR MANUAL FINAL REVIEW** — pending only the manual actions listed
in README_FINAL_THESIS.md (screenshots, personal-details check, optional
Gantt replacement). No technical issue remains.
