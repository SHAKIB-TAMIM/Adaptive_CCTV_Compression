# README — FINAL THESIS BOOK: Adaptive CCTV Compression (Dynamic ROI Control)

Self-contained LaTeX thesis package. Everything needed to reproduce the final
PDF lives inside this folder; no file outside it is referenced.

## Folder contents

- `main.tex` — document root (preamble, front-matter order, chapter order,
  bibliography, appendix). Formatting follows the supervisor template:
  `report` class, 12pt, A4, Times, 1.5 spacing, 1.2in left / 0.8in right.
- `frontmatter/` — titlepage, declaration, approval, abstract,
  acknowledgement, abbreviations.
- `chapters/chapter1.tex` … `chapter14.tex` — the 14 chapters.
- `appendices/appendixA.tex` — evidence matrix, citation matrix, visual
  checklist, claim audit.
- `references.bib` — 45 references (IEEEtran). Do NOT replace with the old
  violence-detection set; the `.bib` keys are cited throughout Chapter 2.
- `figures/` — logo, Gantt PDF, and all generated PNG figures
  (`fig_*.png`, produced by the scripts in `diagrams/`).
- `diagrams/` — reproducible figure sources:
  - `architecture.tex`, `workflow.tex`, `risk_states.tex`,
    `forensic_chain.tex`, `roi_pipeline.tex` (TikZ, `\input` from chapters);
  - `generate_figures.py` (CSV evidence → result plots, serif typography);
  - `generate_frame_figures.py` (MP4/JSON/JPG evidence → ROI overlay,
    compression comparison, tamper example).
- `styles/` — reserved for local style files (currently unused; the preamble
  in `main.tex` is authoritative).
- `generated/` — page-render inspection artifacts (not needed for the build).
- `Thesis_Final_Book_Adaptive_CCTV_ROI.pdf` — the final compiled PDF.

## How to rebuild the PDF

Requires TeX Live (pdflatex + bibtex) and the bibliography style `IEEEtran.bst`
(Debian/Ubuntu package `texlive-publishers`, or a copy in your personal TeX tree,
`TEXMFHOME`). Without it bibtex writes an empty `main.bbl` and every citation
prints as `[?]`, although pdflatex reports no error: check `kpsewhich IEEEtran.bst`.
Inside this folder:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

To regenerate the evidence figures from the project (run from the repo root
`/home/brothers/cctv-compression`, needs python3 + matplotlib + opencv):

```bash
python3 FINAL_THESIS_BOOK_ADAPTIVE_CCTV_ROI/diagrams/generate_figures.py
python3 FINAL_THESIS_BOOK_ADAPTIVE_CCTV_ROI/diagrams/generate_frame_figures.py
```

## Files that must NOT be edited manually

- `main.pdf`, `main.aux`, `main.bbl`, `main.blg`, `main.log`, `main.out`,
  `main.toc`, `main.lof`, `main.lot` — build artifacts (regenerated).
- `figures/fig_*.png` — regenerate via the scripts above instead of editing.
- `generated/` — inspection snapshots only.

## Known remaining manual actions (see FINAL_QC_REPORT.md)

1. Capture dashboard screenshots (Figures 8.1–8.2) per Chapter 8 specs.
2. Verify title/approval personal details against departmental records.
3. Replace the template Gantt PDF with the actual timeline if required.
