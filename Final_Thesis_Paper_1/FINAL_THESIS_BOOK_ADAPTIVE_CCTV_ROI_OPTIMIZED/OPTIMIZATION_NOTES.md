# Overleaf Compile Optimization

This version preserves the thesis source text, bibliography, figures, page layout, and formatting.

## What changed
- The six TikZ diagrams are pre-rendered as vector PDF files under `diagrams/rendered/`.
- The main thesis no longer loads TikZ, so Overleaf does not rebuild those diagrams on every compile.
- The original editable TikZ source files under `diagrams/` are retained for future editing.
- Figure placement uses the same widths and centered figure structure as the original source.

## Overleaf
Upload the ZIP and compile `main.tex` with the normal PDFLaTeX/BibTeX workflow. No special compiler flag or shell escape is required.
