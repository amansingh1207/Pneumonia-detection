# Project report

The assembled report is maintained in the team's Overleaf project. This folder is the local copy of its source.

## Files

- `elcvia_report.tex` is the main document. It includes the introduction, all three related-work paragraphs, the Stage 1–4 sections, the conclusion, and the three reference databases.
- `sections/` contains the section sources. Stage 4 results and discussion are in `sections/06_masking_experiment.tex`.
- `references_*.bib` contains the team's references.
- `project_report.pdf` is the compiled 15-page report.
- The figures are not duplicated here. They come from `results/`, and the TeX source expects them under `figures/`.

## Compile in Overleaf

1. Set `elcvia_report.tex` as the main document.
2. Keep the supplied `elcvia.sty` in the project root. It is part of the Overleaf template and is not included in this folder.
3. Compile with pdfLaTeX and BibTeX. The document uses `graphicx`, `booktabs`, `amsmath`, `hyperref`, and `cleveref`.

All reported experimental values are sourced from `results/` or `data/splits/`; each section identifies its source files in comments.
