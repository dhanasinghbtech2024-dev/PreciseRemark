# Compiling the Camera-Ready IEEEtran PDF (Overleaf — 60 seconds)

This folder is a complete, self-contained **authentic IEEE two-column conference paper** (`\documentclass[conference]{IEEEtran}`) with vector PDF figures and 17 verified clickable BibTeX references.

## Option A — Overleaf (Recommended, zero install)
1. Zip this entire `paper_latex/` folder (`main.tex`, `references.bib`, and `figures/`).
2. Go to https://www.overleaf.com → **New Project → Upload Project** → upload the zip.
3. Replace `[Author Name]`, `[Department / University Name]`, `[City, Country]`, `[author@university.edu]`, and `https://github.com/YOUR-USERNAME/YOUR-REPO` in `main.tex`.
4. Click **Recompile** → download your crisp, CGO/IEEE-grade camera-ready PDF!

## Option B — Local LaTeX (if TeX Live / MiKTeX is installed)
```sh
pdflatex main && bibtex main && pdflatex main && pdflatex main
```
