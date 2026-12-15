# `toho` Method Overview Slide Deck (Reproducible Source)

This directory contains the reproducible Python scripts that generate the 18-slide color-matched PowerPoint presentation (`docs/toho_bwot_overview.pptx`, ignored by git as a binary artifact) explaining `toho` (`BW-OT`), contrasts with Standard ComBat and PCNtoolkit (Bayesian HBR), modular extensions, and data/sample-size requirements.

## Regenerate the Deck

From the repository root:

```bash
# 1. Generate all color-matched 300-DPI method & contrast figures (into docs/slides/figs/)
.venv/bin/python docs/slides/make_figures.py
.venv/bin/python docs/slides/make_extra_figures.py

# 2. Build docs/toho_bwot_overview.pptx (18 slides with speaker notes)
uv run --no-project --with python-pptx --with pillow python docs/slides/build_deck.py
```

Generated `.png`, `.pdf`, and `.pptx` files are ignored via `.gitignore` so only text source scripts remain tracked in git.
