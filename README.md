# Solar adoption in Fribourg buildings

Semester project for Advanced Data Analytics (HEC Lausanne, Master in Finance), autumn 2026, by Gauthier Loyer.

## Purpose
Research question: which residential buildings in the canton of Fribourg are most likely to install their first photovoltaic (PV) system within two years, and which building traits carry that ranking? The ranking uses public Swiss federal data only (building register, plant register, roof suitability, electricity tariffs).

Evaluation is out-of-time: the models are fitted with cut-off 2021-12-31 (label window 2022-2023) and scored with cut-off 2023-12-31 (label window 2024-2025). The design, definitions and acceptance test are in `SPEC.md`; every design choice and its reason is in `docs/decisions.md`.

## Main result
From `figures/metrics.csv`, test pool of 51,725 buildings with 4,020 first installations in 2024-2025: the share of adopters captured in the top 10% of the ranking is 0.195 for the LASSO, 0.191 [0.176, 0.210] for the register lookup baseline (train adoption rate per building class x construction period), 0.131 for the neighbour PV share baseline and 0.073 for the roof yield baseline (random: 0.100); ROC AUC is 0.664, 0.647 [0.631, 0.661], 0.598 and 0.481. The lookup is close to the LASSO on capture at 10% (paired gap 0.003, interval [-0.013, 0.023] contains 0) but below it on ROC AUC (0.017 [0.010, 0.024]). Refitting the LASSO without one feature group, the construction period lowers test ROC AUC most (gap -0.032 [-0.038, -0.026]); without roof features the gap is -0.001 [-0.003, 0.001] (`figures/ablation.csv`, descriptive). Intervals, further metrics and caveats are in `figures/report.md`.

## Repository map
- `code/`: the pipeline. `01_get_data.py` (the only stage that uses the network), notebooks `02_clean`, `03_features`, `04_model`, `05_figures`, and `helpers.py` (shared, unit-tested functions). It is not a Python package (the name would clash with the standard-library module `code`), so there is no `__init__.py`.
- `data/processed/`: committed Parquet extracts and tables (building level, open federal data) and `sources.json` (URL, size, time and sha256 of each download). `data/raw/` holds the downloads and is git-ignored.
- `figures/`: every figure and table of the paper, `metrics.csv` and a generated results report; `figures/README.md` indexes each file.
- `paper/`: LaTeX source of the paper (see `paper/README.md`).
- `tests/`: pytest suite (helper functions, leakage checks, committed data, figure index, paper wiring).
- `docs/`: `decisions.md` (design choices and reasons), `data_sources.md` (URLs, versions, licences, citations), `progress.md` (development log), `ai_log.md` (AI assistance log).
- `SPEC.md` (design specification), `TASKS.md` (development plan), `CLAUDE.md` (instructions for the AI coding assistant).
- `.claude/`, `.github/`: assistant configuration and the CI workflow (declared in the paper appendix).

## Install
Python 3.11 or later is needed (pandas 3 and scikit-learn 1.8 or later require 3.11). One set of pinned versions in `requirements.txt` installs on 3.11 and later; results were produced and checked on Python 3.11 and 3.13 (outputs identical), and CI runs 3.11.
```
pip install -r requirements.txt
```

## Run order
From the repository root, in this order. Each stage reads only what the previous one saved.
1. `code/01_get_data.py` (optional, network, about 1.5 GB): downloads the four sources into `data/raw/` and writes the Fribourg extracts `pv_fr`, `buildings_fr`, `roofs_fr`, `tariffs_fr` (and the September plant snapshot) to `data/processed/`. Its outputs are committed, so skip it for a reproduction: the registers change daily, and a new download gives newer data and different numbers. `python code/01_get_data.py <source names>` runs only the named sources (`plants`, `buildings`, `roofs`, `plants_2026_09`, `tariffs`).
2. `02_clean.ipynb`: extracts -> `buildings_clean` (residential population with roof aggregates) and `heating_clean`.
3. `03_features.ipynb`: -> `model_table` (pool buildings at both cut-offs: features and labels), `heating_features`, and the pool-filter, register-lag and heating-leak tables.
4. `04_model.ipynb`: -> `predictions` (three baselines, LASSO, neural networks, heating sensitivity run), `ablation_scores` (test scores of the LASSO refits on feature groups), `gp_cells` (Gaussian process on LASSO residuals), `segments` (PCA and k-means), LASSO cross-validation and summary files.
5. `05_figures.ipynb`: -> `metrics.csv` with bootstrap intervals, `ablation.csv` (paired gaps of the feature-group refits), all figures and tables, and `report.md`.

Stages 02 to 05, each on a fresh kernel, no network:
```
for n in 02_clean 03_features 04_model 05_figures; do
  jupyter nbconvert --to notebook --execute --output-dir /tmp/nb code/$n.ipynb
done
```
The executed copies go to `/tmp/nb`; the committed notebooks stay untouched. Data are written to `data/processed/` and figures to `figures/`. Checks: `pytest` and `ruff check .`.

## Runtime and machine
- Measured on 2026-12-18 from a fresh clone of the repository, in a new Python 3.11.18 environment built from `requirements.txt`, with network access cut and the run pinned to a fixed number of CPU cores (a small cloud container, 15 GB memory, no GPU). Stages 02 to 05 on fresh kernels: **1 core: 10 minutes 55 seconds** (02: 3 s, 03: 4 s, 04: 456 s, 05: 192 s); **2 cores: 7 minutes 57 seconds** (04: 352 s, 05: 118 s); 4 cores: about 5.5 minutes (04: 266 s, 05: 64 s). Every checked output was reproduced byte for byte; figure PDFs differ in bytes only. The LASSO fits and bootstrap replicates run in parallel on all available cores (`N_JOBS` in `code/helpers.py`); results do not depend on the number of cores.
- CI (GitHub-hosted ubuntu runner, Python 3.11): install, lint, tests and stages 02 to 05 in about 5 minutes.
- Stage 01: about 15 seconds on top of the 1.5 GB download.
- Course workspace (Nuvolos): Python 3.11 or later; CPU not reported and not yet timed there.

## Outputs
`figures/` holds the PDF figures, the `.tex` table fragments used by the paper, `metrics.csv` and `report.md`; `figures/README.md` lists each file and the stage that writes it. Paper outputs are aggregated (rates by group, grid-cell maps, metrics); the building-level extracts are only in `data/processed/`.

`figures/report.md` is a plain-language report of the last run (what was run, headline numbers with intervals, verdicts, limits), written by `code/05_figures.ipynb` and shown at the end of that notebook. It is a run report, not paper text.

## Paper
The LaTeX source is in `paper/` (build with `latexmk -pdf main.tex` from that folder; see `paper/README.md`). It pulls every figure and table from `figures/`.

## Data sources
All four are Swiss federal open data, with source attribution required. URLs, versions, terms and suggested citations are in `docs/data_sources.md`.
1. SFOE register of electricity production plants: PV plants with the building identifier (EGID).
2. FSO federal register of buildings and dwellings (GWR), canton Fribourg, public level.
3. SFOE roof solar suitability (sonnendach.ch): roof area, irradiation and electricity yield per roof surface.
4. ElCom electricity tariffs per municipality, read from LINDAS.

## Reproducibility
- The extracts in `data/processed/` are committed; `data/processed/sources.json` records which download produced them.
- CI re-runs stages 02 to 05 and fails if the regenerated tables (`figures/*.tex`) and the files `metrics.csv`, `lasso_cv.csv`, `segments_summary.csv`, `ablation.csv` and `report.md` differ from the committed ones. PDFs and `gp_summary.csv` are not compared because they can differ between machines.
- Seeds are fixed. The neural network scores are stored at 4 decimals and the others at 6, so that small floating-point differences between machines do not change the ranking.

## AI use
AI assistance (Claude Code) was used as the course allows; its use is declared in the paper appendix. Each request and the files it touched are logged in `docs/ai_log.md`, design decisions are in `docs/decisions.md`, and `.claude/` holds the assistant configuration.

## Recording
Recording: link to be added before submission.
