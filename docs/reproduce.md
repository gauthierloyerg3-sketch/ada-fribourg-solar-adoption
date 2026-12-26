# Reproduction details

Detail moved out of the README: what each stage writes, the full runtime measurements, and what CI checks.

## Repository map
- `code/`: the pipeline. `01_get_data.py` (the only stage that uses the network), notebooks `02_clean`, `03_features`, `04_model`, `05_figures`, `helpers.py` (shared, unit-tested functions: data, features, models) and `report.py` (table and report text formatting). It is not a Python package (the name would clash with the standard-library module `code`), so there is no `__init__.py`.
- `data/processed/`: committed Parquet extracts and tables (building level, open federal data) and `sources.json` (URL, size, time and sha256 of each download). `data/raw/` holds the downloads and is git-ignored.
- `figures/`: every figure and table of the paper, `metrics.csv` and a generated results report; `figures/README.md` indexes each file.
- `paper/`: LaTeX source of the paper (`main.tex`); the built `paper.pdf` is at the root. To rebuild: put `siamart171218.cls` from the Overleaf "Template for SIAM Journals" in `paper/` (not committed: its licence allows distribution only with the full SIAM macro package), run `latexmk -pdf main.tex` there and copy `main.pdf` to `../paper.pdf`. Without the class file, `main.tex` falls back to the `article` class.
- `tests/`: pytest suite (helper functions, leakage checks, committed data, figure index, paper wiring).
- `docs/`: `decisions.md` (design choices and reasons), `data_sources.md` (URLs, versions, licences, citations), `progress.md` (development log), `ai_log.md` (AI assistance log), this file.
- `SPEC.md` (design specification), `TASKS.md` (development plan), `CLAUDE.md` (instructions for the AI coding assistant).
- `.claude/`, `.github/`: assistant configuration and the CI workflow (declared in the paper appendix).

## Python versions
pandas 3 and scikit-learn 1.8 or later require Python 3.11. One set of pinned versions in `requirements.txt` installs on 3.11 and later; results were produced and checked on Python 3.11 and 3.13 (outputs identical), and CI runs 3.11.

## What each stage writes
1. `code/01_get_data.py` (optional, network, about 1.5 GB): downloads the four sources into `data/raw/` and writes the Fribourg extracts `pv_fr`, `buildings_fr`, `roofs_fr`, `tariffs_fr` (and the September plant snapshot) to `data/processed/`. Its outputs are committed, so skip it for a reproduction: the registers change daily, and a new download gives newer data and different numbers. `python code/01_get_data.py <source names>` runs only the named sources (`plants`, `buildings`, `roofs`, `plants_2026_09`, `tariffs`).
2. `02_clean.ipynb`: extracts -> `buildings_clean` (residential population with roof aggregates) and `heating_clean`.
3. `03_features.ipynb`: -> `model_table` (pool buildings at both cut-offs: features and labels), `backtest_table` (pool at 2019-12-31), `heating_features`, and the pool-filter, register-lag and heating-leak tables.
4. `04_model.ipynb`: -> `predictions` (three baselines, LASSO, neural networks, heating sensitivity run), `ablation_scores` (LASSO refits on feature groups), `backtest_scores` (rankings fitted on the 2019 pool), `gp_cells` (Gaussian process on LASSO residuals), `segments` (PCA and k-means), LASSO cross-validation and summary files.
5. `05_figures.ipynb`: -> `metrics.csv` with bootstrap intervals, `ablation.csv`, the backtest metrics, all figures and tables, and `report.md` (a plain-language report of the last run, not paper text).

The executed notebook copies go to `/tmp/nb` (`--output-dir`), so the committed notebooks stay untouched.

## Runtime measurements
Measured on 2026-12-18 from a fresh clone, in a new Python 3.11.18 environment built from `requirements.txt`, with network access cut and the run pinned to a fixed number of CPU cores (a small cloud container, 15 GB memory, no GPU). Stages 02 to 05 on fresh kernels:

| Cores | Total | 02 | 03 | 04 | 05 |
|---|---|---|---|---|---|
| 1 | 10 min 55 s | 3 s | 4 s | 456 s | 192 s |
| 2 | 7 min 57 s | | | 352 s | 118 s |
| 4 | about 5.5 min | | | 266 s | 64 s |

On 2026-12-20 the author ran stages 02 to 05 on a MacBook Air (macOS, a new virtual environment from `requirements.txt`) in 6 minutes 17 seconds; every table, metric, report and data file was identical to the committed ones, only the figure PDFs differed in bytes.

`python code/run_all.py` runs the identical `nbconvert` commands one stage after the other, prints one progress line per stage and ends with a plain-language results card built from `figures/metrics.csv`, `backtest_metrics.csv` and `ablation.csv`. `--only 05` reruns the last stage, `--open` opens two key figures, `--no-color` forces plain text. Logs go to the temporary directory (`ada_fribourg_run/`).

The LASSO fits and bootstrap replicates run in parallel on all available cores (`N_JOBS` in `code/helpers.py`); results do not depend on the number of cores. CI (GitHub-hosted ubuntu runner, Python 3.11) runs install, lint, tests and stages 02 to 05 in about 5 minutes. Stage 01 takes about 15 seconds on top of the 1.5 GB download.

## What CI checks
- CI re-runs stages 02 to 05 and fails if the regenerated tables (`figures/*.tex`), `metrics.csv`, `lasso_cv.csv`, `segments_summary.csv`, `ablation.csv`, the backtest CSVs or `report.md` differ from the committed ones. PDFs and `gp_summary.csv` are not compared because they can differ in bytes between machines.
- Seeds are fixed and score ties are broken by building identifier. The neural network scores are stored at 4 decimals and the others at 6, so that small floating-point differences between machines do not change the ranking.
- Paper outputs are aggregated (rates by group, grid-cell maps, metrics); the building-level extracts are only in `data/processed/`.
