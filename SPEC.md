# SPEC: PV adoption in Fribourg residential buildings (v1)

Status: approved 2026-11-13. Not checked against the course proposal, which is not part of this repository.

## Goal
Rank Fribourg residential buildings by their probability of a first photovoltaic (PV) installation within two years, using public data only, and report which building traits carry the ranking. Evaluation is out-of-time.

## Users
- **Reader / marker** (professor, TA): clones the repository, follows the README and regenerates every figure and table of the paper.
- **Author** (Gauthier Loyer): writes the paper and is responsible for the choices and the numbers.
- **AI assistance**: used to draft code, tests, documentation and, since the December 2026 guidelines, the paper text (reviewed by the author); declared in the paper appendix and logged in `docs/ai_log.md`.

## Definitions
- **Population**: buildings in the federal building register (GWR), canton FR, status existing (`GSTAT` 1004), category residential (`GKAT` 1020, 1030, 1040). 76,171 buildings.
- **Pool at cut-off T**: population, minus buildings with a PV start date <= T, minus new builds (`GBAUJ` >= 2020, or `GBAUP` 8023 with `GBAUJ` missing), minus buildings with under 20 m2 of suitable roof (class >= 3).
- **Label**: y = 1 if the building's first PV start date falls in the two years after T.
- **Train**: T = 2021-12-31, label window 2022-2023. **Test**: T = 2023-12-31, label window 2024-2025.
- **Robustness label**: same test pool and ranking, scored on 2024 only (2025 is not fully registered yet).

## v1 features (in build order)
1. Fribourg extracts of the four sources, committed as Parquet.
2. Building table with roof aggregates, neighbour PV share (100 m, 250 m, installations <= T only), tariff, and labels for both cut-offs.
3. Three baselines: rank by roof electricity yield; rank by neighbour PV share; rank by the train adoption rate of the building class x construction period cell (register lookup, smoothed, fixed pseudo-count 50).
4. L1-penalised logistic regression (class weights; penalty chosen by cross-validation grouped by municipality).
4a. Feature-group refits of the LASSO (descriptive): the same C refitted on subsets of five feature groups (type, period, roof, neighbours, tariff), with paired bootstrap gaps against the full LASSO.
4b. Second out-of-time backtest (fit 2020-21, score 2022-23): baselines, LASSO and feature-group refits.
5. Small neural network (scikit-learn MLP): do interactions add anything?
6. Gaussian process on LASSO residuals averaged per grid cell: leftover spatial structure?
7. PCA + k-means: building segments, descriptive only.
8. Heating sensitivity run: main model plus heating variables, reported as an upper bound contaminated by leakage.
9. Register-lag check: compare the September and November 2026 plant files.
10. Figures and tables for the paper; `paper/` holds the SIAM LaTeX source.

Metrics on the test pool: share of adopters captured in the top 5% and 10% of the ranking (versus random and the baselines), ROC AUC, average precision, with bootstrap intervals. A model that does not beat the baselines is a valid result.

Cut order if late: neural net, then k-means. Never the baselines or the out-of-time test.

## Out of scope
Non-residential buildings; other cantons; causal claims; predicting system size; socio-economic data; heating variables in the headline model; grid searches; GPU; per-building results in the paper (paper outputs are aggregated).

## Stack
| Choice | Why |
|---|---|
| Python, pandas, pyarrow | Course standard; Parquet keeps extracts small and typed |
| `sqlite3` (standard library) to read the roof GeoPackage | A GeoPackage is a SQLite file and the join is on EGID, so no GDAL install is needed |
| scipy `cKDTree` | Neighbour counts for ~76k points in seconds |
| scikit-learn for all models, including the MLP | One small CPU-only dependency; PyTorch only if the course requires it |
| matplotlib grid maps | Aggregated maps without a boundary dataset or geopandas |
| pytest, ruff, `nbconvert --execute`, GitHub Actions | Tests for `helpers.py`, lint, and a fresh-kernel run of notebooks 02-05 on every PR |

## Data model
Raw downloads go to `data/raw/` (git-ignored). Everything below is committed in `data/processed/`.

| File | One row per | Key | Written by |
|---|---|---|---|
| `pv_fr.parquet` | PV plant in FR | `xtf_id`, `egid` | 01 |
| `buildings_fr.parquet` | GWR building in FR | `egid` | 01 |
| `roofs_fr.parquet` | roof surface in FR, attributes only | `egid` | 01 |
| `tariffs_fr.parquet` | municipality x year (profile H4) | `bfs_nr`, `year` | 01 |
| `buildings_clean.parquet` | population building, with roof aggregates | `egid` | 02 |
| `heating_clean.parquet` | population building: heating codes and record date (sensitivity run only) | `egid` | 02 |
| `model_table.parquet` | pool building x cut-off: features, `y`, `y_2024` | `egid`, `cutoff` | 03 |
| `backtest_table.parquet` | pool building at cut-off 2019-12-31: features, `y` (label 2020-21), same columns as `model_table` | `egid` | 03 |
| `heating_features.parquet` | pool building x cut-off: `heat_source`, `heat_updated_after`, `heat_date_missing` (sensitivity run only) | `egid`, `cutoff` | 03 |
| `predictions.parquet` | pool building x model: score | `egid`, `cutoff`, `model` | 04 |
| `ablation_scores.parquet` | test pool building x LASSO refit on feature groups: score, number of features and non-zero coefficients | `egid`, `variant` | 04 |
| `backtest_scores.parquet` | 2021 pool building x ranking fitted on the 2019 pool (baselines, LASSO, feature-group refits): score | `egid`, `model` | 04 |
| `gp_cells.parquet` | split x grid cell with at least 10 pool buildings: calibrated residual mean, GP posterior | `split`, `cell_x`, `cell_y` | 04 |
| `segments.parquet` | pool building x cut-off: segment (PCA + k-means, descriptive), first two principal components | `egid`, `cutoff` | 04 |

## Interfaces
- Stages: `code/01_get_data.py` -> `02_clean.ipynb` -> `03_features.ipynb` -> `04_model.ipynb` -> `05_figures.ipynb`. Each reads only what the previous stage saved. Only 01 touches the network.
- `code/helpers.py`: `build_pool(buildings, pv, cutoff)`, `make_label(pool, pv, start, end)`, `neighbour_pv_share(xy, has_pv, radius)`, `capture_at_k(y, score, k)`, `grouped_cv(...)`.
- `code/report.py`: text and table formatting, `build_report(...)`, `feature_label`, `latex_escape`, `format_interval`, `thousands`.
- Outputs: `figures/*.pdf` and `figures/*.tex` (tables), plus `figures/metrics.csv`, `figures/ablation.csv` and `figures/report.md` (generated results report, plain language, aggregated).

## Verified on the files of 2026-11-13
- Plant register: `EGID` column present. FR PV: 22,360 plants, 99.1% with EGID, 99.8% of those found in GWR FR. 628 plants share a building.
- Residential holds 6,062 of 6,387 first installations in 2022-23 (95%) and 5,234 of 5,605 in 2024-25. Base rate before roof and new-build filters: 9.0% (train), 8.5% (test).
- Non-residential and special: 80,429 buildings, median footprint 26-30 m2, 323 first installations in 2022-23, heating and floors about 10% filled.
- Exact construction year (`GBAUJ`) is filled for 37% of residential buildings; period (`GBAUP`) for 97%.
- Heating leak: among residential buildings without PV at end-2021, 6.5% adopted in 2022-23 when the heating record was dated <= 2021, against 19.2% when it was dated 2022-23.
- Tariffs 2024, H4: 4 operators, 106 of 119 municipalities under one operator, 7 distinct prices.
- Roof file (2023 release, surfaces created October 2022): table `SOLKAT_CH_DACH`, upper-case columns (`GWR_EGID`, `FLAECHE`, `KLASSE`, `GSTRAHLUNG`, `STROMERTRAG`); 418,606 roof surfaces kept for Fribourg. 12.5% of residential buildings have no roof record.
- Pools after all filters: train 56,572 buildings with 4,847 adopters (8.6%); test 51,725 with 4,020 (7.8%); 2,668 adopters in 2024 alone.
- Baseline 1 (roof yield) ranks below random on the test: ROC AUC 0.48, capture at 10% of 7.3%. Adoption is an inverted U in yield: about 5% in the lowest decile and in the top two, about 9% in between. Adoption falls with the number of dwellings (8.6% for one, 3.9% for four or more) and differs by category (GKAT 1020: 8.5%, 1030: 4.6%, 1040: 4.2%).
- Sources: plants `data.geo.admin.ch/ch.bfe.elektrizitaetsproduktionsanlagen/csv/2056/ch.bfe.elektrizitaetsproduktionsanlagen.zip` (19 MB); GWR `public.madd.bfs.admin.ch/fr.zip` (43 MB); roofs `data.geo.admin.ch/ch.bfe.solarenergie-eignung-daecher/solarenergie-eignung-daecher/solarenergie-eignung-daecher_2056.gpkg.zip` (1.51 GB); tariffs by SPARQL at `lindas.admin.ch/query`, cube `energy.ld.admin.ch/elcom/electricityprice`.

## Risks
1. **Register lag.** FR PV starts: 3,719 in 2024, 2,063 in 2025. How much of the drop is late registration is unknown until feature 9 runs.
2. **Roof coverage.** The roof file is the 2023 release. 12.5% of residential buildings have no roof record and are dropped from the pool; they adopt less (5.0% against 8.6% at the train cut-off). The paper reports this as a limitation.
3. **Snapshot register.** Building attributes are today's values; demolished buildings are missing.
4. **Tariff and heating effects are not identified** (see verified facts). The paper must say so.
5. **Same buildings in train and test.** The test is out-of-time, not out-of-sample across buildings. Train is the 2022-23 boom, test is after it.
6. **GP size.** Hectare cells probably give far more than the ~3,000 points an exact GP handles on a small CPU; expect 500 m or 1 km cells.
7. **Unregistered systems.** The 50-building aerial-photo check is manual work by the author.
8. **Environment.** A Nuvolos run is no longer required (2026-12-19); fresh-clone runs on Python 3.11 take 11 minutes on one core. The opendata.swiss API returns 403 from the cloud sessions; tariffs come from LINDAS instead. Two GWR municipality numbers (2056, 2239) have no tariff row.
9. **Time.** Five weeks of part-time project work; first milestone (building table) is 22 November.

## Acceptance test (proves v1)
On a fresh clone, CPU only:
1. `pip install -r requirements.txt`, then `pytest` passes, including the leakage tests: no pool building has a PV start <= T, and the neighbour share ignores installations after T.
2. Notebooks 02 to 05 run in order on a fresh kernel from the committed extracts, with no network, in under 15 minutes.
3. `figures/metrics.csv` is regenerated and equals the committed file. It holds, for the 2024-25 test and the 2024-only row: capture at 5% and 10%, ROC AUC and average precision for random, the baselines, LASSO, the neural net, and the heating sensitivity run.
4. Every figure and table referenced in `paper/` exists in `figures/` and was rewritten by step 2.

First slice (Phase 2): baseline 1 (roof yield) through all five stages, ending in one row of `metrics.csv` and one figure.
