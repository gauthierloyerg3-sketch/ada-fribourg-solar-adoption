# Development log

Dated entries, newest first: what was done, what was found, and open items.

## 2026-12-26 (CLAUDE.md removed)
- Done: `CLAUDE.md` removed from the tree at the author's request (assistant instructions, not for the marker); references in TASKS.md and docs/reproduce.md updated. It stays in the git history.

## 2026-12-26 (recording link)
- Done: README links the YouTube copy of the recording next to `presentation.mp4`. `paper/README.md` removed (build notes for the author); the rebuild steps and the SIAM class note moved to `docs/reproduce.md`. `figures/README.md` kept: it is the marker's index of figures and tests check it.

## 2026-12-25 (merge into main)
- Done: SPEC AI line names the paper text; 2026-11-13 paper decision marked as replaced by 2026-12-18. Branch merged into `main` by PR after CI and reviewer PASS; fresh-clone check of `main`.
- Next: author's final edits, then the submission email with the `main` SHA.

## 2026-12-20 (recording)
- Done: author's recording committed as `presentation.mp4` (10 min 49 s, 23 MB, plain git, under GitHub's 50 MB warning); README links it.
- Next: author's paper review, rebuild `paper.pdf`; PR into `main` (24 Dec); submission email with the `main` SHA.

## 2026-12-20 (run script, results card)
- Done: `code/run_all.py` (stages 02-05 via nbconvert, progress lines, `--only`, `--open`, `--no-color`) and `report.results_card` (terminal summary from the committed metrics, backtest and ablation CSVs); tests added. Presentation only, no output changed.
- Next: use it in the recording.

## 2026-12-20 (official SIAM class, paper.pdf)
- Done: author supplied the Overleaf "Template for SIAM Journals"; `main.tex` uses `siamart171218.cls` (git-ignored, licence); PDF title and author set; `paper.pdf` built with the class and committed at the root.
- Found: the Overleaf class is byte-identical to the one used for the earlier layout previews. 17 pages: main text to p. 11, references p. 12, declaration p. 13, supplement after; no overfull lines, no undefined references.
- Next: author's paper review, then rebuild `paper.pdf`; PR into `main` (24 Dec); recording link; submission email.

## 2026-12-19 (course-guideline check, README)
- Done: repository checked against the course requirements and shipping guide. README cut to one page (what it does, install, run order, runtime and machine, data sources and licences, recording); run details, runtime table and CI checks moved to `docs/reproduce.md`. Figures checked: every axis labelled with units, every figure captioned in the paper. T24 and the descriptive table reviewed (PASS).
- Found: ElCom tariffs do not require attribution (the other three sources do); README says so. Repository is already public.
- Next: official SIAM class from the author, paper review, PR into `main`, `paper.pdf` at the root, recording link, submission email.

## 2026-12-19 (T24: code structure)
- Done: presentation code moved from `helpers.py` to the new `code/report.py` (`feature_label`, `latex_escape`, `format_interval`, `gap_verdict`, `spatial_verdict`, `hit_rate_and_lift`, `group_verdict`, `build_report` and its private helpers, `REPORT_*`, `SPATIAL_P_THRESHOLD`); one `report.thousands(value)` (number or formatted string) replaces the two local definitions in 05 and the `replace(",", "{,}")` calls in 03; tests split into `tests/test_report.py` (+2 for `thousands`, 132 in total); ruff `target-version` py311; docs and the test count in `paper/main.tex` updated.
- Found: pure refactor, stages 03 to 05 re-run on fresh kernels give byte-identical data and figure files. The 05 variable `report` (run text) was renamed `report_text` so it no longer shadows the module. Label tables (`MODEL_LABELS`, register code lists) stay in `helpers.py`.
- Next: T16 (final freeze).

## 2026-12-19 (descriptive-statistics table)
- Done: `figures/table_descriptive.tex` (05): mean, median, share missing of 12 numeric features on both pools, train means for adopters and non-adopters; Data set section of the paper cites it (Table tab:descriptive). Stage 05 only re-run; every other output byte-identical (PDFs restored).
- Found: adopters have fewer dwellings (1.49 against 2.25) and more neighbour PV within 250 m (13.2% against 10.9%); tariff 21.06 to 32.16 Rp./kWh between cut-offs; missing values: `ganzwhg` 0.3%, `garea` and `gastw` under 0.05%, the rest none; tariff filled with the canton median for 2.0% (train) and 1.5% (test). Missing-share columns dropped from the table (almost all zero) and stated in the caption instead.
- Open: none for this task.

## 2026-12-18 (T25: runtime)
- Done: `helpers.fit_lasso`, `lasso_cv` (one joblib task per C x fold), `fit_lasso_many`, `bootstrap_metrics` (replicates drawn once in the parent, reassembled in order), `N_JOBS = -1`; used for every LASSO CV, refit and heating fit in 04 and the three bootstrap loops in 05; joblib pinned. 41 non-PDF outputs byte-identical; pytest 130 passed; reviewer PASS.
- Found: 4 cores: 04 from 486 s to 266 s, 05 from 185 s to 64 s. Before T25, a fresh-clone run on 2 cores (Python 3.11, no network) took 12 min 55 s and reproduced every checked output.
- Timed fresh-clone runs after T25 (Python 3.11.18, no network, pinned cores): 1 core 10 min 55 s, 2 cores 7 min 57 s; every checked output reproduced. README and paper updated.
- Open: heating-renewal sensitivity run awaits the author's decision; Nuvolos run by the author.

## 2026-12-18 (paper pass 1: backtest, literature, disclosures, shorter supplement)
- Done: backtest in abstract, introduction, method, results (Table tab:backtest moved to the main text) and conclusion; five literature additions found by web search (Walch 2020, Baranzini et al. 2017, Barton-Henry et al. 2021, Dong et al. 2023, Martinez-Alcaraz et al. 2025), to be checked by the author; unsourced claims removed or sourced; lookup prototype and MLP stopping-rule change disclosed; label noise and fixed new-build year added to the limits; supplement shortened (full gap table and 44-row coefficient table left in figures/, two figures side by side).
- Found: SIAM layout (2017 class, scratch build) 16 pages: main text to page 10, references page 11, supplement 4 pages; no overfull lines.
- Open: descriptive-statistics table; runtime sentence after the simulated Nuvolos run; T24; official SIAM bundle from the author.

## 2026-12-18 (T23: second out-of-time backtest)
- Done: `helpers.cutoff_table` (the stage 03 loop body, now shared) builds the pool at 2019-12-31 (label 2020-21, `backtest_table.parquet`); 04 fits the baselines, the LASSO (same grid, grouped CV on the 2019 pool only, C = 0.00774, 30 of 51 non-zero) and the seven feature-group refits on it and scores the 2021 pool (`backtest_scores.parquet`, `backtest_cv.csv`); 05 writes `backtest_metrics.csv`, `backtest_gaps.csv`, `table_backtest.tex` (same cluster bootstrap). Every pre-existing output byte-identical. pytest 127 passed, ruff clean, reviewer PASS; metrics recounted from the saved scores.
- Found: fit pool 59,000 (base rate 4.1%), scored pool 56,572 (8.6%). LASSO capture at 10% 0.197, ROC AUC 0.677; register lookup 0.167 / 0.657; roof yield 0.062 / 0.470 (below random again). LASSO minus lookup: capture +0.030 [0.014, 0.044], ROC AUC +0.021 [0.015, 0.026], so the capture tie of the main test does not replicate; period is again the group that matters most (ROC AUC -0.032). The backtest adds about 3.3 min to stage 04.
- Open: paper text (backtest wording, literature, descriptive table, shorter supplement); T24 code structure; simulated Nuvolos run under way.

## 2026-12-18 (T22: quick fixes)
- Done: empty Description column removed from `table_segments.tex` (05, cell 12; segments named in the caption); 21 references checked online, two corrected (Platt: book year 2000, unverified page range dropped; Rode and Weber: claim limited to "highly localised"). Stage 05 re-run: `metrics.csv`, `report.md`, `ablation.csv` byte-identical; figure PDFs differed in bytes only and were restored.
- Found: nothing else to fix without changing numbers.
- Open: T23 second out-of-time backtest (approved); T16 freeze after the author's review.

## 2026-12-18 (T21: paper text)
- Done: full text of `paper/main.tex` (abstract, seven sections, references, declaration of tools), real captions for all floats; figures at their designed size (one-column 0.55, maps 0.8 of the text width), main-text floats `[!tbp]`; `ENFORCE_NO_PROSE = False`; README, SPEC, CLAUDE.md, paper README and test docstrings reworded to match; deadline moved to 2026-12-27.
- Found: article-class build is 19 pages: main text pages 1 to 11, references 11 to 12, appendix from page 12. Every number in the text was checked against `figures/` (metrics, gaps, ablation, GP summary, segments, tables) or recomputed from `model_table.parquet` (yield deciles, neighbour quintiles, mean neighbour share, tariff fill share). The segment table's description column is empty (written by 05); the caption names the segments instead.
- Open: author review of the text and of the 21 references; page count with the SIAM class; designed companion report (next task).

## 2026-12-10 (T20: paper float plan)
- Done: main text reduced to 7 floats, the other floats moved to the appendix section "Supplementary tables and figures" (`paper/main.tex`); new `figures/table_model_gaps_main.tex` (label `y`, four pairs, same cell strings as the full table); gap tables print readable model names; `gp_residual_map.pdf` and `map_adoption.pdf` redrawn 5.0 in wide at STYLE font sizes; top-25 LASSO table excused in `NOT_IN_PAPER`; one new test; `table_ablation.tex` without the feature column (two-level header, groups in notes under the table) so it prints at about 8 pt instead of 5 pt at text width. Stage 05 run twice: byte-identical, `metrics.csv` and `report.md` unchanged.
- Found: the feature-group table, scaled to the text width, printed at about 5 pt (fixed above). Article-class build is 12 pages (main-text floats pages 1 to 5, appendix pages 6 to 12), no `Float too large`, no `Overfull`; the full LASSO table needed `\scriptsize` to fit its page. Stage 05 takes about 3 minutes.
- Open: the author decides whether the appendix counts toward "about 10 pages"; `ENFORCE_NO_PROSE` is switched off by the author when writing; page count must be re-checked with the SIAM class.

## 2026-12-10 (T19: register lookup baseline and feature-group refits)
- Done: baseline 3 `register_lookup` (`helpers.register_lookup_scores`: train adoption rate of the `gklas` x `gbaup` cell, two-level smoothing, k = 50 fixed) in 04, `metrics.csv`, tables, capture curve and report; LASSO refits on five feature groups (`helpers.FEATURE_GROUPS`, `ABLATION_VARIANTS`, seven variants, same C, test scores in `ablation_scores.parquet`); 05 writes `ablation.csv` and `table_ablation.tex` with paired gaps on the existing bootstrap draws; report section "Which feature groups carry the ranking" and a conclusion rewritten for any number of baselines; `paper/main.tex` one float; CI diff covers `ablation.csv`. Tests: `pytest` 119 passed, `ruff check .` clean.
- Found: register lookup test capture at 10% 0.191 [0.176, 0.210], ROC AUC 0.647 [0.631, 0.661]; LASSO minus lookup 0.003 [-0.013, 0.023] (capture) and 0.017 [0.010, 0.024] (ROC AUC). Drop-one gaps in ROC AUC: period -0.032, type -0.015, neighbours -0.006, roof -0.001 (interval contains 0); register-only LASSO 0.655 / 0.188. Existing predictions, `gp_cells`, `segments`, `lasso_cv.csv` identical; `metrics.csv` and `.tex` tables only gained rows. Stages 02 to 05 on Python 3.11.18: 4, 4, 476, 173 s (10 min 57 s); a second run of 04 and 05 is byte-identical (PDFs included).
- Open: the lookup and refits were prototyped on the committed data before implementation (disclosed in decisions.md); two limitations recorded, not fixed (neighbours built after the cut-off; fixed new-build year).

## 2026-12-10 (submission cleanup, part d)
- Done: module docstrings for the four test files (what each guards and why), one-line docstrings on the tests that guard a methodological property (no PV <= T in the pool, neighbour share ignores installations after T, label window, train-only features, heating kept out of the main model, grouped CV and bootstrap, deterministic report), neutral wording for `ENFORCE_NO_PROSE`. Comments and docstrings only: AST of the four files equal to origin/main once docstrings are removed; `pytest` 102 passed, `ruff check .` clean.
- Found: no comment contradicted the code.
- Open: none for T18.

## 2026-12-10 (submission cleanup, part c)
- Done: markdown cells and comments of notebooks 02 to 05 rewritten (purpose, place in the pipeline, inputs and outputs, section headers, method notes); one markdown cell added in 04. Code cells unchanged (token streams equal to origin/main, outputs empty); stages 02 to 05 re-run on fresh kernels, no committed data or figure changed except PDF byte noise (restored); `pytest` and `ruff check .` pass.
- Found: input lists of 03 and the output lists of 04 and 05 were incomplete (tariffs, older plant snapshot, heating files, `report.md`) and one comma was missing; fixed in the text. The report template in `helpers.build_report` was reviewed and left unchanged (the generated `report.md` is already neutral).
- Open: part d (test comments).

## 2026-12-10 (submission cleanup, part b)
- Done: module docstring and section map in `code/helpers.py`, docstrings for every helper, extra context in `code/01_get_data.py` (inputs, outputs, frozen extracts). Comments and docstrings only: AST of both files equal to origin/main once docstrings are removed; `pytest` 102 passed, `ruff check .` clean.
- Found: `NOT_FEATURES` in `helpers.py` is defined but not used anywhere (documented as such, not removed).
- Open: part c (notebook markdown and report templates), part d (test comments).

## 2026-12-10 (Claude Code setup)
- Done: `.claude/hooks/protect_extracts.py` (PreToolUse on Bash and file edits) blocks stage 01 unless run with `plants_2026_09` or `tariffs` only, edits of `pv_fr`, `buildings_fr`, `roofs_fr`, and `rm`/`mv` on them; 28 tests in `tests/test_hooks.py`; `/repro-check` skill (stages 02 to 05, timings, CI-output diff, pytest, ruff). `pytest`: 102 passed. Only a real run of 01 (script as command, or first argument of python) is checked; cat, grep, git diff on it pass (reviewer finding).
- Found: hook verified live in a session (blocked `rm` on a frozen name) and under system Python 3.9. Repro run of 2026-12-10: 151 s, CI-checked outputs unchanged.
- Open: run `/repro-check` in the course workspace (Nuvolos) (week of 14 Dec).

## 2026-12-09 (reproducibility on Python 3.11)
- Done: pins re-chosen for Python 3.11 (numpy 2.4.6, scipy 1.17.1; one set, no markers), CI to 3.11, README install and runtime lines, TASKS and decisions updated. Fresh venvs on 3.11.18 and 3.13.18: install, `ruff check .`, `pytest` (74 passed) green.
- Found: stages 02 to 05 on fresh kernels change no committed file on either Python (not even PDFs). Timings 3.11: 02 3 s, 03 4 s, 04 285 s, 05 94 s (6 min 26 s); 3.13: 3, 4, 317, 84 s.
- Open: Nuvolos CPU not reported; reproduction test in Nuvolos (week of 14 Dec).

## 2026-11-15 (generated results report)
- Done: `helpers.build_report` (+ `gap_verdict`, `spatial_verdict`, `hit_rate_and_lift`), final section of 05 writes `figures/report.md` and displays it, tests (verdicts, section order, losing model, determinism, headline table equals `metrics.csv`), CI diff and `figures/README.md` index extended.
- Found: report is byte-identical on a second run; existing `.tex`, CSVs and `data/processed` unchanged. Headline: LASSO beats both baselines (capture at 10% 0.195, lift 1.95), nets add nothing detectable, no spatial structure on test (p 0.417); 1 of 14 verdicts differs on `y_2024` (`mlp` below LASSO on ROC AUC by 0.008).
- Open: check the report against the paper numbers once the text exists.

## 2026-11-14 (pinned requirements, README, data sources)
- Done: `requirements.txt` pinned with `==` (numpy 2.5.4, scipy 1.18.1, pandas 3.1.1, pyarrow 26.0.1, scikit-learn 1.9.1, matplotlib 3.11.2, nbconvert 7.17.2, ipykernel 7.4.0, pytest 9.2.0, ruff 0.17.5), test that every line is pinned; fresh venv (Python 3.13): install and `pytest` pass (65 tests); every pin has a Python 3.12 wheel. README rewritten (run order, runtime, machine, sources, reproducibility, AI use); `docs/data_sources.md` with URL, version, terms and citation per source.
- Found: terms read at the source: plants and roofs "Opendata BY: Open use. Must provide the source." (geocat.ch); GWR `license.pdf` inside `fr.zip` (free use, commercial allowed, source required); ElCom cube licence `Open-Use` (LINDAS). opendata.swiss returned 403, so its terms page is not read. Transitive dependencies are not pinned. Stages not re-run.
- Open: Nuvolos Python and CPU; timed run of stages 02 to 05 there (CI version and pins to be confirmed or changed accordingly).

## 2026-11-14 (paper skeleton)
- Done: `paper/main.tex` skeleton (course headings in order, 19 floats from `figures/`, placeholder captions, no prose), `paper/README.md`, `tests/test_paper.py` (paths exist, every listed output used, heading order, no-prose guard), CI diff on all `figures/*.tex` plus three CSVs, separate `paper` LaTeX job.
- Found: SIAM site returns 403 from the session; class not included, `main.tex` falls back to `article`. LaTeX not compiled locally.
- Open: the SIAM class file is to be placed in `paper/`; `ENFORCE_NO_PROSE` is set to False when the paper text is written.

## 2026-11-14 (paper figures and tables)
- Done: every paper table and figure written by code. 05: `table_metrics.tex` and `table_metrics_rank.tex` (capture at 5%/10%; ROC AUC and average precision, `value [low, high]`), same for the 2024-only label (`_2024`), `table_adoption_by_type.tex`, `adoption_by_yield.pdf`, `adoption_by_neighbour_share.pdf`, `map_adoption.pdf` (801 cells of 1 km with at least 10 buildings, test), `lasso_cv.pdf`, restyled `capture_curve.pdf`. 04 (coefficient cell only): `lasso_cv.csv`, readable labels in `table_lasso_coef.tex` (25 largest of 44) and `table_lasso_coef_full.tex`. `helpers.MODEL_LABELS`, `feature_label`, `format_interval`, `latex_escape` with tests; `figures/README.md` index with a test that it matches the folder. No number moved: `metrics.csv`, predictions, GP and segment files identical; 04 about 3.5 min, 05 about 80 s; second run of 05 gives byte-identical files.
- Found: yield inverted U on both pools (deciles 1 and 9-10 about 5-6%, 8.6-10% between). Adoption rises with the neighbour share quintile (test 3.8% to 11.1%). 4 or more dwellings: 2.9% train, 3.9% test; category 1030/1040 about 4%. Largest LASSO term: three or more dwellings (gklas 1122), -0.388.

## 2026-11-14 (segments)
- Done: descriptive segments (10 standardised traits, PCA, k-means) fitted on train, applied to test; `segments.parquet`, `segments_summary.csv` (04), `table_segments.tex`, `pca_segments.pdf` (05); test `test_segments_have_the_keys_of_model_table`. No existing output changed; 04 about 3.5 min, 05 about 80 s; two runs of 04 give identical segment files.
- Found: silhouette 0.173 / 0.200 / 0.194 / 0.174 (k = 3 to 6), k = 4 chosen, weak structure (under 0.25). Stability ARI 0.997. Test adoption: segment 2 (small suitable-roof houses, high suitable share) 10.0%, segment 4 (apartment blocks, 5.6 dwellings) 3.6%, segment 1 7.8%, segment 3 (large old buildings, many mixed categories) 5.8%. Segment 4 is nearly the 4+ dwellings bin (95%), so it largely relabels one variable.


## 2026-11-13 (Gaussian process on residuals)
- Done: GP on LASSO residuals per 500 m cell. Platt scaling on train (slope 1.028, intercept -2.367; mean `p_cal` 0.086 train, 0.094 test against rates 0.086 and 0.078), cells with at least 10 buildings (1,234 test, 1,280 train; 7,161 and 7,217 buildings dropped), `ConstantKernel * RBF + WhiteKernel` with known per-cell sampling variance, null model, neighbour-correlation permutation check. `helpers.grid_cell` with test; `gp_cells.parquet`, `gp_summary.csv` (04), `gp_residual_map.pdf` (05). Existing scores, metrics and tables unchanged; GP fit about 25 s, 04 about 2.8 min.
- Found: nothing detectable on the test split: log ML gain over the null 0.5, signal sd 0.002 with the length scale at the 50 km bound, white noise at its lower bound, neighbour correlation 0.009 (permutation p 0.42). In-sample (train) there is a small cell-level signal: gain 14.4 log units, signal sd 0.023, length scale 0.53 km (about one cell, so not a smooth surface), neighbour correlation 0.149 (p 0.001). Test mean residual -0.018 is the base-rate shift.

## 2026-11-13 (small neural networks)
- Done: `mlp` (16) and `mlp_wide` (32, 16) in 04 on the `lasso` feature matrix, unweighted, scores at 4 decimals; 05 adds both to `metrics.csv` and the gap table, `mlp` to the capture curve. Stopping rule: 60 epochs on 80% of the train municipalities, best validation ROC AUC epoch, refit on the whole train split (best epoch 18 and 9). The first version used scikit-learn's accuracy-based `early_stopping` (stopped after 12 iterations, under-fitted, in-sample AUC 0.609 and 0.654) and was replaced on train-side evidence. Existing rows, scores and tables unchanged.
- Found: the networks match the LASSO within noise. Test y: capture_10 0.194 (`mlp`), 0.192 (`mlp_wide`) against 0.195 (`lasso`); ROC AUC 0.661, 0.661 against 0.664; gaps to `lasso` (ROC AUC) -0.003 [-0.009, 0.001] and -0.004 [-0.009, 0.001]. In-sample AUC 0.701 and 0.709 against 0.682, so they fit train slightly better without generalising better. Fits identical across processes.

## 2026-11-13 (heating sensitivity run)
- Done: `lasso_heat_source` and `lasso_heat_date` (same pipeline and C = 0.1 as `lasso`, no second CV) in 04; heating travels in `heating_clean.parquet` (02) and `heating_features.parquet` (03) and enters only through `helpers.fit_features(..., extra=...)`, the main path still refuses it; `heat_source_group` helper; `figures/table_heating_leak.tex` (03); gap rows in `table_model_gaps.tex`; tests. Main files, `lasso` scores and old metrics rows unchanged.
- Found: leak is large: adoption 15.3% (train) and 13.1% (test) when the heating record is dated after the cut-off, 6.1% and 7.1% otherwise. Test y: ROC AUC 0.664 (lasso), 0.720 (`lasso_heat_source`), 0.720 (`lasso_heat_date`); capture_10 0.195, 0.245, 0.253. `heat_source` alone carries the gain (heat pump 17.8% and undetermined 13.6% adoption in the train pool, oil 3.5%), the date flag adds little on top. 04 about 130 s, 02 to 05 about 3.5 min.

## 2026-11-13 (bootstrap intervals)
- Done: `helpers.cluster_bootstrap_indices` (whole municipalities drawn with replacement, `default_rng`) with tests; 05 adds `<metric>_lo` / `<metric>_hi` (2.5th and 97.5th percentiles, B = 200, seed 0, same draws for all models) on test rows, and `figures/table_model_gaps.tex` with paired gaps (capture_10, ROC AUC) for lasso vs nbr_share, lasso vs roof_yield, nbr_share vs roof_yield. Old metrics.csv columns are byte-identical.
- Found: 119 municipalities in the test pool; replicate size 41,252 to 65,929 rows. Test y, lasso capture_10 0.195 [0.179, 0.214] and ROC AUC 0.664 [0.648, 0.678]. Paired gap lasso minus nbr_share: capture_10 0.064 [0.048, 0.079], ROC AUC 0.066 [0.054, 0.079], so the LASSO beats both baselines by more than the sampling noise on the test pool. Municipality clustering widens the lasso capture_10 interval to 0.035 against 0.020 for a plain building bootstrap. 05 takes about 40 s; two runs give identical files.

## 2026-11-13 (LASSO)
- Done: `helpers.fit_features`, `apply_features` (51 standardised columns, heating columns raise) and `grouped_cv` (GroupKFold on `ggdenr`) with tests; `lasso` model in 04 (L1 logistic, `balanced`, grouped 5-fold CV over 10 C on a log grid, refit on train); `figures/table_lasso_coef.tex`; `lasso` rows in `metrics.csv`; capture curve with three models.
- Found: chosen C = 0.1 (top of the grid, on a plateau: mean CV AUC 0.6777, SE 0.0024), 44 of 51 coefficients non-zero; one-SE C = 0.0046 gives 31. Test y: capture_10 0.195 (nbr_share 0.131, random 0.10), ROC AUC 0.664, AP 0.129; test y_2024: capture_10 0.210, AUC 0.675; train (in-sample) AUC 0.682. 04 takes about 100 s (CV fit about 100 s), 02 to 05 about 115 s; two runs give identical files. Scores are not calibrated (mean 0.48 on test against 0.078 observed).

## 2026-11-13 (baseline 2)
- Done: `nbr_share` model (score = `nbr_pv_share_250`) in 04, which now builds one frame per model and writes one sorted `predictions.parquet` (scores float64, 6 decimals); 05 sorts by (split, model, egid) before scoring so ties are broken deterministically.
- Found: test y capture_10 0.131 (random 0.10, roof_yield 0.073), ROC AUC 0.598, AP 0.099; test y_2024 capture_10 0.133, AUC 0.607; train AUC 0.591. Rounding to 6 decimals left the `roof_yield` rows unchanged. 3,621 distinct scores on test (8% of buildings at 0), but reversing the tie order leaves capture_10 unchanged (0.130846 / 0.133058).

## 2026-11-13 (final building table)
- Done: `tariff_total`, `tariff_filled`, `tariff_dev` (year T+1 H4 price minus canton median of that year) and id columns `ggdenr`, `gkode`, `gkodn` in `model_table.parquet`; `helpers.pool_status` (reason per building, `build_pool` now uses it); `figures/table_pool_filters.tex`; tests.
- Found: pool sizes 56,572 / 51,725, earlier columns and metrics.csv unchanged; filter table matches the baseline-1 numbers (new builds adopt 21.7% train and 27.9% test, no roof 5.0% / 5.4%, small roof 4.4% / 3.7%). 3 municipalities filled in train (1,136 pool buildings), 2 in test (784); 88% of pool buildings sit at the canton median (tariff_dev 0), so the tariff effect rests on about 12% of buildings in 6 to 7 price groups.

## 2026-11-13 (neighbour PV share)
- Done: `helpers.neighbour_pv_share` (cKDTree, count and share, self excluded) and `helpers.has_pv_by` (shared `<= T` rule); `nbr_n_100`, `nbr_pv_share_100`, `nbr_n_250`, `nbr_pv_share_250` in `model_table.parquet` (population buildings as neighbours, PV dated <= T); unit tests and a brute-force data test on 100 sampled pool buildings per cut-off.
- Found: pool sizes and all earlier columns unchanged; metrics.csv identical; stage 03 runs in about 3 s. Mean share at 250 m 0.111 (train) and 0.186 (test); 1% of pool buildings have no neighbour within 250 m, 4.4 to 4.5% within 100 m. Adoption rises from 4.6% (lowest share quintile) to 11.7% (highest) in train.

## 2026-11-13 (tariff extract)
- Done: `01_get_data.py tariffs` (SPARQL POST to LINDAS, H4 standard, 2020-2025, raw CSV in data/raw); `tariffs_fr.parquet` (697 rows, one per `bfs_nr` x `year`, mean over operators, `n_operators`); `sources.json` tariff entry (query hash); 3 tests in test_data.py.
- Found: 2024 has 119 rows, 117 municipalities, 4 operators, 7 distinct totals, median 32.402 Rp/kWh (as expected). GWR numbers 2056 and 2239 have no tariff row in 2024; 2022 also lacks 2138 (Jaun). 1,141 population buildings (2024) and 1,464 (2022) have no tariff. The cube holds 2027 tariffs today, so the year T+1 tariff is known at the end of year T.

## 2026-11-13 (September plant snapshot)
- Done: `01_get_data.py` takes source names (default all) and ran only `plants_2026_09`; `pv_fr_2026_09.parquet` (22,082 FR PV plants) and its `sources.json` entry; register-lag table in `03_features.ipynb` -> `figures/table_register_lag.tex`.
- Found: the older file is the register as of 2026-09-14 (zip entries), published 2026-09-16; its latest start date is 2026-07-24. First installations on population buildings, September vs November file: 2022 2,339 vs 2,340; 2023 3,714 vs 3,722; 2024 3,385 vs 3,395; 2025 1,793 vs 1,839 (+46, +2.5%). Overall FR PV starts in 2025: 2,011 vs 2,063 (the documented figure).
- Found (lag by start quarter, all FR PV plants): the November file adds 1 to 2% to each of 2025 Q1 to Q3, 6% to 2025 Q4, 15% to 2026 Q1 and 50% to 2026 Q2, against 0.1 to 0.5% for 2024 quarters. Registration is mostly complete about three quarters after start-up, so most of the 2025 drop is real and the undercount sits in 2025 Q4.

## 2026-11-13 (development plan)
- Done: development plan `TASKS.md` (16 sequential tasks); SPEC.md brought up to date; phase gates removed.
- Found: nothing new.

## 2026-11-13 (walking skeleton)
- Done: baseline 1 (rank by roof electricity yield) through all five stages; helpers `first_pv_date`, `build_pool`, `make_label`; tests on the helpers and on the committed data; CI runs notebooks 02 to 05 and diffs `figures/metrics.csv`.
- Found: roof file columns are upper case (`GWR_EGID`, `KLASSE`, `FLAECHE`, `STROMERTRAG`); 12.5% of the 76,171 residential buildings have no roof record. Roof yield does not beat random on the test (ROC AUC 0.48, capture at 5% of 3.6%): adoption peaks in the middle of the yield range and falls for the largest roofs.
- Found (filters, train cut-off): of 67,482 at-risk buildings, 4,049 new builds are dropped (21.7% adopt), 5,567 without a roof record (5.0% adopt) and 1,294 with a small roof (4.4% adopt); the 56,572 kept adopt at 8.6%.
- Open: stage 01 needs Python 3.11 or later (`datetime.UTC`); check against Nuvolos.

## 2026-11-13
- Done: spec interview and SPEC.md; data sources checked (the plant register has EGID); repo setup files.
- Found: register lag in 2025; heating-date leakage; tariffs nearly constant. See docs/decisions.md.
- Open: `docs/proposal.md` not in the repo; `.claude/` to be confirmed with the TA; Nuvolos Python version not verified.
