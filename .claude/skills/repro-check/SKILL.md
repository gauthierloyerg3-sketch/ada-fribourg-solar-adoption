---
name: repro-check
description: Reproduction check. Runs stages 02 to 05 on fresh kernels from the committed extracts, then pytest and ruff, times each stage, and reports which committed outputs changed. Use before the Nuvolos reproduction test, before recording, and before submission.
disable-model-invocation: true
---

# /repro-check

Drafted with an AI assistant (asked: package the manual reproduction run as one command), see docs/ai_log.md.

Proves acceptance-test steps 1 to 3 of SPEC.md on this machine. Read-only towards git: never commit, stash, restore or push.

## Steps

1. From the repository root, record the starting state: `git status --short` and `git rev-parse --short HEAD`. If any file under `figures/` or `data/processed/` is already modified, say so first, because the comparison in step 4 would mix it with this run.
2. Use `.venv/bin/python` if `.venv/` exists, else `python`. Report the Python version.
3. Run each stage in order on a fresh kernel, timing each one; stop at the first failure and show the last 20 lines of its error:
   `jupyter nbconvert --to notebook --execute --output-dir <scratch>/nb code/<stage>.ipynb`
   for `02_clean`, `03_features`, `04_model`, `05_figures`. `<scratch>` is the session scratchpad (or a temporary directory), never the repo: `--output-dir` keeps the committed notebooks clean. Do not run stage 01; its extracts are frozen (TASKS.md).
4. Compare outputs against `HEAD`:
   - `git diff --stat -- 'figures/*.tex' figures/metrics.csv figures/lasso_cv.csv figures/segments_summary.csv figures/report.md` must be empty (the CI check).
   - `git status --short -- data/processed figures` for everything else. PDFs and `gp_summary.csv` can differ in bytes between machines: list them, do not count them as failures.
5. Run `pytest -q` and `ruff check .`.

## Report (at most 10 lines)

- Commit, Python version, machine (`uname -sm`, CPU count).
- Table: stage, OK or FAILED, seconds; total against the 15-minute limit.
- pytest count passed or failed; ruff clean or not.
- Verdict: REPRODUCED if every stage ran, the CI-checked outputs are unchanged and tests pass; otherwise NOT REPRODUCED, with the first changed file and the test or stage that failed.
- Headline numbers from `figures/metrics.csv` (test split, label `y`): capture at 10% and ROC AUC for `random`, `roof_yield`, `nbr_share`, `lasso`.
- Leave regenerated files in the working tree for the author to inspect; say how to discard them (`git restore <path>`) but do not run it.
