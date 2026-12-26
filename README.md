# Solar adoption in Fribourg buildings

Semester project for Advanced Data Analytics (HEC Lausanne, Master in Finance), autumn 2026, by Gauthier Loyer.

## What it does
Ranks the residential buildings of the canton of Fribourg by their probability of a first photovoltaic (PV) installation within two years, from public Swiss federal data only, and reports which building traits carry the ranking. Evaluation is out-of-time: fitted at cut-off 2021-12-31 (label 2022-2023), scored at cut-off 2023-12-31 (label 2024-2025), with a second backtest one wave earlier. The paper is `paper.pdf`; the design is in `SPEC.md` and each choice with its reason in `docs/decisions.md`.

Main result (`figures/metrics.csv`, 51,725 test buildings, 4,020 adopters): the top 10% of the LASSO ranking captures 19.5% of adopters (random 10%, roof yield 7.3%, neighbour PV share 13.1%), with ROC AUC 0.664. A lookup of past adoption by building class and construction period does almost as well (19.1%, AUC 0.647).

## Install
Python 3.11 or later (check with `python3 --version`; the `python3` built into macOS is 3.9, which fails: install 3.12, e.g. `brew install python@3.12`).
```
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run order
From the repository root. Each stage reads only what the previous one saved.
1. `python code/01_get_data.py`: optional (network, about 1.5 GB). Its outputs are committed in `data/processed/`; skip it to reproduce the paper, because the registers change daily.
2. Stages 02 to 05, each on a fresh kernel, no network:
```
for n in 02_clean 03_features 04_model 05_figures; do
  jupyter nbconvert --to notebook --execute --output-dir /tmp/nb code/$n.ipynb
done
```
One-command alternative with progress lines and a results summary at the end: `python code/run_all.py` (`--only 05` reruns the last stage, `--open` opens two key figures).

Data go to `data/processed/`, figures and tables to `figures/`. Checks: `pytest` and `ruff check .`. The paper source is in `paper/` (`latexmk -pdf main.tex`).

## Runtime and machine
Stages 02 to 05 from a fresh clone: 11 minutes on one CPU core, 8 minutes on two (Python 3.11, 15 GB memory, no GPU, no network); 6 minutes 17 seconds on the author's MacBook Air, with identical tables and metrics. Nothing beyond a standard CPU workspace is needed. Measurements and what CI checks: `docs/reproduce.md`.

## Data sources and licences
Swiss federal open data under the "Open use" terms: free use, with source attribution required for the first three (ElCom does not require it). Versions, URLs and citations: `docs/data_sources.md`.
1. SFOE register of electricity production plants (PV plants with building identifier).
2. FSO federal register of buildings and dwellings (GWR), canton Fribourg, public level.
3. SFOE roof solar suitability (sonnendach.ch).
4. ElCom electricity tariffs per municipality, read from LINDAS.

## AI use
Declared in the paper appendix; requests are logged in `docs/ai_log.md`.

## Recording
Watch online: https://youtu.be/wI0y3Ab-5Oc (10 min 49 s).
Same video in the repository: [`presentation.mp4`](presentation.mp4) (23 MB) at the root; download it from GitHub with "View raw".
