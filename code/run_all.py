"""Run stages 02 to 05 in one command, with progress lines and a results card at the end.

Usage (from anywhere): `python code/run_all.py [--only 02,03,04,05] [--open] [--no-color]`.
Each stage runs the same `nbconvert --execute` command as the README loop, on a fresh kernel,
with the executed copies and the logs in the temporary directory. At the end it prints
`report.results_card` built from figures/metrics.csv, backtest_metrics.csv and ablation.csv.
Presentation only: no computation beyond what the notebooks do.

Drafted with an AI assistant, see docs/ai_log.md.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import report

ROOT = Path(__file__).resolve().parent.parent
STAGES = {
    "02": ("02_clean", "population + roof aggregates"),
    "03": ("03_features", "pool, features, labels"),
    "04": ("04_model", "baselines, LASSO, nets, GP"),
    "05": ("05_figures", "metrics, figures, report"),
}
KEY_FIGURES = ["figures/capture_curve.pdf", "figures/map_adoption.pdf"]


def stage_list(text):
    """Parse `--only` ("05" or "02,03"): stage keys in pipeline order; ValueError if unknown."""
    keys = [k.strip()[:2] for k in text.split(",") if k.strip()]
    bad = [k for k in keys if k not in STAGES]
    if bad or not keys:
        raise ValueError(f"unknown stage {bad or text!r}; choose from {', '.join(STAGES)}")
    return [k for k in STAGES if k in keys]


def build_parser():
    ap = argparse.ArgumentParser(description="Run stages 02 to 05 and print a results card.")
    ap.add_argument("--only", default=",".join(STAGES), help="comma-separated stages, e.g. 05")
    ap.add_argument("--open", action="store_true", help="open two key figures at the end")
    ap.add_argument("--no-color", action="store_true", help="plain text output")
    return ap


def open_files(paths):
    """Open files with the OS viewer; silent if there is none."""
    for p in paths:
        try:
            if sys.platform == "win32":
                os.startfile(p)  # noqa: S606
            else:
                tool = "open" if sys.platform == "darwin" else "xdg-open"
                subprocess.Popen([tool, p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        keys = stage_list(args.only)
    except ValueError as e:
        ap.error(str(e))
    os.chdir(ROOT)
    work = Path(tempfile.gettempdir()) / "ada_fribourg_run"
    work.mkdir(exist_ok=True)
    start = time.time()
    for i, key in enumerate(keys, 1):
        name, desc = STAGES[key]
        label = f"[{i}/{len(keys)}] {name:<12} {desc} "
        print(f"{label:.<62}", end=" ", flush=True)
        log = work / f"{name}.log"
        t0 = time.time()
        cmd = [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
               "--output-dir", str(work), f"code/{name}.ipynb"]  # fmt: skip
        with open(log, "w") as fh:
            code = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        if code:
            print("failed")
            print("".join(log.read_text().splitlines(keepends=True)[-30:]))
            print(f"Full log: {log}")
            return code
        print(f"done {time.time() - t0:4.0f} s")
    total = time.time() - start
    print(f"\nTotal {int(total // 60)} min {int(total % 60)} s")
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ and not args.no_color
    figs = Path("figures")
    card = report.results_card(
        pd.read_csv(figs / "metrics.csv"),
        pd.read_csv(figs / "backtest_metrics.csv"),
        pd.read_csv(figs / "ablation.csv"),
        color=color,
    )
    print("\n" + card)
    if args.open:
        open_files(KEY_FIGURES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
