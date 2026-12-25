"""Unit tests for code/report.py: label, number and LaTeX formatting and the results report.

Synthetic frames only (no committed data needed). The report text must take every number from
its inputs, follow the fixed verdict rules and be deterministic.

Drafted with an AI assistant, see docs/ai_log.md.
"""

from pathlib import Path

import helpers
import numpy as np
import pandas as pd
import pytest
from report import (
    build_report,
    feature_label,
    format_interval,
    gap_verdict,
    hit_rate_and_lift,
    latex_escape,
    results_card,
    spatial_verdict,
    thousands,
)


def test_thousands_number_and_formatted_string():
    assert thousands(56572) == "56{,}572"
    assert thousands(999) == "999"
    assert thousands(1234567) == "1{,}234{,}567"
    assert thousands(np.int64(4847)) == "4{,}847"
    assert thousands(51725.0) == "51{,}725"
    assert thousands(len(range(1000))) == "1{,}000"


def test_thousands_formatted_string_and_whole_row():
    assert thousands("56,572") == "56{,}572"
    assert thousands("12") == "12"
    assert thousands("1,234 & 5.6 & 12,345,678") == "1{,}234 & 5.6 & 12{,}345{,}678"
    # a number and its formatted string give the same text
    assert thousands(56572) == thousands(f"{56572:,}")


def test_feature_label_names_levels_from_the_register_code_lists():
    assert feature_label("gklas_1122") == "Three or more dwellings (gklas 1122)"
    assert feature_label("gkat_1040") == "Partly residential (gkat 1040)"
    assert feature_label("gbaup_8011") == "Built before 1919 (gbaup 8011)"
    assert feature_label("gbaup_8012") == "Built 1919 to 1945 (gbaup 8012)"
    assert feature_label("yield_d3") == "Roof yield, train decile 3"
    assert feature_label("best_class_5") == "Best roof class 5"
    assert feature_label("heat_source_heat_pump") == "Heating source: heat pump"
    assert feature_label("tariff_dev") == "Tariff minus canton median"
    # Unknown names come back unchanged, so a missing label is visible
    assert feature_label("gbaup_9999") == "gbaup_9999"


def test_format_interval_and_latex_escape():
    assert format_interval(0.19453, 0.17922, 0.2142) == "0.195 [0.179, 0.214]"
    assert format_interval(0.05) == "0.050"
    assert format_interval(0.5, np.nan, np.nan) == "0.500"
    assert latex_escape("a_b & 5%") == "a\\_b \\& 5\\%"


# --- Results report: build_report on synthetic metric, gap, GP, segment and CV frames ---

REPORT_HEADINGS = [
    "## What was run",
    "## Headline results",
    "## How to read the metrics",
    "## What the numbers say",
    "## Robustness, 2024 only",
    "## Heating sensitivity",
    "## Spatial structure left (Gaussian process)",
    "## Segments",
    "## LASSO penalty",
    "## Limits",
    "## Conclusion",
    "## Where things are",
]


def _metric_rows():
    n, pos = 1000, 100
    auc = {"random": 0.5, "roof_yield": 0.45, "nbr_share": 0.6, "lasso": 0.7, "mlp": 0.7}
    rows = []
    for split, label in [("train", "y"), ("test", "y"), ("test", "y_2024")]:
        for model, a in auc.items():
            row = {
                "model": model, "split": split, "label": label, "n": n, "positives": pos,
                "base_rate": 0.1, "capture_5": 0.05 + (a - 0.5) / 2, "capture_10": 0.1 + (a - 0.5),
                "roc_auc": a, "avg_precision": 0.1 + (a - 0.5) / 2,
            }  # fmt: skip
            for m in ["capture_5", "capture_10", "roc_auc", "avg_precision"]:
                known = split == "test" and model != "random"
                row[f"{m}_lo"] = row[m] - 0.02 if known else np.nan
                row[f"{m}_hi"] = row[m] + 0.02 if known else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def _gap_frame(lasso_vs_nbr=(0.1, 0.05, 0.15), mlp_vs_lasso=(0.0, -0.01, 0.01)):
    rows = []
    for label in ["y", "y_2024"]:
        for pair, (point, lo, hi) in {
            "lasso minus nbr_share": lasso_vs_nbr,
            "lasso minus roof_yield": (0.2, 0.15, 0.25),
            "nbr_share minus roof_yield": (0.1, 0.05, 0.15),
            "mlp minus lasso": mlp_vs_lasso,
        }.items():
            for metric in ["capture_10", "roc_auc"]:
                row = {"label": label, "pair": pair, "metric": metric}
                rows.append(row | {"point": point, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def _report(gaps=None, p_test=0.4, ablation=None):
    gp = pd.DataFrame(
        {
            "split": ["test", "train"], "cell_size_m": [500, 500], "cells_kept": [10, 12],
            "log_ml_diff": [0.5, 9.0], "neighbour_corr": [0.01, 0.2],
            "neighbour_corr_p": [p_test, 0.001],
        }
    )  # fmt: skip
    seg = pd.DataFrame(
        {
            "segment": [1, 2], "train_n": [600, 400], "train_rate": [0.12, 0.05],
            "test_n": [550, 450], "test_rate": [0.11, 0.06],
        }
    )  # fmt: skip
    cv = pd.DataFrame(
        {"C": [0.01, 0.1, 1.0], "mean_auc": [0.66, 0.68, 0.67], "se_auc": [0.01] * 3}
    )  # fmt: skip
    return build_report(
        _metric_rows(), _gap_frame() if gaps is None else gaps, gp, seg, cv, n_boot=50, seed=3,
        ablation=ablation,
    )  # fmt: skip


def test_gap_verdict_three_cases():
    """A model beats another only if the whole bootstrap interval of the gap is above 0."""
    assert gap_verdict(0.01, 0.05) == "beats"
    assert gap_verdict(-0.05, -0.01) == "is below"
    assert gap_verdict(-0.01, 0.05) == "no detectable difference"
    assert gap_verdict(0.0, 0.05) == "no detectable difference"  # boundary is not a win


def test_spatial_verdict_threshold():
    assert spatial_verdict(0.05) == "no detectable spatial structure"
    assert spatial_verdict(0.049) == "detectable"


def test_hit_rate_and_lift():
    hit, lift = hit_rate_and_lift(0.2, 100, 1000, 0.1)
    assert hit == pytest.approx(0.2) and lift == pytest.approx(2.0)


def test_report_has_headings_in_order_and_takes_numbers_from_inputs():
    text = _report()
    positions = [text.index(h) for h in REPORT_HEADINGS]
    assert positions == sorted(positions)
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert "1,000 buildings" in text and "B = 50, seed 3" in text
    assert "Chosen C = 0.1 " in text and "inside the grid" in text
    assert "\u2014" not in text  # no em dash


def _conclusion_of(text):
    return text.split("## Conclusion")[1]


def test_report_conclusion_depends_on_the_verdicts():
    beats = _conclusion_of(_report())
    flat = _conclusion_of(_report(gaps=_gap_frame(lasso_vs_nbr=(0.01, -0.03, 0.05))))
    assert "beats Roof yield and Neighbour PV share on capture at 10% and ROC AUC" in beats
    assert "no detectable" not in beats.split("\n")[2]  # first item
    assert "beats Roof yield on capture at 10% and ROC AUC" in flat
    assert (
        "shows no detectable difference from Neighbour PV share on capture at 10% and ROC AUC"
        in flat
    )
    assert beats != flat


def test_report_says_when_a_model_loses_and_when_it_beats_nothing():
    lose = _report(gaps=_gap_frame(mlp_vs_lasso=(-0.05, -0.08, -0.02)))
    assert "Neural net (16) is below LASSO" in lose
    assert "extra capacity costs ranking quality" in lose
    losing = _gap_frame(lasso_vs_nbr=(-0.1, -0.15, -0.05))
    losing.loc[losing["pair"] == "lasso minus roof_yield", ["point", "lo", "hi"]] = (
        -0.1,
        -0.15,
        -0.05,
    )
    first = _conclusion_of(_report(gaps=losing)).split("\n")[2]
    assert "is below Roof yield and Neighbour PV share on capture at 10% and ROC AUC" in first
    assert "beats" not in first


def _three_baseline_gaps(lookup_capture, lookup_auc, lasso_vs_roof=(0.2, 0.15, 0.25)):
    gaps = _gap_frame()
    gaps.loc[gaps["pair"] == "lasso minus roof_yield", ["point", "lo", "hi"]] = lasso_vs_roof
    extra = []
    for label in ["y", "y_2024"]:
        for metric, (point, lo, hi) in [("capture_10", lookup_capture), ("roc_auc", lookup_auc)]:
            extra.append(
                {"label": label, "pair": "lasso minus register_lookup", "metric": metric,
                 "point": point, "lo": lo, "hi": hi}
            )  # fmt: skip
    return pd.concat([gaps, pd.DataFrame(extra)], ignore_index=True)


def test_report_conclusion_with_three_baselines_and_mixed_verdicts():
    """Baselines with one verdict on the same metrics are grouped; a split one is spelled out."""
    gaps = _three_baseline_gaps((0.003, -0.02, 0.02), (0.017, 0.01, 0.024))
    first = _conclusion_of(_report(gaps=gaps)).split("\n")[2]
    assert first == (
        "- Against the baselines, the LASSO beats Roof yield and Neighbour PV share on capture "
        "at 10% and ROC AUC; beats Register lookup on ROC AUC; shows no detectable difference "
        "from Register lookup on capture at 10% (paired 95% intervals)."
    )
    # A baseline the LASSO is below on one metric
    gaps = _three_baseline_gaps((-0.05, -0.08, -0.02), (0.017, 0.01, 0.024))
    first = _conclusion_of(_report(gaps=gaps)).split("\n")[2]
    assert "is below Register lookup on capture at 10%" in first
    assert "beats Roof yield and Neighbour PV share on capture at 10% and ROC AUC" in first


def test_report_conclusion_makes_no_claim_without_gap_rows():
    """Only the gap rows present are used: no empty clause, no baseline without a row."""
    gaps = _gap_frame()
    only_roof_auc = gaps[(gaps["pair"] == "lasso minus roof_yield") & (gaps["metric"] == "roc_auc")]
    text = _conclusion_of(_report(gaps=only_roof_auc))
    first = text.split("\n")[2]
    assert first == (
        "- Against the baselines, the LASSO beats Roof yield on ROC AUC (paired 95% intervals)."
    )
    assert "Neighbour" not in first and "Register" not in first
    # No baseline row at all: no sentence on the baselines (and no leftover fragment)
    none = _gap_frame().query("pair == 'mlp minus lasso'")
    text = _conclusion_of(_report(gaps=none))
    assert "Against the baselines" not in text
    assert text.strip().startswith("- In the top 10% of the LASSO ranking")


def _ablation_frame(drop_gaps=None, with_gaps=True):
    """Ablation rows (label y) as in figures/ablation.csv; `drop_gaps` maps minus_* to
    (ROC AUC gap, lo, hi)."""
    drop_gaps = drop_gaps or {
        "minus_period": (-0.032, -0.038, -0.026),
        "minus_type": (-0.015, -0.019, -0.011),
        "minus_roof": (-0.001, -0.003, 0.001),
        "minus_neighbours": (0.004, 0.001, 0.007),
    }
    rows = []
    for variant in ["lasso", "register_lookup", *helpers.ABLATION_VARIANTS]:
        gap = drop_gaps.get(variant, (-0.01, -0.02, 0.0)) if variant != "lasso" else None
        row = {
            "variant": variant, "label": "y", "groups": "type+period", "n_features": 10,
            "roc_auc": 0.65, "capture_10": 0.19,
        }  # fmt: skip
        for metric, scale in [("roc_auc", 1.0), ("capture_10", 2.0)]:
            for suffix, i in [("", 0), ("_lo", 1), ("_hi", 2)]:
                row[f"gap_{metric}{suffix}"] = (
                    np.nan if gap is None or not with_gaps else gap[i] * scale
                )
        rows.append(row)
    return pd.DataFrame(rows)


def test_report_ablation_section_present_or_absent():
    plain = _report()
    assert "## Which feature groups carry the ranking" not in plain
    text = _report(ablation=_ablation_frame())
    heading = "## Which feature groups carry the ranking"
    assert text.index("## What the numbers say") < text.index(heading) < text.index("## Robustness")
    section = text.split(heading)[1].split("## Robustness")[0]
    assert "| Minus period | type+period".replace("+", ", ") in section
    # One bullet per drop-one variant, with the verdict from the interval
    bullets = [x for x in section.splitlines() if x.startswith("- Without ")]
    assert len(bullets) == 4
    assert "the group adds to the ranking" in bullets[0]
    assert "no detectable contribution" in bullets[2]
    assert "removing it improves the ranking" in bullets[3]
    # Sections without an ablation frame are the same as before
    assert text.count("## ") == plain.count("## ") + 1


def test_report_ablation_sentence_in_the_conclusion():
    text = _conclusion_of(_report(ablation=_ablation_frame()))
    sentence = next(x for x in text.splitlines() if x.startswith("- Among the feature groups"))
    assert sentence == (
        "- Among the feature groups refitted, removing the period group lowers ROC AUC most "
        "(gap -0.032 [-0.038, -0.026]); the roof group shows no detectable contribution; "
        "removing the neighbours group improves it."
    )
    # Several groups without a detectable contribution: plural agreement
    flat = _ablation_frame(
        {"minus_period": (-0.03, -0.04, -0.02), "minus_roof": (0.0, -0.01, 0.01),
         "minus_type": (-0.001, -0.01, 0.01), "minus_neighbours": (0.0, -0.01, 0.01)}
    )  # fmt: skip
    text = _conclusion_of(_report(ablation=flat))
    assert "the type, roof and neighbours groups show no detectable contribution" in text
    # No removal lowers ROC AUC: said so, nothing else claimed
    up = _ablation_frame(
        {v: (0.01, 0.005, 0.015) for v in helpers.ABLATION_VARIANTS if v[0] == "m"}
    )
    text = _conclusion_of(_report(ablation=up))
    assert "no removal lowers ROC AUC; removing the period, type, roof and neighbours" in text


def test_report_ablation_missing_gap_rows_do_not_garble_the_text():
    text = _report(ablation=_ablation_frame(with_gaps=False))
    assert "nan" not in text.lower().replace("financial", "")
    assert "- Among the feature groups" not in text
    assert "- Without " not in text
    section = text.split("## Which feature groups carry the ranking")[1].split("## Robustness")[0]
    assert "| Minus roof |" in section and "| - | - |" in section
    # One drop-one variant with gaps, the others without: only that one is described
    part = _ablation_frame({"minus_roof": (-0.01, -0.02, -0.005)})
    part.loc[part["variant"].isin(["minus_period", "minus_type", "minus_neighbours"]),
             [c for c in part.columns if c.startswith("gap_")]] = np.nan  # fmt: skip
    text = _report(ablation=part)
    assert text.count("- Without ") == 1 and "- Without roof:" in text
    assert "removing the roof group lowers ROC AUC most" in text


def test_report_spatial_verdict_and_roof_yield_below_random():
    assert "No detectable spatial structure" in _report(p_test=0.4).split("## Conclusion")[1]
    assert "Spatial structure is detectable" in _report(p_test=0.01).split("## Conclusion")[1]
    assert "roof-yield baseline is below random" in _report()


def test_report_is_deterministic():
    """The report depends only on its inputs and seed, so a re-run reproduces it byte for byte."""
    assert _report() == _report()


FIGS = Path(__file__).resolve().parent.parent / "figures"


def _card_inputs():
    return (
        pd.read_csv(FIGS / "metrics.csv"),
        pd.read_csv(FIGS / "backtest_metrics.csv"),
        pd.read_csv(FIGS / "ablation.csv"),
    )


def test_results_card_plain_text_has_the_committed_numbers():
    metrics, bt, ab = _card_inputs()
    raw = results_card(metrics, bt, ab, color=False)
    card = " ".join(raw.split())  # bullets wrap at 78 characters: compare on joined text
    main = metrics[(metrics["split"] == "test") & (metrics["label"] == "y")].set_index("model")
    bt = bt.set_index("model")
    assert "\x1b" not in raw
    assert f"{main.loc['lasso', 'capture_10']:.1%}" in card
    assert f"{int(main.loc['lasso', 'positives']):,}" in card
    assert f"LASSO {bt.loc['lasso', 'capture_10']:.1%}" in card
    assert f"register lookup {bt.loc['register_lookup', 'capture_10']:.1%}" in card
    worst = ab[ab["variant"].str.startswith("minus_") & (ab["label"] == "y")]
    worst = worst.loc[worst["gap_roc_auc"].idxmin()]
    assert f"({worst['gap_roc_auc']:+.3f} ROC AUC)" in card
    assert "worse than random" in card


def test_results_card_color_adds_escape_codes():
    assert "\x1b" in results_card(*_card_inputs(), color=True)


def test_results_card_bar_blocks():
    from report import bar

    b = bar(0.195)
    assert (b.count("\u2588"), b.count("\u258c"), len(b)) == (19, 1, 20)
    b = bar(0.073)
    assert (b.count("\u2588"), b.count("\u258c"), len(b)) == (7, 0, 20)
    # bar follows the printed value: 0.194527 prints as 19.5% and gets the half block,
    # 0.191294 prints as 19.1% and does not
    b = bar(0.194527)
    assert (b.count("\u2588"), b.count("\u258c")) == (19, 1)
    b = bar(0.191294)
    assert (b.count("\u2588"), b.count("\u258c")) == (19, 0)


def test_results_card_lines_are_short():
    for line in results_card(*_card_inputs(), color=False).splitlines():
        assert len(line) < 80


def test_run_all_parser():
    import run_all

    args = run_all.build_parser().parse_args(["--only", "05", "--open", "--no-color"])
    assert args.open and args.no_color
    assert run_all.stage_list(args.only) == ["05"]
    assert run_all.stage_list("04,02") == ["02", "04"]
    with pytest.raises(ValueError):
        run_all.stage_list("07")
