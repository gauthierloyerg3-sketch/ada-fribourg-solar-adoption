"""Text and table formatting of the pipeline outputs (stages 03 to 05).

Pure functions that turn numbers and DataFrames into text; no file access and no modelling.
Everything that computes data (metrics, features, models) stays in `helpers.py`, whose label
tables and constants are read here as `helpers.<name>`. Sections, in file order:

- Names for output: `feature_label` (stage 04), `latex_escape` (stages 04 and 05),
  `format_interval` (stage 05), `thousands` (stages 03 and 05; LaTeX thousands separator).
- Results report (stage 05): `build_report` and its verdict helpers (`gap_verdict`,
  `spatial_verdict`, `hit_rate_and_lift`, `group_verdict`); builds the text of
  figures/report.md from aggregated tables only.
- Terminal summary (`code/run_all.py`): `results_card` and its `bar` helper.

Drafted with an AI assistant, see docs/ai_log.md.
"""

import math
import textwrap

import helpers
import pandas as pd


def thousands(value):
    """LaTeX thousands separator: 56572 -> `56{,}572`.

    `value` is a number (truncated to an integer) or an already formatted string whose commas
    are replaced, e.g. a whole table row `1,234 & 5.6`. Used for every `.tex` table.
    """
    if isinstance(value, str):
        return value.replace(",", "{,}")
    return f"{int(value):,}".replace(",", "{,}")


def feature_label(name):
    """Readable label of a feature column of `apply_features`, for figures and tables.

    Unknown names come back unchanged.

    Categorical levels keep their register code in brackets, for example
    "Built 1919 to 1945 (gbaup 8012)". Roof classes and yield bins are named by their level.
    """
    if name in helpers.FEATURE_LABELS:
        return helpers.FEATURE_LABELS[name]
    if name.startswith("yield_d"):
        return f"Roof yield, train decile {name.removeprefix('yield_d')}"
    if name.startswith("heat_source_"):
        return f"Heating source: {name.removeprefix('heat_source_').replace('_', ' ')}"
    prefix, _, level = name.rpartition("_")
    if prefix == "best_class":
        return f"Best roof class {level}"
    tables = {
        "gkat": helpers.GKAT_LABELS,
        "gklas": helpers.GKLAS_LABELS,
        "gbaup": helpers.GBAUP_LABELS,
    }
    if prefix in tables and level.isdigit() and int(level) in tables[prefix]:
        text = tables[prefix][int(level)]
        if prefix == "gbaup":
            text = f"Built {text}"
        return f"{text} ({prefix} {level})"
    return name


def latex_escape(text):
    """Escape the characters of `text` that LaTeX reads as commands (&, %, #, underscore).

    Applied to model and feature names before they go into the `.tex` tables.
    """
    for char in "&%#_":
        text = text.replace(char, "\\" + char)
    return text


def format_interval(value, low=None, high=None, digits=3):
    """Text `value [low, high]` with `digits` decimals; no interval if a bound is missing."""
    text = f"{value:.{digits}f}"
    if low is None or high is None or pd.isna(low) or pd.isna(high):
        return text
    return f"{text} [{low:.{digits}f}, {high:.{digits}f}]"


# ---------------------------------------------------------------------------
# Results report (written by 05_figures.ipynb to figures/report.md).
# Pure functions: DataFrames in, one Markdown string out, no file access. Every number is
# read from the input tables and the wording follows fixed rules (`gap_verdict`,
# `spatial_verdict`), so the same inputs always give the same text.
# Drafted with an AI assistant, see docs/ai_log.md.
# ---------------------------------------------------------------------------

# Models shown in the report, in display order; the nets are compared with the LASSO
REPORT_MAIN_MODELS = [
    "random", "roof_yield", "nbr_share", "register_lookup", "lasso", "mlp", "mlp_wide",
]  # fmt: skip
REPORT_BASELINES = ["roof_yield", "nbr_share", "register_lookup"]
REPORT_HEAT_MODELS = ["lasso_heat_source", "lasso_heat_date"]
REPORT_NETS = ["mlp", "mlp_wide"]
REPORT_METRIC_NAMES = {
    "capture_5": "capture at 5%",
    "capture_10": "capture at 10%",
    "roc_auc": "ROC AUC",
    "avg_precision": "average precision",
}
REPORT_MODEL_DESCRIPTIONS = {
    "random": "reference: a random ranking (expected values, no fitting)",
    "roof_yield": "baseline 1: rank by the yearly electricity yield of the suitable roof",
    "nbr_share": "baseline 2: rank by the share of buildings within 250 m that already have PV",
    "register_lookup": "baseline 3: train adoption rate of the building's class x construction "
    "period cell, smoothed toward the class rate (pseudo-count 50)",
    "lasso": "L1-penalised logistic regression, class weights, penalty chosen by "
    "cross-validation grouped by municipality (the headline model)",
    "mlp": "small neural net (scikit-learn MLP, one hidden layer of 16) on the LASSO features",
    "mlp_wide": "small neural net (hidden layers 32 and 16) on the LASSO features",
    "lasso_heat_source": "sensitivity run: LASSO plus the heating source (leakage-contaminated)",
    "lasso_heat_date": "sensitivity run: LASSO plus heating source and record date "
    "(leakage-contaminated)",
}
SPATIAL_P_THRESHOLD = 0.05  # permutation p-value from which no spatial structure is claimed


def gap_verdict(lo, hi):
    """Verdict on a paired gap (first minus second metric) from its bootstrap interval [lo, hi].

    "beats" if the whole interval lies above 0, "is below" if it lies below 0,
    otherwise "no detectable difference".
    """
    if lo > 0:
        return "beats"
    if hi < 0:
        return "is below"
    return "no detectable difference"


def spatial_verdict(p):
    """Verdict on the permutation p-value of the residual neighbour correlation.

    "no detectable spatial structure" if p >= SPATIAL_P_THRESHOLD (0.05), else "detectable".
    """
    return "no detectable spatial structure" if p >= SPATIAL_P_THRESHOLD else "detectable"


def hit_rate_and_lift(capture_10, positives, n, base_rate):
    """Hit rate among the ceil(0.10 n) buildings ranked first, and its lift over the base rate.

    `capture_10` is the share of the `positives` adopters found in the top 10% of the `n`
    buildings; `base_rate` is positives / n. Returns `(hit, lift)`; a random ranking gives
    lift 1.
    """
    hit = capture_10 * positives / math.ceil(0.10 * n)
    return hit, hit / base_rate


def _pct(x, digits=1):
    """Fraction as a percentage string: 0.0786 -> \"7.9%\"."""
    return f"{100 * x:.{digits}f}%"


def _pvalue(p):
    """p-value as text: \"< 0.001\" below 0.001, else three decimals."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _label(model):
    """Readable model name, or the identifier itself if `helpers.MODEL_LABELS` has no entry."""
    return helpers.MODEL_LABELS.get(model, model)


def _gap_rows(gaps, label):
    """Gap rows of one label as {(first, second, metric): (point, lo, hi)}, in input order."""
    out = {}
    for row in gaps[gaps["label"] == label].itertuples(index=False):
        first, second = row.pair.split(" minus ")
        out[(first, second, row.metric)] = (row.point, row.lo, row.hi)
    return out


def _gap_clause(first, second, metric, values):
    """One sentence fragment: the verdict on `metric` with the gap and its interval."""
    point, lo, hi = values
    verdict = gap_verdict(lo, hi)
    name = REPORT_METRIC_NAMES[metric]
    gap = f"gap {format_interval(point, lo, hi)}"
    a, b = _label(first), _label(second)
    if verdict == "no detectable difference":
        return f"no detectable difference between {a} and {b} on {name} ({gap})"
    return f"{a} {verdict} {b} on {name} ({gap})"


def _cap(text):
    """`text` with its first character upper-cased."""
    return text[:1].upper() + text[1:]


def _pair_bullet(first, second, rows):
    """Markdown bullet with one clause per metric for the pair (first, second), or None."""
    clauses = [
        _gap_clause(first, second, m, rows[(first, second, m)])
        for m in REPORT_METRIC_NAMES
        if (first, second, m) in rows
    ]
    return "- " + _cap("; ".join(clauses)) + "." if clauses else None


def _pairs(rows):
    """Distinct (first, second) model pairs of the gap rows, in first-seen order."""
    seen = []
    for first, second, _ in rows:
        if (first, second) not in seen:
            seen.append((first, second))
    return seen


def _net_summary(rows):
    """One sentence on the neural nets against the LASSO, from the signs of their paired gaps."""
    verdicts = [
        gap_verdict(v[1], v[2])
        for (first, second, _), v in rows.items()
        if first in REPORT_NETS and second == "lasso"
    ]
    beats, below = "beats" in verdicts, "is below" in verdicts
    if beats and below:
        return "Mixed: a network wins on one metric and loses on another."
    if beats:
        return "At least one network improves on the LASSO: interactions add something here."
    if below:
        return (
            "The networks are below the LASSO: interactions add nothing, "
            "and the extra capacity costs ranking quality."
        )
    return "Interactions add nothing detectable over the LASSO."


def _metric_row(metrics, model, split, label):
    """The `metrics` row of one model, split and label, or None if absent."""
    sel = metrics[
        (metrics["model"] == model) & (metrics["split"] == split) & (metrics["label"] == label)
    ]
    return sel.iloc[0] if len(sel) else None


def _headline_table(metrics):
    """Markdown lines of the headline table: test split, label `y`, one row per model."""
    lines = [
        "| Model | Capture at 5% | Capture at 10% | ROC AUC | Average precision "
        "| Hit rate, top 10% | Lift, top 10% |",
        "|---|---|---|---|---|---|---|",
    ]
    for model in REPORT_MAIN_MODELS + REPORT_HEAT_MODELS:
        row = _metric_row(metrics, model, "test", "y")
        if row is None:
            continue
        cells = [
            format_interval(row[m], row[f"{m}_lo"], row[f"{m}_hi"]) for m in REPORT_METRIC_NAMES
        ]
        hit, lift = hit_rate_and_lift(
            row["capture_10"], row["positives"], row["n"], row["base_rate"]
        )
        name = _label(model)
        if model in REPORT_HEAT_MODELS:
            name += " (leakage, upper bound)"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {_pct(hit)} | {lift:.2f} |")
    return lines


def _join_and(items):
    """Items as text: a; a and b; a, b and c."""
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def group_verdict(lo, hi):
    """Verdict on the gap (variant minus full LASSO) of a drop-one refit, from its interval.

    Interval entirely below 0: "the group adds to the ranking"; entirely above 0: "removing it
    improves the ranking"; otherwise "no detectable contribution".
    """
    if hi < 0:
        return "the group adds to the ranking"
    if lo > 0:
        return "removing it improves the ranking"
    return "no detectable contribution"


def _dropped_group(variant):
    """The one feature group a drop-one variant leaves out ("minus_roof" -> "roof")."""
    return variant.removeprefix("minus_")


def _groups_text(names):
    """Group names as text: the roof group; the roof and type groups."""
    return f"the {_join_and(names)} group" + ("s" if len(names) > 1 else "")


def _baseline_sentence(rows):
    """First conclusion item: the LASSO against every baseline with gap rows, or None.

    One clause per verdict, in the order beats, no detectable difference, is below; baselines
    that share a verdict on the same metrics are listed together. Only the gap rows present
    are used, so nothing is said about a baseline or a metric without a row.
    """
    metrics = ("capture_10", "roc_auc")
    verb = {
        "beats": "beats",
        "no detectable difference": "shows no detectable difference from",
        "is below": "is below",
    }
    found = {v: {} for v in verb}  # verdict -> {baseline: [metric names]}
    for baseline in REPORT_BASELINES:
        for metric in metrics:
            if ("lasso", baseline, metric) in rows:
                _, lo, hi = rows[("lasso", baseline, metric)]
                found[gap_verdict(lo, hi)].setdefault(baseline, []).append(
                    REPORT_METRIC_NAMES[metric]
                )
    clauses = []
    for verdict, by_baseline in found.items():
        by_metrics = {}  # same metric list -> baselines
        for baseline, names in by_baseline.items():
            by_metrics.setdefault(tuple(names), []).append(_label(baseline))
        for names, baselines in by_metrics.items():
            clauses.append(f"{verb[verdict]} {_join_and(baselines)} on {_join_and(names)}")
    if not clauses:
        return None
    return "Against the baselines, the LASSO " + "; ".join(clauses) + " (paired 95% intervals)."


def _ablation_rows(ablation, label="y"):
    """Rows of the ablation frame for one label, in display order."""
    part = ablation[ablation["label"] == label].set_index("variant")
    order = ["lasso", "register_lookup", *helpers.ABLATION_VARIANTS]
    return part.loc[[v for v in order if v in part.index]]


def _gap_cell(row, metric):
    """`gap [lo, hi]` of one ablation row and metric, or "-" when the gap is missing."""
    values = [row.get(f"gap_{metric}{s}") for s in ("", "_lo", "_hi")]
    if any(v is None or pd.isna(v) for v in values):
        return "-"
    return format_interval(*values)


def _ablation_sentence(ablation):
    """Conclusion sentence on the feature groups from the drop-one gaps in ROC AUC, or None."""
    rows = _ablation_rows(ablation)
    drop = rows[rows.index.str.startswith("minus_")]
    cols = ["gap_roc_auc", "gap_roc_auc_lo", "gap_roc_auc_hi"]
    drop = drop.dropna(subset=cols) if set(cols) <= set(drop.columns) else drop.iloc[0:0]
    if drop.empty:
        return None
    worst = drop["gap_roc_auc"].idxmin()
    row = drop.loc[worst]
    verdicts = {
        v: group_verdict(r["gap_roc_auc_lo"], r["gap_roc_auc_hi"]) for v, r in drop.iterrows()
    }
    gap = format_interval(row["gap_roc_auc"], row["gap_roc_auc_lo"], row["gap_roc_auc_hi"])
    text = "Among the feature groups refitted, "
    if row["gap_roc_auc"] < 0:
        text += f"removing {_groups_text([_dropped_group(worst)])} lowers ROC AUC most (gap {gap})"
    else:
        text += "no removal lowers ROC AUC"
    flat = [_dropped_group(v) for v, t in verdicts.items() if t == "no detectable contribution"]
    better = [_dropped_group(v) for v, t in verdicts.items() if t.startswith("removing")]
    if flat:
        verb = "shows" if len(flat) == 1 else "show"
        text += f"; {_groups_text(flat)} {verb} no detectable contribution"
    if better:
        text += f"; removing {_groups_text(better)} improves it"
    return text + "."


def _conclusion(metrics, gaps, gp_summary, ablation=None):
    """Conclusion sentences (list of str): LASSO against baselines, lift, nets, space, heating."""
    out = []
    rows = _gap_rows(gaps, "y")
    # 1. LASSO against every baseline with gap rows, on capture at 10% and ROC AUC; then the
    # feature groups from the ablation
    sentence = _baseline_sentence(rows)
    if sentence:
        out.append(sentence)
    if ablation is not None:
        group_sentence = _ablation_sentence(ablation)
        if group_sentence:
            out.append(group_sentence)
    # 2. Lift of the LASSO
    lasso = _metric_row(metrics, "lasso", "test", "y")
    if lasso is not None:
        hit, lift = hit_rate_and_lift(
            lasso["capture_10"], lasso["positives"], lasso["n"], lasso["base_rate"]
        )
        out.append(
            f"In the top 10% of the LASSO ranking the hit rate is {_pct(hit)} against a base rate "
            f"of {_pct(lasso['base_rate'])}: lift {lift:.2f} (random: 1.00), capture "
            f"{_pct(lasso['capture_10'])} of the adopters."
        )
    # 3. Networks
    if any(m in set(metrics["model"]) for m in REPORT_NETS):
        out.append(_net_summary(rows))
    # 4. Spatial structure
    gp = _gp_frame(gp_summary)
    if "test" in gp.index:
        p = gp.loc["test", "neighbour_corr_p"]
        verdict = spatial_verdict(p)
        if verdict == "detectable":
            out.append(
                f"Spatial structure is detectable in the LASSO residuals on the test split "
                f"(neighbour correlation {gp.loc['test', 'neighbour_corr']:.3f}, p {_pvalue(p)}): "
                "the features do not capture all of the geography."
            )
        else:
            out.append(
                f"No detectable spatial structure is left in the LASSO residuals on the test split "
                f"(p {_pvalue(p)}, threshold {SPATIAL_P_THRESHOLD})."
            )
    # 5. Heating upper bound
    heat = [(m, _metric_row(metrics, m, "test", "y")) for m in REPORT_HEAT_MODELS]
    heat = [(m, r) for m, r in heat if r is not None]
    if heat and lasso is not None:
        best = max(heat, key=lambda t: t[1]["roc_auc"])
        out.append(
            f"The heating sensitivity runs reach ROC AUC {best[1]['roc_auc']:.3f} at best against "
            f"{lasso['roc_auc']:.3f} for the LASSO; this is a leakage-contaminated upper bound, "
            "not a result."
        )
    return out


def _ablation_section(ablation):
    """Report lines of the section on feature groups (label `y`, from the ablation frame)."""
    rows = _ablation_rows(ablation)
    L = [
        "## Which feature groups carry the ranking",
        "",
        "Test pool, label `y`. Each variant is the LASSO refitted on a subset of feature groups "
        "at the penalty chosen for the full model (no second cross-validation); gaps are variant "
        "minus full LASSO, paired on the same bootstrap draws. Descriptive: groups overlap, so a "
        "gap is the contribution of a group given the others.",
        "",
        "| Ranking | Features | ROC AUC | Capture at 10% "
        "| Gap in ROC AUC | Gap in capture at 10% |",
        "|---|---|---|---|---|---|",
    ]
    for variant, row in rows.iterrows():
        name = helpers.ABLATION_LABELS.get(variant, variant)
        L.append(
            f"| {name} | {row['groups'].replace('+', ', ')} | {row['roc_auc']:.3f} "
            f"| {row['capture_10']:.3f} | {_gap_cell(row, 'roc_auc')} "
            f"| {_gap_cell(row, 'capture_10')} |"
        )
    L.append("")
    for variant, row in rows.iterrows():
        if not variant.startswith("minus_"):
            continue
        clauses = []
        for metric in ("roc_auc", "capture_10"):
            values = [row.get(f"gap_{metric}{s}") for s in ("", "_lo", "_hi")]
            if any(v is None or pd.isna(v) for v in values):
                continue
            clauses.append(
                f"{REPORT_METRIC_NAMES[metric]} gap {format_interval(*values)}: "
                f"{group_verdict(values[1], values[2])}"
            )
        if clauses:
            group = _dropped_group(variant)
            L.append(f"- Without {group}: " + "; ".join(clauses) + ".")
    L.append("")
    return L


def _gp_frame(gp_summary):
    """`gp_summary` indexed by split, whether or not `split` is already the index."""
    gp = gp_summary if "split" in gp_summary.columns else gp_summary.reset_index()
    return gp.set_index("split")


def build_report(metrics, gaps, gp_summary, segments_summary, lasso_cv, n_boot, seed,
                 cutoffs=None, horizon_years=None, ablation=None):  # fmt: skip
    """Plain-language run report as one Markdown string (pure: no file access).

    `metrics`: as figures/metrics.csv. `gaps`: columns label, pair ("a minus b" with model
    identifiers), metric, point, lo, hi. `gp_summary`: as figures/gp_summary.csv.
    `segments_summary`: as figures/segments_summary.csv. `lasso_cv`: as figures/lasso_cv.csv.
    `ablation` (optional): as figures/ablation.csv; adds the section on feature groups and one
    conclusion sentence. Every number comes from the arguments; sentences are templates that
    depend on the numbers.
    """
    cutoffs = helpers.CUTOFFS if cutoffs is None else cutoffs
    horizon = helpers.HORIZON_YEARS if horizon_years is None else horizon_years
    present = set(metrics["model"])
    L = []

    L += [
        "# Results report",
        "",
        "Generated by `code/05_figures.ipynb`; do not edit by hand. Template drafted with an AI "
        "assistant (see `docs/ai_log.md`). Aggregated results only, no per-building output. "
        "This is a run report, not paper text.",
        "",
    ]

    # --- What was run
    L += ["## What was run", ""]
    for split in ("train", "test"):
        row = _metric_row(metrics, "random", split, "y")
        start = pd.Timestamp(cutoffs[split]) + pd.Timedelta(days=1)
        end = pd.Timestamp(cutoffs[split]) + pd.DateOffset(years=horizon)
        L.append(
            f"- {split.capitalize()} pool, cut-off {cutoffs[split]}: {int(row['n']):,} buildings, "
            f"{int(row['positives']):,} adopters (first PV {start.date()} to {end.date()}), "
            f"base rate {_pct(row['base_rate'])}."
        )
    row24 = _metric_row(metrics, "random", "test", "y_2024")
    if row24 is not None:
        start = pd.Timestamp(cutoffs["test"]) + pd.Timedelta(days=1)
        L.append(
            f"- Robustness label `y_2024`: same test pool and ranking, first PV in {start.year}: "
            f"{int(row24['positives']):,} adopters, base rate {_pct(row24['base_rate'])}."
        )
    L.append("- Models:")
    for model in REPORT_MAIN_MODELS + REPORT_HEAT_MODELS:
        if model in present:
            L.append(f"  - `{model}` ({_label(model)}): {REPORT_MODEL_DESCRIPTIONS[model]}.")
    L += [
        f"- Intervals: 95% percentile intervals from a cluster bootstrap that resamples whole "
        f"municipalities, B = {n_boot}, seed {seed}; the same draws serve every model, so gaps "
        "between models are paired.",
        "",
    ]

    # --- Headline results
    L += [
        "## Headline results",
        "",
        "Test pool, label `y` (first PV after the test cut-off). Cells are `value [95% interval]`.",
        "",
    ]
    L += _headline_table(metrics)
    L.append("")

    # --- How to read the metrics
    L += [
        "## How to read the metrics",
        "",
        "- Capture at k: share of all adopters found in the top k of the ranking. Random gives k.",
        "- ROC AUC: probability that a random adopter is ranked above a random non-adopter. "
        "Random gives 0.5.",
        "- Average precision: area under the precision-recall curve. Random gives the base rate.",
        "- Hit rate (top 10%): share of adopters among the buildings ranked in the top 10%. "
        "Lift: hit rate divided by the base rate; random gives 1.",
        "",
    ]

    # --- What the numbers say
    rows_y = _gap_rows(gaps, "y")
    L += [
        "## What the numbers say",
        "",
        "Test, label `y`. Gaps are first minus second, paired bootstrap.",
        "",
    ]
    for first, second in _pairs(rows_y):
        if first in REPORT_HEAT_MODELS or first in REPORT_NETS:
            continue
        bullet = _pair_bullet(first, second, rows_y)
        if bullet:
            L.append(bullet)
    roof = _metric_row(metrics, "roof_yield", "test", "y")
    if roof is not None:
        lo, hi = roof["roc_auc_lo"], roof["roc_auc_hi"]
        if hi < 0.5:
            says = "is below random: the interval lies below 0.5"
        elif lo > 0.5:
            says = "is above random: the interval lies above 0.5"
        else:
            says = "is not distinguishable from random: the interval contains 0.5"
        L.append(
            f"- The roof-yield baseline {says} "
            f"(ROC AUC {format_interval(roof['roc_auc'], lo, hi)})."
        )
    parts = []
    for model in ["lasso"] + REPORT_NETS:
        tr = _metric_row(metrics, model, "train", "y")
        te = _metric_row(metrics, model, "test", "y")
        if tr is not None and te is not None:
            parts.append(
                f"{_label(model)} {tr['roc_auc']:.3f} to {te['roc_auc']:.3f} "
                f"({te['roc_auc'] - tr['roc_auc']:+.3f})"
            )
    if parts:
        L.append(
            "- ROC AUC, train (in-sample) to test (out-of-time): " + "; ".join(parts) + ". "
            "The train value is fitted on the same buildings; the test value is the one to trust."
        )
    net_bullet = [
        _gap_clause(a, b, m, rows_y[(a, b, m)])
        for (a, b, m) in rows_y
        if a in REPORT_NETS and b == "lasso"
    ]
    if net_bullet:
        L.append(
            "- Neural nets against the LASSO: "
            + "; ".join(net_bullet)
            + ". "
            + _net_summary(rows_y)
        )
    L.append("")

    # --- Feature groups (only when the ablation table is given)
    if ablation is not None and len(_ablation_rows(ablation)):
        L += _ablation_section(ablation)

    # --- Robustness
    rows_24 = _gap_rows(gaps, "y_2024")
    L += ["## Robustness, 2024 only", "", "Label `y_2024`, same test pool and ranking.", ""]
    for first, second in _pairs(rows_24):
        if first in REPORT_HEAT_MODELS:
            continue
        bullet = _pair_bullet(first, second, rows_24)
        if bullet:
            L.append(bullet)
    common = [k for k in rows_y if k in rows_24]
    differ = [
        k for k in common
        if gap_verdict(rows_y[k][1], rows_y[k][2]) != gap_verdict(rows_24[k][1], rows_24[k][2])
    ]  # fmt: skip
    if not common:
        L.append("")
    elif not differ:
        L += ["", f"All {len(common)} verdicts agree with the headline label."]
    else:
        names = "; ".join(
            f"{_label(a)} vs {_label(b)} on {REPORT_METRIC_NAMES[m]}" for a, b, m in differ
        )
        L += [
            "",
            f"{len(differ)} of {len(common)} verdicts differ from the headline label: {names}.",
        ]
    L.append("")

    # --- Heating sensitivity
    L += [
        "## Heating sensitivity",
        "",
        "Warning: these runs use today's register snapshot, are contaminated by leakage "
        "(a heating record dated after the cut-off tells the outcome) and are an upper bound, "
        "never a candidate model.",
        "",
    ]
    lasso_test = _metric_row(metrics, "lasso", "test", "y")
    for model in REPORT_HEAT_MODELS:
        row = _metric_row(metrics, model, "test", "y")
        if row is None or lasso_test is None:
            continue
        clauses = [
            _gap_clause(model, "lasso", m, rows_y[(model, "lasso", m)])
            for m in ("capture_10", "roc_auc")
            if (model, "lasso", m) in rows_y
        ]
        L.append(
            f"- {_label(model)}: ROC AUC {row['roc_auc']:.3f} against {lasso_test['roc_auc']:.3f} "
            f"for the LASSO, capture at 10% {_pct(row['capture_10'])} against "
            f"{_pct(lasso_test['capture_10'])}"
            + (": " + "; ".join(clauses) if clauses else "")
            + "."
        )
    L.append("")

    # --- Gaussian process
    gp = _gp_frame(gp_summary)
    L += [
        "## Spatial structure left (Gaussian process)",
        "",
        "Gaussian process on the LASSO residuals averaged per grid cell. Verdict rule: "
        f"permutation p of the neighbour correlation >= {SPATIAL_P_THRESHOLD} means no detectable "
        "spatial structure, otherwise detectable.",
        "",
    ]
    for split in ("train", "test"):
        if split not in gp.index:
            continue
        r = gp.loc[split]
        L.append(
            f"- {split.capitalize()}: {int(r['cells_kept']):,} cells of "
            f"{int(r['cell_size_m'])} m kept; log marginal likelihood gain over the null "
            f"{r['log_ml_diff']:.2f}; neighbour correlation {r['neighbour_corr']:.3f} "
            f"(permutation p {_pvalue(r['neighbour_corr_p'])}): "
            f"{spatial_verdict(r['neighbour_corr_p'])}."
        )
    L += [
        "- The train split is in-sample (the LASSO was fitted on it); the test split is the "
        "out-of-time check.",
        "",
    ]

    # --- Segments
    seg = segments_summary
    L += [
        "## Segments",
        "",
        f"k = {len(seg)} segments (PCA and k-means fitted on the train pool). Segments are "
        "descriptive only: no claim of causes or of predictive value.",
        "",
        "| Segment | Train buildings | Train adoption | Test buildings | Test adoption |",
        "|---|---|---|---|---|",
    ]
    for r in seg.itertuples(index=False):
        L.append(
            f"| {int(r.segment)} | {int(r.train_n):,} | {_pct(r.train_rate)} "
            f"| {int(r.test_n):,} | {_pct(r.test_rate)} |"
        )
    L.append("")

    # --- LASSO penalty
    best = lasso_cv.loc[lasso_cv["mean_auc"].idxmax()]
    grid = lasso_cv["C"]
    if best["C"] == grid.max():
        edge = "at the upper edge of the grid (weakest penalty tested)"
    elif best["C"] == grid.min():
        edge = "at the lower edge of the grid (strongest penalty tested)"
    else:
        edge = "inside the grid, not at an edge"
    L += [
        "## LASSO penalty",
        "",
        f"Chosen C = {best['C']:.3g} with mean grouped-CV ROC AUC {best['mean_auc']:.3f} "
        f"(SE {best['se_auc']:.3f}), {edge}; grid of {len(lasso_cv)} values from "
        f"{grid.min():.3g} to {grid.max():.3g}.",
        "",
    ]

    # --- Limits
    L += [
        "## Limits",
        "",
        "- Register lag: 2025 is not fully registered, so the 2024-2025 label is understated "
        "for the last months; `y_2024` is the check.",
        "- Roof coverage: the roof file is the 2023 release; buildings without a roof record "
        "are dropped from the pool and adopt less.",
        "- Snapshot register: attributes are today's values; demolished buildings are missing.",
        "- Neighbour sets and building attributes come from today's register, so buildings built "
        "after the cut-off count as neighbours.",
        "- Same buildings in train and test: out-of-time test, not out-of-sample across buildings.",
        "- Tariff and heating effects are not identified.",
        "- No causal claims.",
        "",
    ]

    # --- Conclusion
    L += ["## Conclusion", ""]
    L += [f"- {s}" for s in _conclusion(metrics, gaps, gp_summary, ablation)]
    L.append("")

    # --- Where things are
    L += [
        "## Where things are",
        "",
        "- `figures/README.md`: index of every file in `figures/`.",
        "- `figures/metrics.csv`: all metrics with intervals.",
        "- `docs/decisions.md`: decisions and their reasons.",
        "",
    ]
    return "\n".join(L)


# --- Terminal results card (code/run_all.py) ---------------------------------------------------

CARD_MODELS = ["roof_yield", "random", "nbr_share", "register_lookup", "lasso"]
BAR_WIDTH = 20
# Spoken names of the feature groups for the card (labels in helpers.ABLATION_LABELS are terse)
CARD_GROUP_NAMES = {"type": "building type", "period": "construction period"}


def bar(share, width=BAR_WIDTH):
    """Text bar: one full block per percentage point, a half block for a remainder >= 0.5.

    `share` is a fraction (0.195 -> 19 full blocks and one half block), padded with light shade
    to `width` characters. The bar follows the value as printed (one decimal, e.g. 0.19453 is
    shown as 19.5% and gets the half block), so bar and number never disagree.
    """
    units = int(round(share * 100, 1) * 2 + 1e-9)  # half points of the printed value
    full, half = divmod(units, 2)
    full = min(full, width)
    half = 1 if half and full < width else 0
    return "\u2588" * full + "\u258c" * half + "\u2591" * (width - full - half)


def _style(text, code, color):
    return f"\x1b[{code}m{text}\x1b[0m" if color else text


def results_card(metrics, backtest_metrics, ablation, color=False):
    """Plain-language summary of a run for the terminal, as one string (pure: no file access).

    Inputs are the frames of figures/metrics.csv, backtest_metrics.csv and ablation.csv. Every
    number comes from them; years come from `helpers.CUTOFFS` and `helpers.HORIZON_YEARS`.
    `color=True` adds ANSI styling; `color=False` returns plain text. Lines stay under 80
    characters.
    """
    horizon = helpers.HORIZON_YEARS
    cut = int(helpers.CUTOFFS["test"][:4])
    train_cut = int(helpers.CUTOFFS["train"][:4])

    def window(c):
        return f"{c + 1}-{str(c + horizon)[-2:]}"

    main = metrics[(metrics["split"] == "test") & (metrics["label"] == "y")].set_index("model")
    bt = backtest_metrics.set_index("model")
    ref = main.loc["lasso"]
    n, pos = int(ref["n"]), int(ref["positives"])
    labels = {m: report_label(m) for m in CARD_MODELS}
    width = max(len(v) for v in labels.values())

    L = [
        _style(f"WHO INSTALLS NEXT?   Fribourg \u00b7 test wave {window(cut)}", "1", color),
        f"{n:,} homes without PV at end-{cut} \u00b7 {pos:,} installed in {window(cut)} "
        f"({ref['base_rate']:.1%})",
        "",
        "Share of future adopters found in the top 10% of each list",
    ]
    for m in CARD_MODELS:
        row = main.loc[m]
        cap = float(row["capture_10"])
        note = ""
        if m == "roof_yield" and row["roc_auc"] < 0.5 and cap < 0.10:
            note = "  worse than random"
        elif m == "lasso":
            note = f"  {cap / 0.10:.2f}\u00d7 random"
        b = bar(cap)
        if m == "lasso":
            b = _style(b, "1;32", color)
        elif m == "random":
            b = _style(b, "2", color)
        L.append(f"  {labels[m]:<{width}}  {b}  {cap:6.1%}{note}")
    L += ["", "What it means"]

    bullets = [
        f"Call the top 10% of the LASSO list and you reach about "
        f"{round(ref['capture_10'] * pos):,} of the {pos:,} adopters.",
        f"One wave earlier ({window(train_cut)} adopters): LASSO "
        f"{bt.loc['lasso', 'capture_10']:.1%} vs register lookup "
        f"{bt.loc['register_lookup', 'capture_10']:.1%}.",
    ]
    ab = ablation[(ablation["label"] == "y") & ablation["variant"].str.startswith("minus_")]
    if len(ab):
        worst = ab.loc[ab["gap_roc_auc"].idxmin()]
        name = helpers.ABLATION_LABELS.get(worst["variant"], worst["variant"])
        name = name.removeprefix("Minus ").lower()
        name = CARD_GROUP_NAMES.get(name, name)
        bullets.append(
            f"Biggest loss when a feature group is removed: {name} "
            f"({worst['gap_roc_auc']:+.3f} ROC AUC)."
        )
    roof = main.loc["roof_yield"]
    if roof["roc_auc"] < 0.5:
        bullets.append(
            f"The best roofs are not the best leads: ranking by roof yield scores below "
            f"random (ROC AUC {roof['roc_auc']:.2f})."
        )
    for text in bullets:
        L += textwrap.wrap(text, 78, initial_indent="\u2022 ", subsequent_indent="  ")
    return "\n".join(L)


def report_label(model):
    """Readable model name for the card (same table as the tables and figures)."""
    return helpers.MODEL_LABELS.get(model, model)
