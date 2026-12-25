"""Invariants of the committed outputs in data/processed/, figures/ and requirements.txt.

The checks read the files the pipeline wrote and guard what later stages and the paper rely on:
unique keys, binary labels, leakage (no pool building with PV up to the cut-off, positives whose
first PV falls inside the label window, neighbour features recomputed by brute force), heating
variables kept out of the main tables, complete tariff, GP-cell and segment tables, and
consistency between figures/, its index, metrics.csv and report.md, the register lookup baseline
and the feature-group refits (ablation scores and gaps). A test is skipped if its
data file is missing (a fresh checkout without outputs); the figures index test is not.

Drafted with an AI assistant, see docs/ai_log.md.
"""

import re

import helpers
import numpy as np
import pandas as pd
import pytest
import report

HEATING_COLUMNS = ["genh1", "gwaerzh1", "gwaerdath1"]


def load(name):
    path = helpers.PROCESSED / name
    if not path.exists():
        pytest.skip(f"{name} is missing")
    return pd.read_parquet(path)


def test_model_table_key_is_unique():
    table = load("model_table.parquet")
    assert not table.duplicated(["egid", "cutoff"]).any()


def test_label_is_binary():
    table = load("model_table.parquet")
    assert set(table["y"].unique()) <= {0, 1}


def test_pool_has_no_pv_up_to_cutoff():
    """Leakage guard (SPEC.md acceptance test 1): no pool building has a first PV dated <= T."""
    table = load("model_table.parquet")
    first = helpers.first_pv_date(load("pv_fr.parquet"))
    first_dates = helpers.lookup_first_pv(table["egid"], first)
    assert not (first_dates <= pd.to_datetime(table["cutoff"])).any()


def test_positives_have_first_pv_inside_window():
    """Every y = 1 has its first PV in (T, T + 2 years]: labels agree with the plant register."""
    table = load("model_table.parquet")
    first = helpers.first_pv_date(load("pv_fr.parquet"))
    positives = table[table["y"] == 1]
    first_dates = helpers.lookup_first_pv(positives["egid"], first)
    start = pd.to_datetime(positives["cutoff"])
    end = start + pd.DateOffset(years=helpers.HORIZON_YEARS)
    assert first_dates.notna().all()
    assert ((first_dates > start) & (first_dates <= end)).all()


def test_no_heating_columns():
    """Register heating columns (raw names) appear in neither the cleaned nor the model table."""
    for name in ["buildings_clean.parquet", "model_table.parquet"]:
        columns = load(name).columns
        assert not set(HEATING_COLUMNS) & set(columns)


def test_heating_features_have_the_keys_of_the_model_table():
    table = load("model_table.parquet")
    heating = load("heating_features.parquet")
    keys = ["egid", "cutoff"]
    assert not heating.duplicated(keys).any()
    merged = table[keys].merge(heating[keys], on=keys, how="outer", indicator=True)
    assert (merged["_merge"] == "both").all()
    assert heating["heat_source"].notna().all()
    assert set(heating["heat_updated_after"].unique()) <= {0, 1}
    assert set(heating["heat_date_missing"].unique()) <= {0, 1}
    # No date means not updated after the cut-off
    assert (heating.loc[heating["heat_date_missing"] == 1, "heat_updated_after"] == 0).all()


def test_heating_clean_has_one_row_per_population_building():
    heating = load("heating_clean.parquet")
    clean = load("buildings_clean.parquet")
    assert heating["egid"].is_unique
    assert set(heating["egid"]) == set(clean["egid"])
    assert {"genh1", "gwaerzh1", "gwaerdath1"} <= set(heating.columns)


def test_main_tables_keep_heating_out_of_the_model_features():
    """Heating enters only through its own files (sensitivity run), never the headline features."""
    # No column of the cleaned or model table starts with a heating prefix
    for name in ["buildings_clean.parquet", "model_table.parquet"]:
        columns = load(name).columns
        assert not [c for c in columns if str(c).startswith(helpers.HEATING_PREFIXES)]


def test_predictions_cover_model_table_once_per_model():
    table = load("model_table.parquet")
    predictions = load("predictions.parquet")
    keys = ["egid", "cutoff"]
    for _, part in predictions.groupby("model"):
        assert not part.duplicated(keys).any()
        merged = table[keys].merge(part[keys], on=keys, how="outer", indicator=True)
        assert (merged["_merge"] == "both").all()


def test_september_snapshot_has_same_schema_as_current_plants():
    current = load("pv_fr.parquet")
    snapshot = load("pv_fr_2026_09.parquet")
    assert list(snapshot.columns) == list(current.columns)
    assert snapshot.dtypes.astype(str).to_dict() == current.dtypes.astype(str).to_dict()


def test_september_snapshot_plant_key_is_unique():
    snapshot = load("pv_fr_2026_09.parquet")
    assert snapshot["xtf_id"].is_unique


def test_tariff_key_is_unique():
    tariffs = load("tariffs_fr.parquet")
    assert not tariffs.duplicated(["bfs_nr", "year"]).any()


def test_tariff_years_2022_and_2024_present():
    tariffs = load("tariffs_fr.parquet")
    assert {2022, 2024} <= set(tariffs["year"])


def test_tariff_total_has_no_missing_value():
    tariffs = load("tariffs_fr.parquet")
    assert tariffs["total"].notna().all()


def test_neighbour_features_match_brute_force():
    """Neighbour counts and PV shares equal a plain distance computation (KD-tree check)."""
    table = load("model_table.parquet")
    buildings = load("buildings_clean.parquet")
    first = helpers.first_pv_date(load("pv_fr.parquet"))
    xy = buildings[["gkode", "gkodn"]].to_numpy()
    egids = buildings["egid"].to_numpy()
    new_columns = ["nbr_n_100", "nbr_pv_share_100", "nbr_n_250", "nbr_pv_share_250"]
    # No missing values; shares are fractions
    assert not table[new_columns].isna().any().any()
    for radius in [100, 250]:
        assert table[f"nbr_pv_share_{radius}"].between(0, 1).all()
    rng = np.random.default_rng(0)
    for cutoff, part in table.groupby("cutoff"):
        has_pv = helpers.has_pv_by(buildings["egid"], first, cutoff)
        for row in part.iloc[rng.choice(len(part), 100, replace=False)].itertuples():
            # Plain distances to all population buildings, the building itself excluded
            dist = np.hypot(*(xy - xy[egids == row.egid][0]).T)
            near = (dist <= 250) & (egids != row.egid)
            assert row.nbr_n_250 == near.sum()
            expected = has_pv[near].mean() if near.any() else 0.0
            assert abs(row.nbr_pv_share_250 - expected) < 1e-12


def test_tariff_columns_are_complete_and_consistent():
    table = load("model_table.parquet")
    assert table[["tariff_total", "tariff_dev"]].notna().all().all()
    # Filled municipalities sit at the canton median by construction
    assert (table.loc[table["tariff_filled"] == 1, "tariff_dev"] == 0).all()
    # One tariff per municipality and cut-off
    assert (table.groupby(["cutoff", "ggdenr"])["tariff_total"].nunique() == 1).all()


def test_id_columns_have_no_missing_values():
    table = load("model_table.parquet")
    assert table[["ggdenr", "gkode", "gkodn"]].notna().all().all()


def test_gp_cells_are_complete_and_large_enough():
    """Only cells with at least 10 pool buildings enter the Gaussian process (SPEC.md)."""
    cells = load("gp_cells.parquet")
    assert (cells["n"] >= 10).all()
    assert not cells.isna().any().any()
    assert not cells.duplicated(["split", "cell_x", "cell_y"]).any()


def test_segments_have_the_keys_of_model_table():
    segments = load("segments.parquet")
    table = load("model_table.parquet")
    assert not segments.duplicated(["egid", "cutoff"]).any()
    # Same (egid, cutoff) keys as the model table, every row in a segment
    keys = ["egid", "cutoff"]
    merged = table[keys].merge(segments[keys], on=keys, how="outer", indicator=True)
    assert (merged["_merge"] == "both").all()
    assert segments["segment"].notna().all()
    assert segments[["pc1", "pc2"]].notna().all().all()


def test_register_lookup_rows_equal_a_recomputation_from_the_train_rows():
    """Baseline 3 is fitted on the train rows of the model table and applied to all rows."""
    table = load("model_table.parquet")
    predictions = load("predictions.parquet")
    rows = predictions[predictions["model"] == "register_lookup"]
    assert set(rows["split"]) == {"train", "test"}
    keys = ["egid", "cutoff"]
    expected = table[keys].assign(
        expected=helpers.register_lookup_scores(table[table["split"] == "train"], table).round(6)
    )
    merged = rows.merge(expected, on=keys, how="outer", indicator=True, validate="one_to_one")
    assert (merged["_merge"] == "both").all()
    assert np.array_equal(merged["score"].to_numpy(), merged["expected"].to_numpy())


def test_ablation_scores_cover_the_test_pool_once_per_variant():
    scores = load("ablation_scores.parquet")
    table = load("model_table.parquet")
    pool = table.loc[table["split"] == "test", "egid"]
    assert (
        set(scores["variant"]) == set(helpers.ABLATION_VARIANTS)
        and len(helpers.ABLATION_VARIANTS) == 7
    )
    assert len(scores) == 7 * len(pool)
    assert not scores.duplicated(["variant", "egid"]).any()
    for _, part in scores.groupby("variant"):
        assert set(part["egid"]) == set(pool)
    assert scores["score"].between(0, 1).all()
    assert (scores["n_nonzero"] <= scores["n_features"]).all()
    assert scores.equals(scores.sort_values(["variant", "egid"]).reset_index(drop=True))


def test_feature_groups_cover_the_51_columns_of_the_lasso_matrix():
    table = load("model_table.parquet")
    columns = helpers.fit_features(table[table["split"] == "train"].reset_index(drop=True))[
        "columns"
    ]
    groups = helpers.feature_groups(columns)
    assert len(columns) == 51 and sum(len(v) for v in groups.values()) == 51
    scores = load("ablation_scores.parquet")
    widths = scores.groupby("variant")["n_features"].first().to_dict()
    for variant, width in widths.items():
        assert width == len(helpers.ablation_columns(columns, variant))


def test_ablation_csv_gaps_equal_variant_metric_minus_lasso_metric():
    """Each gap is the variant's metric minus the LASSO's in metrics.csv (6-decimal rounding)."""
    ablation = pd.read_csv(helpers.FIGURES / "ablation.csv")
    metrics = pd.read_csv(helpers.FIGURES / "metrics.csv")
    test = metrics[metrics["split"] == "test"].set_index(["label", "model"])
    assert set(ablation["label"]) == {"y", "y_2024"}
    assert set(ablation["variant"]) == {"lasso", "register_lookup", *helpers.ABLATION_VARIANTS}
    for row in ablation.itertuples(index=False):
        reference = test.loc[(row.label, "lasso")]
        for metric in ["roc_auc", "capture_10"]:
            if row.variant == "lasso":
                assert getattr(row, metric) == pytest.approx(reference[metric], abs=1e-9)
                assert pd.isna(getattr(row, f"gap_{metric}"))
                continue
            gap = getattr(row, f"gap_{metric}")
            assert gap == pytest.approx(getattr(row, metric) - reference[metric], abs=2e-6)
            assert (
                getattr(row, f"gap_{metric}_lo") <= gap <= getattr(row, f"gap_{metric}_hi") + 1e-6
            )
        if row.variant == "register_lookup":  # also a row of metrics.csv
            own = test.loc[(row.label, "register_lookup")]
            assert row.roc_auc == pytest.approx(own["roc_auc"], abs=1e-9)
            assert row.capture_10 == pytest.approx(own["capture_10"], abs=1e-9)


FIGURES_README = helpers.FIGURES / "README.md"
METRIC_TABLES = [
    "table_metrics.tex",
    "table_metrics_rank.tex",
    "table_metrics_2024.tex",
    "table_metrics_2024_rank.tex",
]


def test_figures_readme_lists_every_file_of_figures():
    # Not skipped when a file is missing: the index and the folder must agree in both directions
    listed = re.findall(r"^\| `([^`]+)`", FIGURES_README.read_text(), flags=re.MULTILINE)
    assert len(listed) == len(set(listed)), "a file is listed twice"
    on_disk = {p.name for p in helpers.FIGURES.iterdir() if p.is_file()} - {"README.md"}
    assert set(listed) - on_disk == set(), "listed but missing"
    assert on_disk - set(listed) == set(), "present but not listed"


def test_metrics_tables_have_one_row_per_model():
    for name in METRIC_TABLES:
        text = (helpers.FIGURES / name).read_text()
        for model, label in helpers.MODEL_LABELS.items():
            rows = [line for line in text.splitlines() if line.startswith(f"{label} &")]
            assert len(rows) == 1, f"{name}: {len(rows)} rows for {model}"
        assert "Sensitivity runs with heating" in text


def test_lasso_tables_use_readable_labels_and_cv_file_matches_the_grid():
    table = load("model_table.parquet")
    train = table[table["split"] == "train"].reset_index(drop=True)
    params = helpers.fit_features(train)
    # Every feature of the LASSO has a label of its own (no fall-back to the identifier)
    unlabelled = [c for c in params["columns"] if report.feature_label(c) == c]
    assert unlabelled == []
    short = (helpers.FIGURES / "table_lasso_coef.tex").read_text()
    full = (helpers.FIGURES / "table_lasso_coef_full.tex").read_text()
    for text in (short, full):
        assert not re.search(r"\b(gklas|gkat|gbaup)\\_\d", text)  # no raw identifier
    assert full.count("\\\\") >= short.count("\\\\")
    cv = pd.read_csv(helpers.FIGURES / "lasso_cv.csv")
    assert list(cv.columns) == ["C", "mean_auc", "se_auc", "mean_nonzero"]
    assert len(cv) == 10 and cv["C"].is_monotonic_increasing


def test_requirements_pin_every_package_with_an_exact_version():
    lines = (helpers.ROOT / "requirements.txt").read_text().splitlines()
    specs = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    assert specs
    for spec in specs:
        assert re.fullmatch(r"[A-Za-z0-9_.-]+==\d+(\.\d+)*", spec), spec
    names = {spec.split("==")[0].lower() for spec in specs}
    assert {"numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "matplotlib"} <= names


def test_report_headline_numbers_match_metrics_csv():
    # The headline table of figures/report.md is written by stage 05 from the same frame as
    # metrics.csv, so the text cannot drift from the numbers
    text = (helpers.FIGURES / "report.md").read_text(encoding="utf-8")
    metrics = pd.read_csv(helpers.FIGURES / "metrics.csv")
    row = metrics[
        (metrics["model"] == "lasso") & (metrics["split"] == "test") & (metrics["label"] == "y")
    ]
    row = row.iloc[0]
    line = next(
        x for x in text.splitlines() if x.startswith(f"| {helpers.MODEL_LABELS['lasso']} |")
    )
    cells = [c.strip() for c in line.strip("|").split("|")]
    for cell, key in zip(
        cells[1:5], ["capture_5", "capture_10", "roc_auc", "avg_precision"], strict=True
    ):
        expected = report.format_interval(row[key], row[f"{key}_lo"], row[f"{key}_hi"])
        assert cell == expected, key
    hit, lift = report.hit_rate_and_lift(
        row["capture_10"], row["positives"], row["n"], row["base_rate"]
    )
    assert cells[5] == f"{100 * hit:.1f}%" and cells[6] == f"{lift:.2f}"
    assert text.endswith("\n") and "\r" not in text


def test_main_gap_table_is_four_pairs_of_the_full_table():
    """The main-text gap table holds the four headline pairs of label y, in order, and each row
    repeats (name and cells) the matching 'Test, first PV 2024-2025' row of the full table."""
    full = (helpers.FIGURES / "table_model_gaps.tex").read_text().splitlines()
    main = (helpers.FIGURES / "table_model_gaps_main.tex").read_text().splitlines()
    rows = [line for line in main if line.endswith("\\\\") and not line.startswith("Gap")]
    pairs = [
        ("lasso", "register_lookup"),
        ("lasso", "nbr_share"),
        ("lasso", "roof_yield"),
        ("mlp", "lasso"),
    ]
    names = [
        report.latex_escape(f"{helpers.MODEL_LABELS[a]} minus {helpers.MODEL_LABELS[b]}")
        for a, b in pairs
    ]
    assert [row.split(" & ")[0] for row in rows] == names
    prefix = "Test, first PV 2024-2025 & "
    full_rows = [line.removeprefix(prefix) for line in full if line.startswith(prefix)]
    for row in rows:
        assert row in full_rows


def test_backtest_table_has_no_pv_up_to_its_cutoff_and_the_right_labels():
    """Leakage guard of the second backtest: pool at T = 2019-12-31, label window 2020-2021."""
    table = load("backtest_table.parquet")
    first = helpers.first_pv_date(load("pv_fr.parquet"))
    assert not table.duplicated("egid").any()
    assert set(table["cutoff"]) == {helpers.BACKTEST_CUTOFF} and set(table["split"]) == {"bt_train"}
    assert set(table["y"].unique()) <= {0, 1} and table["y_2024"].isna().all()
    assert not (helpers.lookup_first_pv(table["egid"], first) <= pd.Timestamp("2019-12-31")).any()
    positives = table[table["y"] == 1]
    dates = helpers.lookup_first_pv(positives["egid"], first)
    assert ((dates > pd.Timestamp("2019-12-31")) & (dates <= pd.Timestamp("2021-12-31"))).all()
    # Every adopter of the window is in the table or was excluded by the pool rules, never both
    in_window = (first > pd.Timestamp("2019-12-31")) & (first <= pd.Timestamp("2021-12-31"))
    assert len(positives) <= int(in_window.sum())


def test_backtest_table_has_the_columns_of_the_model_table_and_no_heating():
    table = load("backtest_table.parquet")
    assert table.columns.tolist() == load("model_table.parquet").columns.tolist()
    assert not set(HEATING_COLUMNS) & set(table.columns)
    assert not any(c.startswith(helpers.HEATING_PREFIXES) for c in table.columns)


def test_backtest_scores_cover_the_2021_pool_once_per_model():
    scores = load("backtest_scores.parquet")
    table = load("model_table.parquet")
    pool = table.loc[table["split"] == "train", "egid"]
    models = {"roof_yield", "nbr_share", "register_lookup", "lasso", *helpers.ABLATION_VARIANTS}
    assert set(scores["model"]) == models
    assert not scores.duplicated(["model", "egid"]).any()
    assert len(scores) == len(models) * len(pool)
    for _, part in scores.groupby("model"):
        assert set(part["egid"]) == set(pool)
    assert scores["score"].notna().all()
    assert scores.equals(scores.sort_values(["model", "egid"]).reset_index(drop=True))
