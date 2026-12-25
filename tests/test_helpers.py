"""Unit tests for code/helpers.py, on small synthetic frames (no committed data needed).

They guard the methodological properties the results rest on, which SPEC.md makes part of
acceptance test 1: the pool and the labels are leak-free (no building with PV on or before the
cut-off; a label window that is open at the start and closed at the end), the neighbour share
counts only installations dated up to the cut-off, features are fitted on the training split only
and never contain heating or identifier columns, and cross-validation and bootstrap resampling
keep municipalities (groups) whole and are reproducible. The ranking metric, the register lookup
baseline, the feature groups and the report text are checked as well.

Drafted with an AI assistant, see docs/ai_log.md.
"""

import helpers
import numpy as np
import pandas as pd
import pytest
from helpers import (
    ABLATION_VARIANTS,
    FEATURE_GROUPS,
    apply_features,
    build_pool,
    capture_at_k,
    cluster_bootstrap_indices,
    cutoff_table,
    feature_groups,
    first_pv_date,
    fit_features,
    grid_cell,
    grouped_cv,
    has_pv_by,
    heat_source_group,
    make_label,
    neighbour_pv_share,
    pool_status,
    register_lookup_scores,
)
from sklearn.metrics import roc_auc_score


def test_capture_perfect_ranking_at_base_rate():
    """capture_at_k is 1 when the top-k share holds every adopter."""
    y = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    score = [0.9, 0.8, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]
    assert capture_at_k(y, score, 0.2) == 1.0


def test_capture_worst_ranking():
    y = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    score = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    assert capture_at_k(y, score, 0.2) == 0.0


def test_capture_k_one_is_one():
    assert capture_at_k([0, 1, 0, 1, 0], [0.3, 0.1, 0.9, 0.2, 0.5], 1) == 1.0


def test_capture_mixed_example():
    # ranking by score: idx 2 (0), idx 0 (1), idx 4 (0), idx 1 (1), idx 3 (0)
    y = [1, 1, 0, 0, 0]
    score = [0.8, 0.4, 0.9, 0.1, 0.5]
    # top ceil(0.4 * 5) = 2 -> idx 2, 0 -> one of two positives
    assert capture_at_k(y, score, 0.4) == 0.5
    # top ceil(0.8 * 5) = 4 -> idx 2, 0, 4, 1 -> both positives
    assert capture_at_k(y, score, 0.8) == 1.0


def test_capture_ties_broken_by_original_order():
    """Tied scores are ranked in input order, so the metric is deterministic."""
    y = [0, 1, 0, 1]
    score = [1.0, 1.0, 1.0, 1.0]
    assert capture_at_k(y, score, 0.5) == 0.5  # top two are idx 0, 1
    y2 = [1, 0, 0, 1]
    assert capture_at_k(y2, score, 0.25) == 0.5  # top one is idx 0


def test_capture_length_mismatch():
    with pytest.raises(ValueError):
        capture_at_k([1, 0, 0], [0.1, 0.2], 0.5)


@pytest.mark.parametrize("k", [0, -0.1, 1.5])
def test_capture_bad_k(k):
    with pytest.raises(ValueError):
        capture_at_k([1, 0, 0], [0.3, 0.2, 0.1], k)


def test_capture_no_positives():
    with pytest.raises(ValueError):
        capture_at_k([0, 0, 0], [0.3, 0.2, 0.1], 0.5)


def make_pv():
    # Fixture: building 1 has two plants (earliest counts), building 2 has one, one has no egid
    return pd.DataFrame(
        {
            "egid": pd.array([1, 1, 2, None], dtype="Int64"),
            "start_date": pd.to_datetime(["2022-05-01", "2020-03-01", "2024-01-01", "2019-01-01"]),
        }
    )


def make_buildings(**overrides):
    # Fixture: one building that passes every pool filter; tests override one column at a time
    row = {"egid": 10, "gbauj": 1980.0, "gbaup": 8015.0, "suitable_area_m2": 50.0}
    row.update(overrides)
    return pd.DataFrame([row])


def test_first_pv_date_takes_earliest_and_drops_no_egid():
    first = first_pv_date(make_pv())
    assert list(first.index) == [1, 2]
    assert first[1] == pd.Timestamp("2020-03-01")
    assert first[2] == pd.Timestamp("2024-01-01")


def test_build_pool_keeps_clean_building():
    pool = build_pool(make_buildings(), first_pv_date(make_pv().iloc[0:0]), "2021-12-31")
    assert list(pool["egid"]) == [10]


def test_build_pool_excludes_pv_on_or_before_cutoff():
    """Leakage guard: a building with PV dated up to T (inclusive) is not at risk at T."""
    first = pd.Series([pd.Timestamp("2021-12-31")], index=[10])
    assert build_pool(make_buildings(), first, "2021-12-31").empty
    earlier = pd.Series([pd.Timestamp("2015-06-01")], index=[10])
    assert build_pool(make_buildings(), earlier, "2021-12-31").empty


def test_build_pool_keeps_pv_after_cutoff():
    """PV dated after T is the future outcome, not a reason to leave the pool."""
    first = pd.Series([pd.Timestamp("2022-01-01")], index=[10])
    assert list(build_pool(make_buildings(), first, "2021-12-31")["egid"]) == [10]


def test_build_pool_excludes_new_build_by_year():
    no_pv = pd.Series([], dtype="datetime64[ns]")
    assert build_pool(make_buildings(gbauj=2020.0), no_pv, "2021-12-31").empty
    assert not build_pool(make_buildings(gbauj=2019.0), no_pv, "2021-12-31").empty


def test_build_pool_excludes_new_build_by_period_when_year_missing():
    no_pv = pd.Series([], dtype="datetime64[ns]")
    new_period = make_buildings(gbauj=float("nan"), gbaup=8023.0)
    assert build_pool(new_period, no_pv, "2021-12-31").empty
    # Period 8023 with a known old year is not a new build
    assert not build_pool(make_buildings(gbauj=2010.0, gbaup=8023.0), no_pv, "2021-12-31").empty
    # Missing year and another period is kept
    assert not build_pool(make_buildings(gbauj=float("nan")), no_pv, "2021-12-31").empty


def test_build_pool_excludes_small_or_missing_roof():
    no_pv = pd.Series([], dtype="datetime64[ns]")
    assert build_pool(make_buildings(suitable_area_m2=19.9), no_pv, "2021-12-31").empty
    assert build_pool(make_buildings(suitable_area_m2=float("nan")), no_pv, "2021-12-31").empty
    assert not build_pool(make_buildings(suitable_area_m2=20.0), no_pv, "2021-12-31").empty


def test_pool_status_reasons_and_priority():
    no_pv = pd.Series([], dtype="datetime64[ns]")
    status = lambda **kw: pool_status(make_buildings(**kw), no_pv, "2021-12-31").iloc[0]  # noqa: E731
    assert status() == "pool"
    assert status(gbauj=2021.0) == "new_build"
    assert status(suitable_area_m2=float("nan")) == "no_roof"
    assert status(suitable_area_m2=5.0) == "small_roof"
    # New build wins over a missing roof, no roof wins over nothing else
    assert status(gbauj=2021.0, suitable_area_m2=float("nan")) == "new_build"
    # A PV on or before the cut-off wins over everything
    first = pd.Series([pd.Timestamp("2021-12-31")], index=[10])
    both = make_buildings(gbauj=2021.0, suitable_area_m2=5.0)
    assert pool_status(both, first, "2021-12-31").iloc[0] == "has_pv"


def test_make_label_start_exclusive_end_inclusive():
    """Window (T, T + 2 years]: PV dated exactly T is not a new adoption; on the end date it is."""
    first = pd.Series(
        pd.to_datetime(["2021-12-31", "2022-01-01", "2023-12-31", "2024-01-01"]),
        index=[1, 2, 3, 4],
    )
    label = make_label([1, 2, 3, 4, 5], first, "2021-12-31", "2023-12-31")
    assert list(label) == [0, 1, 1, 0, 0]
    assert label.dtype.kind == "i"


# Neighbour share: points on a line (metres), point 0 is the one under test
LINE = np.array([[0.0, 0.0], [60.0, 0.0], [100.0, 0.0], [100.1, 0.0], [500.0, 0.0]])


def test_neighbours_exclude_self_and_include_radius_boundary():
    """A building is not its own neighbour; the radius is inclusive."""
    count, share = neighbour_pv_share(LINE, np.array([True, True, True, True, False]), 100)
    # point 0: points 1 and 2 (exactly 100 m) are neighbours, point 3 (100.1 m) is not
    assert count[0] == 2
    assert share[0] == 1.0
    # the isolated point has no neighbour
    assert count[4] == 0


def test_share_is_zero_without_neighbours():
    count, share = neighbour_pv_share(LINE, np.ones(5, dtype=bool), 0.05)
    assert (count == 0).all()
    assert (share == 0.0).all()


def test_own_pv_does_not_count():
    """The feature must not contain the building's own PV status (it would leak the label)."""
    # two points, only the first has PV: the first sees no PV, the second sees one of one
    xy = np.array([[0.0, 0.0], [10.0, 0.0]])
    count, share = neighbour_pv_share(xy, np.array([True, False]), 50)
    assert count.tolist() == [1, 1]
    assert share.tolist() == [0.0, 1.0]


def test_share_is_a_fraction_of_neighbours():
    # point 0 has three neighbours within 100 m (30, 40 and 100 m), one with PV
    xy = np.array([[0.0, 0.0], [30.0, 0.0], [0.0, 40.0], [60.0, 80.0]])
    count, share = neighbour_pv_share(xy, np.array([False, True, False, False]), 100)
    assert count[0] == 3
    assert share[0] == pytest.approx(1 / 3)


def test_identical_coordinates_are_neighbours():
    xy = np.array([[5.0, 5.0], [5.0, 5.0], [900.0, 900.0]])
    count, share = neighbour_pv_share(xy, np.array([False, True, False]), 1)
    assert count.tolist() == [1, 1, 0]
    assert share.tolist() == [1.0, 0.0, 0.0]


def test_neighbour_pv_dated_at_cutoff_counts_and_after_does_not():
    """Leakage guard (SPEC.md acceptance test 1): the share ignores installations after T."""
    cutoff = "2021-12-31"
    pv = pd.DataFrame(
        {
            "egid": [2, 3],
            "start_date": pd.to_datetime(["2021-12-31", "2022-01-01"]),
        }
    )
    first = first_pv_date(pv)
    egids = pd.Series([1, 2, 3])
    has_pv = has_pv_by(egids, first, cutoff)
    assert has_pv.tolist() == [False, True, False]
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    count, share = neighbour_pv_share(xy, has_pv, 50)
    # building 1 sees building 2 (dated T, counted) and building 3 (T + 1 day, not counted)
    assert count[0] == 2
    assert share[0] == 0.5


def make_cutoff_inputs():
    # Fixture: four buildings; 2 has PV exactly at T, 4 and 1 adopt after T (4 on the first day),
    # 3 adopts only after the label window. Municipality 2 has no tariff row.
    buildings = pd.DataFrame(
        {
            "egid": [1, 2, 3, 4],
            "ggdenr": [1, 1, 2, 1],
            "gkode": [0.0, 10.0, 5000.0, 0.0],
            "gkodn": [0.0, 0.0, 5000.0, 10.0],
            "gbauj": [1980.0, 1990.0, 1970.0, 1985.0],
            **{
                c: 1.0
                for c in helpers.TABLE_FEATURES
                if c not in ("suitable_area_m2", "gbaup", "gkat", "gklas")
            },
            "suitable_area_m2": 50.0,
            "gbaup": 8015.0,
            "gkat": 1020.0,
            "gklas": 1110.0,
        }
    )
    pv = pd.DataFrame(
        {
            "egid": [2, 4, 1, 3],
            "start_date": pd.to_datetime(["2019-12-31", "2020-01-01", "2020-06-01", "2022-03-01"]),
        }
    )
    tariffs = pd.DataFrame(
        {"bfs_nr": [1, 1, 2], "year": [2020, 2021, 2021], "total": [20.0, 22.0, 24.0]}
    )
    return buildings, first_pv_date(pv), tariffs


def test_cutoff_table_pool_label_and_columns():
    buildings, first, tariffs = make_cutoff_inputs()
    table = cutoff_table(buildings, first, tariffs, "2019-12-31", "bt_train")
    # Pool: building 2 (PV dated T) is out; the others are at risk
    assert table["egid"].tolist() == [1, 3, 4]
    # Label window (T, T + 2 years]: 1 and 4 adopt inside it, 3 only after it
    assert table["y"].tolist() == [1, 0, 1]
    assert (table["cutoff"] == "2019-12-31").all() and (table["split"] == "bt_train").all()
    assert table["y_2024"].isna().all()  # the one-year label exists for the test split only
    assert table.columns.tolist()[:5] == ["egid", "cutoff", "split", "y", "y_2024"]
    assert not table.duplicated("egid").any()


def test_cutoff_table_neighbour_share_ignores_pv_after_the_cutoff():
    """Leakage guard: building 1 sees 2 (PV dated T) and 4 (PV one day after T, not counted)."""
    buildings, first, tariffs = make_cutoff_inputs()
    table = cutoff_table(buildings, first, tariffs, "2019-12-31", "bt_train").set_index("egid")
    assert table.loc[1, "nbr_n_100"] == 2
    assert table.loc[1, "nbr_pv_share_100"] == 0.5
    assert table.loc[4, "nbr_pv_share_100"] == 0.5  # building 4 sees 1 (not counted) and 2
    assert table.loc[3, "nbr_n_250"] == 0 and table.loc[3, "nbr_pv_share_250"] == 0.0


def test_cutoff_table_tariff_of_next_year_and_canton_median_fill():
    buildings, first, tariffs = make_cutoff_inputs()
    table = cutoff_table(buildings, first, tariffs, "2019-12-31", "bt_train").set_index("egid")
    assert table.loc[1, "tariff_total"] == 20.0 and table.loc[1, "tariff_filled"] == 0
    # Municipality 2 has no 2020 row: canton median of 2020 (one row, 20.0), deviation 0
    assert table.loc[3, "tariff_total"] == 20.0 and table.loc[3, "tariff_filled"] == 1
    assert table["tariff_dev"].tolist() == [0.0, 0.0, 0.0]


def test_cutoff_table_one_year_label_only_for_the_test_split():
    buildings, first, tariffs = make_cutoff_inputs()
    table = cutoff_table(buildings, first, tariffs, "2019-12-31", "test")
    # First year (2020): 4 (2020-01-01) and 1 (2020-06-01) adopt, 3 does not
    assert table["y_2024"].tolist() == [1, 0, 1]
    assert str(table["y_2024"].dtype) == "Int64"


def make_model_table(n=1200, seed=0):
    """Small synthetic model table with the columns the feature builder reads."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "egid": np.arange(n),
            "yield_kwh": rng.uniform(1000, 50000, n),
            "suitable_area_m2": rng.uniform(20, 300, n),
            "roof_area_m2": rng.uniform(300, 400, n),
            "best_class": rng.choice([3.0, 4.0, 5.0], n),
            "gkat": rng.choice([1020, 1030, 1040], n),
            "gklas": rng.choice([1110.0, 1121.0, 1130.0], n, p=[0.6, 0.38, 0.02]),
            "gbaup": rng.choice([8011.0, 8012.0], n),
            "garea": rng.uniform(40, 200, n),
            "gastw": rng.integers(1, 5, n).astype(float),
            "ganzwhg": rng.integers(1, 8, n).astype(float),
            "nbr_n_100": rng.integers(0, 30, n),
            "nbr_pv_share_100": rng.uniform(0, 1, n),
            "nbr_n_250": rng.integers(0, 100, n),
            "nbr_pv_share_250": rng.uniform(0, 1, n),
            "tariff_dev": rng.choice([0.0, 0.5, -0.5], n),
        }
    )
    df.loc[:9, "gastw"] = np.nan
    df.loc[10:19, "garea"] = np.nan
    df.loc[20:29, "ganzwhg"] = np.nan
    df.loc[30:39, "gklas"] = np.nan
    return df


def test_features_standardised_on_train_and_complete():
    train = make_model_table()
    params = fit_features(train)
    x = apply_features(train, params)
    assert not x.isna().any().any()
    assert np.allclose(x.mean(), 0, atol=1e-9)
    assert np.allclose(x.std(ddof=0), 1)
    assert {"gklas_other", "gklas_missing", "dwellings_missing", "floors_missing"} <= set(x.columns)
    assert "dwellings_4plus" in x.columns and "yield_d1" in x.columns


def test_features_use_train_parameters_only():
    """Standardisation and decile bins come from the training split; test data cannot move them."""
    train = make_model_table()
    test = make_model_table(seed=1)
    test["yield_kwh"] = 1e6  # far above the train range
    params = fit_features(train)
    x = apply_features(test, params)
    # Values above the train range land in the top decile bin
    assert (x["yield_d10"] > 0).all()
    assert x["yield_d1"].min() == x["yield_d1"].max()


def test_features_drop_constant_column_and_group_rare_levels():
    train = make_model_table()
    train["tariff_dev"] = 0.0
    params = fit_features(train)
    x = apply_features(train, params)
    assert "tariff_dev" not in x.columns
    # gklas 1130 is rare (under 500 rows), so it has no level of its own
    assert "gklas_1130" not in x.columns


def test_features_have_no_forbidden_or_heating_columns():
    """Ids, labels, raw coordinates, municipality number, raw tariff level and heating
    columns never reach the main model (location enters only through derived features)."""
    train = make_model_table()
    x = apply_features(train, fit_features(train))
    forbidden = {"egid", "cutoff", "split", "y", "y_2024", "ggdenr", "gkode", "gkodn"}
    forbidden |= {"tariff_total", "tariff_filled"}
    assert not forbidden & set(x.columns)
    assert not any(c.startswith(("genh", "gwaer", "heat")) for c in x.columns)
    with pytest.raises(ValueError):
        fit_features(train.assign(genh1=7400))
    params = fit_features(train)
    with pytest.raises(ValueError):
        apply_features(train.assign(gwaerzh1=7500), params)


def test_grouped_cv_never_splits_a_group():
    """Folds are grouped by municipality, so validation never shares a group with fitting."""
    groups = np.repeat(np.arange(23), np.arange(1, 24))  # 23 groups of unequal size
    folds = grouped_cv(groups, n_splits=5)
    assert len(folds) == 5
    seen = []
    for fit, val in folds:
        assert not set(groups[fit]) & set(groups[val])
        assert len(set(fit) | set(val)) == len(groups)
        seen.append(set(groups[val]))
    # Each group is in the validation part of exactly one fold
    assert sum(len(s) for s in seen) == 23
    assert set.union(*seen) == set(groups)


def test_cluster_bootstrap_is_reproducible_and_seed_dependent():
    """Same seed, same resamples (reproducible intervals); another seed gives others."""
    groups = np.repeat(np.arange(30), 3)
    a = cluster_bootstrap_indices(groups, 5, seed=0)
    b = cluster_bootstrap_indices(groups, 5, seed=0)
    c = cluster_bootstrap_indices(groups, 5, seed=1)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert any(not np.array_equal(x, y) for x, y in zip(a, c, strict=True))
    assert len(a) == 5


def test_cluster_bootstrap_draws_whole_groups_k_times():
    """The resampling unit is the group: its rows enter together, as often as it was drawn."""
    groups = np.repeat(np.arange(20), np.arange(1, 21))  # groups of unequal size
    sizes = np.bincount(groups)
    for idx in cluster_bootstrap_indices(groups, 10, seed=3):
        counts = np.bincount(groups[idx], minlength=20)
        times_drawn = counts / sizes
        # Each group appears an integer number of times its size, in total 20 draws
        assert np.array_equal(times_drawn, times_drawn.astype(int))
        assert times_drawn.sum() == 20
        # Each row of a group is repeated exactly as often as the group was drawn
        rows = np.bincount(idx, minlength=len(groups))
        assert np.array_equal(rows, times_drawn.astype(int)[groups])
        # Ascending order: copies of a row are adjacent
        assert np.all(np.diff(idx) >= 0)


def add_heating(df, seed=1):
    """Add the heating columns the sensitivity run reads to a synthetic model table."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["heat_source"] = rng.choice(["oil", "gas", "heat_pump", "missing"], len(df))
    out["heat_updated_after"] = rng.integers(0, 2, len(df))
    out["heat_date_missing"] = rng.integers(0, 2, len(df))
    return out


def test_main_path_still_refuses_heating_columns_in_the_extended_table():
    """The headline model rejects heating columns even when the table carries them."""
    train = add_heating(make_model_table())
    # Without `extra`, any heating column raises, including the new ones
    with pytest.raises(ValueError):
        fit_features(train)
    params = fit_features(
        train.drop(columns=["heat_source", "heat_updated_after", "heat_date_missing"])
    )
    with pytest.raises(ValueError):
        apply_features(train, params)


def test_sensitivity_path_accepts_only_the_named_heating_columns():
    """The heating sensitivity run opts in by name; raw register columns stay refused."""
    train = add_heating(make_model_table())
    names = ["heat_source", "heat_updated_after", "heat_date_missing"]
    params = fit_features(train, extra=names)
    x = apply_features(train, params)
    assert {"heat_source_oil", "heat_source_gas", "heat_updated_after"} <= set(x.columns)
    main = apply_features(train.drop(columns=names), fit_features(train.drop(columns=names)))
    # The main columns are unchanged by the extra block
    assert np.allclose(x[main.columns].to_numpy(), main.to_numpy())
    assert x.shape[1] == main.shape[1] + 4 + 2
    # A raw register column is refused even on the sensitivity path
    with pytest.raises(ValueError):
        fit_features(train.assign(genh1=7530), extra=names)
    with pytest.raises(ValueError):
        apply_features(train.assign(gwaerzh1=7430), params)
    # Only the listed names are accepted as extras
    with pytest.raises(ValueError):
        fit_features(train, extra=["genh1"])


def test_heat_source_group_maps_codes():
    codes = pd.Series(
        [7501, 7511, 7513, 7530, 7520, 7542, 7560, 7582, 7500, 7598, 7570, 7550, None]
    )
    expected = [
        "heat_pump",
        "heat_pump",
        "heat_pump",
        "oil",
        "gas",
        "wood",
        "electricity",
        "district",
        "none",
        "undetermined",
        "other",
        "other",
        "missing",
    ]
    assert heat_source_group(codes).tolist() == expected


def test_grid_cell_floors_to_the_cell_corner():
    # Points inside one 500 m cell share a corner; the lower and left edges belong to the cell
    cx, cy = grid_cell(
        [2575000.0, 2575499.9, 2575500.0, 2574999.9],
        [1180000.0, 1180499.9, 1180000.0, 1180250.0],
        500,
    )
    assert list(cx) == [2575000.0, 2575000.0, 2575500.0, 2574500.0]
    assert list(cy) == [1180000.0, 1180000.0, 1180000.0, 1180000.0]
    # A 1,000 m grid merges neighbouring 500 m cells
    cx, cy = grid_cell([2575000.0, 2575500.0], [1180000.0, 1180500.0], 1000)
    assert list(cx) == [2575000.0, 2575000.0] and list(cy) == [1180000.0, 1180000.0]


# --- Register lookup baseline and feature groups ---


def _lookup_train():
    """Train pool: class 1110 x period 8011 is large (rate 0.20), 8012 small (1 of 2), class
    1121 has two periods, and 1130 x missing period exists."""
    rows = (
        [(1110.0, 8011.0, 1)] * 200 + [(1110.0, 8011.0, 0)] * 800
        + [(1110.0, 8012.0, 1)] * 1 + [(1110.0, 8012.0, 0)] * 1
        + [(1121.0, 8011.0, 0)] * 100 + [(1121.0, 8012.0, 1)] * 10
        + [(1130.0, np.nan, 1)] * 5 + [(1130.0, np.nan, 0)] * 15
        + [(np.nan, 8011.0, 1)] * 3 + [(np.nan, 8011.0, 0)] * 7
    )  # fmt: skip
    return pd.DataFrame(rows, columns=["gklas", "gbaup", "y"])


def test_lookup_large_cell_is_close_to_its_raw_rate():
    train = _lookup_train()
    df = pd.DataFrame({"gklas": [1110.0], "gbaup": [8011.0]})
    score = register_lookup_scores(train, df)
    assert isinstance(score, np.ndarray) and score.dtype == float
    assert abs(score[0] - 0.20) < 0.01


def test_lookup_smooths_a_small_cell_toward_its_class_rate():
    """The cell 1110 x 8012 has 1 adopter in 2: raw 0.5, smoothed to about the class rate."""
    train = _lookup_train()
    base = train["y"].mean()
    in_class = train[train["gklas"] == 1110.0]
    class_rate = (in_class["y"].sum() + 50 * base) / (len(in_class) + 50)
    cell_rate = (1 + 50 * class_rate) / (2 + 50)
    score = register_lookup_scores(train, pd.DataFrame({"gklas": [1110.0], "gbaup": [8012.0]}))
    assert score[0] == pytest.approx(cell_rate)
    assert abs(score[0] - class_rate) < 0.02 and score[0] < 0.5


def test_lookup_unseen_cell_gets_the_class_rate_and_unseen_class_gets_base():
    train = _lookup_train()
    base = train["y"].mean()
    sub = train[train["gklas"] == 1121.0]
    class_rate = (sub["y"].sum() + 50 * base) / (len(sub) + 50)
    df = pd.DataFrame({"gklas": [1121.0, 9999.0], "gbaup": [8013.0, 8011.0]})
    score = register_lookup_scores(train, df)
    assert score[0] == pytest.approx(class_rate)  # unseen period within a known class
    assert score[1] == pytest.approx(base)  # unseen class


def test_lookup_missing_values_are_their_own_level_and_df_needs_no_label():
    train = _lookup_train()
    df = pd.DataFrame({"gklas": [1130.0, np.nan, np.nan], "gbaup": [np.nan, 8011.0, 8012.0]})
    assert "y" not in df.columns
    score = register_lookup_scores(train, df)
    base = train["y"].mean()
    # 1130 x missing period is a cell of its own (5 adopters of 20), not the base or a class mean
    sub = train[train["gklas"] == 1130.0]
    class_rate = (5 + 50 * base) / (20 + 50)
    assert score[0] == pytest.approx((5 + 50 * class_rate) / (20 + 50))
    # missing class is a class: its cell 8011 has 3 of 10; an unseen period gets the class rate
    miss = (3 + 50 * base) / (10 + 50)
    assert score[1] == pytest.approx((3 + 50 * miss) / (10 + 50))
    assert score[2] == pytest.approx(miss)
    assert len(sub) == 20


def test_lookup_k_is_the_declared_constant_and_is_not_tuned():
    assert helpers.LOOKUP_SMOOTHING == 50
    train = _lookup_train()
    df = train[["gklas", "gbaup"]]
    assert np.array_equal(
        register_lookup_scores(train, df), register_lookup_scores(train, df, k=50)
    )
    other = register_lookup_scores(train, df, k=5)
    assert not np.array_equal(other, register_lookup_scores(train, df))


def test_feature_groups_cover_every_feature_column_exactly_once():
    train = make_model_table()
    columns = fit_features(train)["columns"]
    groups = feature_groups(columns)
    assert list(groups) == list(FEATURE_GROUPS)
    assert sorted(c for cols in groups.values() for c in cols) == sorted(columns)
    assert groups["neighbours"] == ["nbr_pv_share_100", "nbr_pv_share_250", "log1p_nbr_n_250"]
    # Input order is kept inside a group
    assert groups["roof"][:2] == ["yield_d1", "yield_d2"]


def test_feature_groups_raise_on_unassigned_or_doubly_assigned_columns(monkeypatch):
    with pytest.raises(ValueError, match="mystery"):
        feature_groups(["dwellings_1", "mystery"])
    monkeypatch.setitem(FEATURE_GROUPS, "tariff", ("tariff_dev", "floors"))
    with pytest.raises(ValueError, match="floors"):
        feature_groups(["floors"])


def test_ablation_variants_are_the_declared_group_sets():
    assert list(ABLATION_VARIANTS) == [
        "register", "register_roof", "register_roof_nbr",
        "minus_period", "minus_type", "minus_roof", "minus_neighbours",
    ]  # fmt: skip
    assert ABLATION_VARIANTS["register"] == ("type", "period")
    assert ABLATION_VARIANTS["register_roof_nbr"] == ("type", "period", "roof", "neighbours")
    everything = set(FEATURE_GROUPS)
    for dropped in ["period", "type", "roof", "neighbours"]:
        assert set(ABLATION_VARIANTS[f"minus_{dropped}"]) == everything - {dropped}
    columns = fit_features(make_model_table())["columns"]
    kept = helpers.ablation_columns(columns, "minus_period")
    assert kept and not any(c.startswith("gbaup_") for c in kept)
    groups = feature_groups(columns)
    register = set(groups["type"] + groups["period"])
    assert helpers.ablation_columns(columns, "register") == [c for c in columns if c in register]


def _synthetic_lasso_data(n=300, p=6, n_groups=10):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(n, p))
    y = (x[:, 0] + 0.5 * rng.normal(size=n) > 0.8).astype(int)
    groups = rng.integers(0, n_groups, size=n)
    return x, y, groups


def test_lasso_cv_same_for_one_and_two_workers():
    """The parallel CV table does not depend on the number of workers and matches a serial loop."""
    x, y, groups = _synthetic_lasso_data()
    folds = grouped_cv(groups, n_splits=5)
    c_grid = np.logspace(-2, 0, 4)
    one = helpers.lasso_cv(x, y, folds, c_grid, n_jobs=1)
    two = helpers.lasso_cv(x, y, folds, c_grid, n_jobs=2)
    pd.testing.assert_frame_equal(one, two, check_exact=True)
    assert list(one.columns) == ["C", "mean_auc", "se_auc", "mean_nonzero"]
    assert np.array_equal(one["C"].to_numpy(), c_grid)
    rows = []
    for c in c_grid:  # the serial loop of the notebook before parallelisation
        aucs, nonzero = [], []
        for fit, val in folds:
            m = helpers.fit_lasso(x[fit], y[fit], c)
            aucs.append(roc_auc_score(y[val], m.decision_function(x[val])))
            nonzero.append(int((m.coef_ != 0).sum()))
        rows.append(
            {
                "C": c,
                "mean_auc": np.mean(aucs),
                "se_auc": np.std(aucs, ddof=1) / np.sqrt(len(aucs)),
                "mean_nonzero": np.mean(nonzero),
            }
        )
    pd.testing.assert_frame_equal(one, pd.DataFrame(rows), check_exact=True)


def test_fit_lasso_many_keeps_input_order():
    x, y, _ = _synthetic_lasso_data()
    specs = [(x, y, 0.5), (x[:, :3], y, 0.05), (x, y, 0.01)]
    models = helpers.fit_lasso_many(specs, n_jobs=2)
    assert len(models) == len(specs)
    for model, (xi, yi, c) in zip(models, specs, strict=True):
        serial = helpers.fit_lasso(xi, yi, c)
        assert model.C == c
        assert np.array_equal(model.coef_, serial.coef_)
        assert np.array_equal(model.intercept_, serial.intercept_)


def _two_metrics(y, score):
    return {"capture_10": capture_at_k(y, score, 0.10), "roc_auc": roc_auc_score(y, score)}


def test_bootstrap_metrics_equals_serial_loop():
    rng = np.random.default_rng(2)
    n = 400
    groups = rng.integers(0, 25, size=n)
    y = (rng.random(n) < 0.15).astype(int)
    score = y * 0.5 + rng.random(n)
    reps = cluster_bootstrap_indices(groups, 23, seed=0)
    names = ["capture_10", "roc_auc"]
    values = [_two_metrics(y[idx], score[idx]) for idx in reps]
    serial = {m: np.array([v[m] for v in values]) for m in names}
    for n_jobs in (1, 2):
        got = helpers.bootstrap_metrics(y, score, reps, _two_metrics, names, n_jobs=n_jobs)
        assert list(got) == names
        for m in names:
            assert np.array_equal(got[m], serial[m])
