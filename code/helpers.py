"""Shared, unit-tested logic of the pipeline (stages 02 to 05).

Every function is pure: DataFrames and arrays in, values out, no file access
except the path constants below. Sections, in file order:

- Metric: `capture_at_k` (share of adopters in the top k of a ranking; stages 04, 05).
- Pool and label (stage 03): `first_pv_date`, `lookup_first_pv`, `pool_status`,
  `build_pool`, `make_label`, `has_pv_by`, and `cutoff_table` (the model-table rows of one
  cut-off). All share one rule: a PV start date
  <= cut-off T means "already has PV"; a later one is the outcome.
- Neighbour feature (stage 03): `neighbour_pv_share`.
- Feature matrix (stage 04): `fit_features` learns encodings and standardisation
  on the train rows only, `apply_features` applies them to any rows. Heating
  columns are refused except in the heating sensitivity run (`extra`).
- Resampling and space: `grouped_cv` (folds by municipality, stage 04),
  `cluster_bootstrap_indices` (bootstrap by municipality, stage 05), `grid_cell`
  (stages 04 and 05).
- Register lookup baseline (stage 04): `register_lookup_scores`.
- Feature groups (stages 04, 05, report): `FEATURE_GROUPS`, `feature_groups`,
  `ABLATION_VARIANTS` (LASSO refits on subsets of groups).
- Label tables for output: `MODEL_LABELS` and the register code lists (`GKAT_LABELS`,
  `GKLAS_LABELS`, `GBAUP_LABELS`, `FEATURE_LABELS`), read by `code/report.py`, which holds
  the text and table formatting (`feature_label`, `latex_escape`, `format_interval`,
  `thousands`) and the results report (`build_report`).

Dates: a cut-off T is the last day of a year; a label window is (T, T + 2 years].
Drafted with an AI assistant, see docs/ai_log.md.
"""

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

# Folders, resolved from this file so that the code works from any working directory
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

N_JOBS = -1  # worker processes of the parallel helpers below: all available cores

# Cut-off T of each split and label horizon (see SPEC.md): train labels cover 2022-2023,
# test labels 2024-2025
CUTOFFS = {"train": "2021-12-31", "test": "2023-12-31"}
HORIZON_YEARS = 2
# Cut-off of the second backtest (stage 03, split "bt_train"): labels cover 2020-2021
BACKTEST_CUTOFF = "2019-12-31"

# Pool rules (see `pool_status`): minimum suitable roof area in m2, minimum roof class
# counted as suitable (roof file classes, 3 and above), and the two new-build tests
MIN_SUITABLE_ROOF_M2 = 20
SUITABLE_CLASS_MIN = 3
NEW_BUILD_FROM_YEAR = 2020
NEW_BUILD_PERIOD_CODE = 8023  # register construction period "after 2015" (GBAUP)


def capture_at_k(y, score, k):
    """Share of all positives captured in the top fraction k of the ranking.

    Observations are ranked by `score` descending. The top `ceil(k * n)` are
    selected, and the result is the number of positives (y == 1) among them
    divided by the number of positives overall. Ties are broken by original
    order (stable sort), so the result is deterministic. A random ranking
    gives k in expectation.

    `y` and `score` are array-likes of equal length; 0 < k <= 1.
    Raises ValueError on unequal lengths, k outside (0, 1], or no positives.
    """
    y = np.asarray(y)
    score = np.asarray(score)
    if y.shape != score.shape or y.ndim != 1:
        raise ValueError("y and score must be 1-D arrays of equal length")
    if not 0 < k <= 1:
        raise ValueError("k must be in (0, 1]")
    positives = y == 1
    n_pos = int(positives.sum())
    if n_pos == 0:
        raise ValueError("y has no positives")
    n_top = math.ceil(k * len(y))
    order = np.argsort(-score, kind="stable")
    return float(positives[order[:n_top]].sum() / n_pos)


def first_pv_date(pv):
    """Earliest PV start date per building.

    `pv` is a DataFrame with columns `egid` and `start_date`. Plants without an
    egid or without a start date are dropped (they cannot be dated or linked
    to a building). Returns a Series indexed by egid, named `first_pv_date`.
    """
    dated = pv.dropna(subset=["egid", "start_date"])
    first = dated.groupby("egid")["start_date"].min()
    first.name = "first_pv_date"
    return first


def lookup_first_pv(egids, first_pv):
    """First PV date for each id in `egids` (NaT if the building has no PV).

    `first_pv` is the output of `first_pv_date`. Returns a datetime Series with
    the same index as `egids`.
    """
    egids = pd.Series(egids)
    dates = first_pv.reindex(egids.to_numpy()).to_numpy()
    return pd.Series(dates, index=egids.index)


def pool_status(buildings, first_pv, cutoff):
    """Why each building is in or out of the pool at the cut-off.

    `buildings` and `first_pv` are as in `build_pool`. Returns a Series (same
    index) with one of: "has_pv", "new_build", "no_roof", "small_roof", "pool".
    A building gets the first reason that applies, in this order: PV start date
    <= cutoff (a PV dated exactly on the cut-off counts, one dated after does
    not); new build (known year >= 2020, or period 8023 with the year missing);
    no roof record (suitable_area_m2 missing); suitable roof under 20 m2.
    """
    cutoff = pd.Timestamp(cutoff)
    first = lookup_first_pv(buildings["egid"], first_pv)
    has_pv = first <= cutoff
    new_year = buildings["gbauj"] >= NEW_BUILD_FROM_YEAR
    new_period = (buildings["gbaup"] == NEW_BUILD_PERIOD_CODE) & buildings["gbauj"].isna()
    new_build = new_year | new_period
    area = buildings["suitable_area_m2"]
    status = pd.Series("pool", index=buildings.index)
    # Assign in reverse priority so that the highest-priority reason overwrites the others
    status[area < MIN_SUITABLE_ROOF_M2] = "small_roof"
    status[area.isna()] = "no_roof"
    status[new_build] = "new_build"
    status[has_pv] = "has_pv"
    return status


def build_pool(buildings, first_pv, cutoff):
    """Buildings that can still adopt at the cut-off date.

    `buildings` has one row per building with columns `egid`, `gbauj`
    (construction year, may be missing), `gbaup` (construction period code)
    and `suitable_area_m2` (missing if the building has no roof record).
    `first_pv` is the output of `first_pv_date`. A building stays in the pool
    if all three hold (see `pool_status`):
    (a) it has no PV start date <= cutoff,
    (b) it is not a new build: not (gbauj >= 2020), and not (gbaup == 8023
        with gbauj missing),
    (c) suitable_area_m2 >= 20 (a missing value fails this test).
    """
    status = pool_status(buildings, first_pv, cutoff)
    return buildings[status == "pool"].copy()


def make_label(egids, first_pv, start, end):
    """Adoption label: 1 if the building's first PV start date is in (start, end].

    `start` is exclusive and `end` is inclusive (for cut-off T: start = T and
    end = T + 2 years). Only the first PV counts, so a building that had PV
    before `start` gets 0 (it is outside the pool anyway), as does a building
    without any PV. `egids` is a Series (or array-like) of building ids; the
    result is an integer Series with the same index.
    """
    egids = pd.Series(egids)
    first = lookup_first_pv(egids, first_pv)
    adopted = (first > pd.Timestamp(start)) & (first <= pd.Timestamp(end))
    return adopted.astype(int)


def has_pv_by(egids, first_pv, cutoff):
    """True where the building's first PV start date is <= cutoff (boolean array).

    The same rule as in `build_pool`: a PV dated exactly on the cut-off counts,
    one dated after it does not. Buildings without PV give False.
    """
    first = lookup_first_pv(egids, first_pv)
    return (first <= pd.Timestamp(cutoff)).to_numpy()


def neighbour_pv_share(xy, has_pv, radius):
    """Number of neighbours and share of them with PV, per point.

    `xy` is an (n, 2) array of coordinates in metres, `has_pv` a boolean array
    of length n, `radius` in metres. The neighbours of a point are all OTHER
    points at distance <= radius (the point itself is excluded; a different
    point at identical coordinates is a neighbour). Returns `(count, share)`:
    `count` is an integer array, `share` a float array with the fraction of the
    neighbours whose `has_pv` is True, and 0.0 when there is no neighbour.
    """
    xy = np.asarray(xy, dtype=float)
    has_pv = np.asarray(has_pv, dtype=bool)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(has_pv) != len(xy):
        raise ValueError("xy must be (n, 2) and has_pv of length n")
    # Count the points within the radius of each point, among all points and among PV points
    # only (two k-d tree queries); a point is inside its own ball when it is in the tree
    n_all = cKDTree(xy).query_ball_point(xy, radius, return_length=True)
    n_pv = cKDTree(xy[has_pv]).query_ball_point(xy, radius, return_length=True)
    # Remove the point itself (always in the first tree, in the second only if it has PV)
    count = np.asarray(n_all, dtype=np.int64) - 1
    n_pv = np.asarray(n_pv, dtype=np.int64) - has_pv
    share = np.divide(n_pv, count, out=np.zeros(len(xy)), where=count > 0)
    return count, share


# Columns of `model_table` taken from the population table (`cutoff_table`)
TABLE_FEATURES = [
    "yield_kwh",
    "suitable_area_m2",
    "roof_area_m2",
    "best_class",
    "n_surfaces",
    "gkat",
    "gklas",
    "gbaup",
    "garea",
    "gastw",
    "ganzwhg",
]
NEIGHBOUR_RADII = (100, 250)


def cutoff_table(buildings, first_pv, tariffs, cutoff, split):
    """Model-table rows of one cut-off: pool, label, neighbour and tariff features.

    `buildings` is the population table (`buildings_clean`), `first_pv` the output of
    `first_pv_date`, `tariffs` the municipality x year table with columns `bfs_nr`, `year`,
    `total`. The rows are the pool of `build_pool` at `cutoff`. Columns, in order: `egid`,
    `cutoff`, `split`, `y` (first PV in (T, T + 2 years]), `y_2024` (Int64, all missing unless
    `split == "test"`, then first PV in the first year only), the register and roof features
    (`TABLE_FEATURES`), `nbr_n_R` and `nbr_pv_share_R` for R = 100 and 250 m (PV dated <= T,
    counted over all population buildings, not only the pool), `ggdenr`, `gkode`, `gkodn`,
    and the tariff of year T + 1 (`tariff_total`, `tariff_filled`, `tariff_dev`; a municipality
    without a tariff row gets the canton median of that year, the median over the municipality
    rows). Row order follows `buildings`; the caller sorts.
    """
    start = pd.Timestamp(cutoff)
    end = start + pd.DateOffset(years=HORIZON_YEARS)
    pool = build_pool(buildings, first_pv, cutoff)
    part = pool[["egid", "ggdenr", "gkode", "gkodn"] + TABLE_FEATURES].copy()
    part.insert(1, "cutoff", cutoff)
    part.insert(2, "split", split)
    part.insert(3, "y", make_label(pool["egid"], first_pv, start, end))
    # Robustness label: first PV in the first year only (test split only)
    part["y_2024"] = pd.array([pd.NA] * len(part), dtype="Int64")
    if split == "test":
        end_one_year = start + pd.DateOffset(years=1)
        part["y_2024"] = make_label(pool["egid"], first_pv, start, end_one_year).astype("Int64")
    # Neighbour PV share: PV dated <= T, measured on all population buildings (not only the pool)
    has_pv = has_pv_by(buildings["egid"], first_pv, cutoff)
    xy = buildings[["gkode", "gkodn"]].to_numpy()
    nbr = pd.DataFrame({"egid": buildings["egid"]})
    for radius in NEIGHBOUR_RADII:
        nbr[f"nbr_n_{radius}"], nbr[f"nbr_pv_share_{radius}"] = neighbour_pv_share(
            xy, has_pv, radius
        )
    part = part.merge(nbr, on="egid", how="left", validate="one_to_one")
    # Tariff known at T: the price of year T + 1; missing municipalities get the canton median
    canton_median = tariffs.groupby("year")["total"].median()
    tariff_year = start.year + 1
    price = tariffs[tariffs["year"] == tariff_year].set_index("bfs_nr")["total"]
    part["tariff_total"] = part["ggdenr"].map(price)
    part["tariff_filled"] = part["tariff_total"].isna().astype(int)
    part["tariff_total"] = part["tariff_total"].fillna(canton_median[tariff_year])
    part["tariff_dev"] = (part["tariff_total"] - canton_median[tariff_year]).round(3)
    neighbour_columns = ["nbr_n_100", "nbr_pv_share_100", "nbr_n_250", "nbr_pv_share_250"]
    order = (
        ["egid", "cutoff", "split", "y", "y_2024"]
        + TABLE_FEATURES
        + neighbour_columns
        + ["ggdenr", "gkode", "gkodn"]
        + ["tariff_total", "tariff_filled", "tariff_dev"]
    )
    return part[order]


# Columns of `model_table` that are not model inputs: ids, the municipality (`ggdenr`, used
# only as a grouping key), coordinates (`gkode`, `gkodn`), labels, split markers, and the raw
# tariff level and fill flag (only the deviation `tariff_dev` is used). Heating columns are
# excluded separately, by prefix (`HEATING_PREFIXES`), because they leak the outcome (SPEC.md).
NOT_FEATURES = [
    "egid", "cutoff", "split", "y", "y_2024", "ggdenr", "gkode", "gkodn",
    "tariff_total", "tariff_filled",
]  # fmt: skip
HEATING_PREFIXES = ("genh", "gwaer", "heat")
# The only heating columns that may enter a model, and only through the explicit `extra`
# argument of `fit_features` (heating sensitivity run, see docs/decisions.md). A heating
# record dated after the cut-off reveals the outcome, so such a run is an upper bound.
HEATING_EXTRA_CATEGORICAL = ["heat_source"]
HEATING_EXTRA_FLAGS = ["heat_updated_after", "heat_date_missing"]
HEATING_EXTRA_ALL = HEATING_EXTRA_CATEGORICAL + HEATING_EXTRA_FLAGS
# Register codes of the main heating's energy source (GENH1, wording from the register's
# code list) grouped into coarse sources. Codes not listed here map to "other".
HEAT_SOURCE_CODES = {
    7500: "none",
    7501: "heat_pump",  # air
    7510: "heat_pump",  # geothermal (generic), probe 7511, coil 7512
    7511: "heat_pump",
    7512: "heat_pump",
    7513: "heat_pump",  # water
    7520: "gas",
    7530: "oil",
    7540: "wood",  # generic, logs 7541, pellets 7542, chips 7543
    7541: "wood",
    7542: "wood",
    7543: "wood",
    7560: "electricity",
    7580: "district",  # generic, high 7581 and low 7582 temperature
    7581: "district",
    7582: "district",
    7598: "undetermined",
}  # fmt: skip
MIN_LEVEL_ROWS = 500  # building types (gklas) with fewer train rows are grouped as "other"
N_YIELD_BINS = 10


def _level_name(value):
    """Level of a numeric categorical as text for column names: 1020.0 -> "1020"."""
    return str(int(value))


def heat_source_group(genh1):
    """Coarse heating source of each GENH1 code (Series in, Series of str out).

    heat_pump (air, geothermal, water), oil, gas, wood, electricity, district,
    none, undetermined, other (waste heat, solar thermal, other); a missing code
    gives "missing".
    """
    codes = pd.Series(genh1)
    group = codes.map(HEAT_SOURCE_CODES).fillna("other")
    group[codes.isna()] = "missing"
    return group


def _raw_features(df, params):
    """Unstandardised feature columns of `df`, using the levels and fills in `params`.

    Decile edges, categorical levels and median fills come from `params` (fitted on
    train), never from `df`. Missing values get a train-median fill plus an indicator
    column, or an indicator column of their own.
    """
    out = {}
    # Roof: yield decile dummies (end bins catch values outside the train range)
    yield_bin = np.searchsorted(params["yield_edges"], df["yield_kwh"].to_numpy(), side="right")
    for i in range(params["n_yield_bins"]):
        out[f"yield_d{i + 1}"] = (yield_bin == i).astype(float)
    log_area = np.log(df["suitable_area_m2"].to_numpy())
    out["log_suitable_area"] = log_area
    out["log_suitable_area_sq"] = log_area**2
    out["suitable_share"] = (df["suitable_area_m2"] / df["roof_area_m2"]).to_numpy()
    for level in params["best_class_levels"]:
        out[f"best_class_{_level_name(level)}"] = (df["best_class"] == level).to_numpy(float)
    # Building: dwellings in bins 1, 2, 3, 4 or more, plus missing
    dwellings = df["ganzwhg"]
    for level in [1, 2, 3]:
        out[f"dwellings_{level}"] = (dwellings == level).to_numpy(float)
    out["dwellings_4plus"] = (dwellings >= 4).to_numpy(float)
    out["dwellings_missing"] = dwellings.isna().to_numpy(float)
    for level in params["gkat_levels"]:
        out[f"gkat_{_level_name(level)}"] = (df["gkat"] == level).to_numpy(float)
    for level in params["gbaup_levels"]:
        out[f"gbaup_{_level_name(level)}"] = (df["gbaup"] == level).to_numpy(float)
    out["gbaup_missing"] = df["gbaup"].isna().to_numpy(float)
    gklas = df["gklas"]
    for level in params["gklas_levels"]:
        out[f"gklas_{_level_name(level)}"] = (gklas == level).to_numpy(float)
    known = gklas.isin(params["gklas_levels"])
    out["gklas_other"] = (~known & gklas.notna()).to_numpy(float)
    out["gklas_missing"] = gklas.isna().to_numpy(float)
    out["floors"] = df["gastw"].fillna(params["gastw_median"]).to_numpy(float)
    out["floors_missing"] = df["gastw"].isna().to_numpy(float)
    out["log_footprint"] = np.log(df["garea"].fillna(params["garea_median"]).to_numpy(float))
    out["footprint_missing"] = df["garea"].isna().to_numpy(float)
    # Neighbours and tariff
    out["nbr_pv_share_100"] = df["nbr_pv_share_100"].to_numpy(float)
    out["nbr_pv_share_250"] = df["nbr_pv_share_250"].to_numpy(float)
    out["log1p_nbr_n_250"] = np.log1p(df["nbr_n_250"].to_numpy(float))
    out["tariff_dev"] = df["tariff_dev"].to_numpy(float)
    # Heating block, only for the sensitivity run (params["extra"] is empty for the main model)
    for name in params["extra"]:
        if name in HEATING_EXTRA_CATEGORICAL:
            for level in params["extra_levels"][name]:
                out[f"{name}_{level}"] = (df[name] == level).to_numpy(float)
        else:
            out[name] = df[name].to_numpy(float)
    return pd.DataFrame(out, index=df.index)


def _check_no_forbidden(columns, extra=()):
    """Raise if a heating column is among `columns`, except the names listed in `extra`.

    A column is allowed if it is one of `extra` or one level of it (`name_level`).
    """
    bad = [
        c
        for c in columns
        if str(c).lower().startswith(HEATING_PREFIXES)
        and not any(str(c) == e or str(c).startswith(f"{e}_") for e in extra)
    ]
    if bad:
        raise ValueError(f"heating columns are not allowed as features: {bad}")


def fit_features(train, extra=None):
    """Learn everything the feature matrix needs from the train rows only.

    `train` is the train part of `model_table`. Returns a dictionary of fitted
    parameters (decile edges of the yield, category levels, medians, and the
    mean and standard deviation of every column) to pass to `apply_features`.
    Levels first seen after train get all-zero dummies (building class: the
    `gklas_other` indicator instead), and yields
    outside the train range fall in the end bins. Standardisation uses the
    population standard deviation (ddof=0). Columns that are constant on train are
    dropped. Heating columns raise an error,
    unless named in `extra` (the sensitivity run only): a list from
    `HEATING_EXTRA_ALL`; `heat_source` becomes one-hot columns (all levels kept),
    the flags enter as 0/1; all are standardised like the other columns. Any other
    heating column still raises.
    """
    extra = list(extra or [])
    unknown = [e for e in extra if e not in HEATING_EXTRA_ALL]
    if unknown:
        raise ValueError(f"not a heating extra column: {unknown}")
    _check_no_forbidden(train.columns, extra)
    # Interior decile edges of the yield; duplicates collapse so bins stay non-empty
    quantiles = np.arange(1, N_YIELD_BINS) / N_YIELD_BINS
    edges = np.unique(train["yield_kwh"].quantile(quantiles).to_numpy())
    gklas_counts = train["gklas"].value_counts()
    params = {
        "yield_edges": edges,
        "n_yield_bins": len(edges) + 1,
        "best_class_levels": sorted(train["best_class"].dropna().unique()),
        "gkat_levels": sorted(train["gkat"].dropna().unique()),
        "gbaup_levels": sorted(train["gbaup"].dropna().unique()),
        "gklas_levels": sorted(gklas_counts[gklas_counts >= MIN_LEVEL_ROWS].index),
        "gastw_median": float(train["gastw"].median()),
        "garea_median": float(train["garea"].median()),
        "extra": extra,
        "extra_levels": {
            name: sorted(train[name].dropna().unique())
            for name in extra
            if name in HEATING_EXTRA_CATEGORICAL
        },
    }
    raw = _raw_features(train, params)
    mean = raw.mean()
    std = raw.std(ddof=0)
    keep = std[std > 0].index
    params["columns"] = list(keep)
    params["mean"] = mean[keep]
    params["std"] = std[keep]
    return params


def apply_features(df, params):
    """Standardised feature matrix of `df` with the parameters fitted on train.

    Returns a float DataFrame with readable column names, same index as `df`.
    Raises if any value is missing or if a heating column is present (except the
    ones the parameters were fitted with through `extra`).
    """
    _check_no_forbidden(df.columns, params["extra"])
    raw = _raw_features(df, params)[params["columns"]]
    features = (raw - params["mean"]) / params["std"]
    _check_no_forbidden(features.columns, params["extra"])
    if features.isna().any().any():
        raise ValueError("missing values in the feature matrix")
    return features


# Pseudo-count of the register lookup baseline: fixed in advance, not tuned (docs/decisions.md)
LOOKUP_SMOOTHING = 50
_MISSING_LEVEL = -1.0  # register codes are positive, so -1 is a level of its own for "missing"


def _level_codes(series):
    """Numeric register codes as floats, with a missing value turned into its own level."""
    return pd.to_numeric(series).astype(float).fillna(_MISSING_LEVEL).to_numpy()


def register_lookup_scores(train, df, k=LOOKUP_SMOOTHING):
    """Baseline 3: train adoption rate of the building's class x construction period cell.

    `train` has the columns `gklas` (building class), `gbaup` (construction period code) and
    `y` (the train pool); `df` has `gklas` and `gbaup` and needs no label. A missing `gklas` or
    `gbaup` is a level of its own. Two-level additive smoothing with pseudo-count `k`, with
    base = mean(train.y), S = adopters and N = train buildings:
    class rate r_g = (S_g + k * base) / (N_g + k), cell rate
    r_gp = (S_gp + k * r_g) / (N_gp + k). A cell not seen in train gets its class rate, and a
    class not seen in train gets base. Returns a float array aligned with the rows of `df`.

    `k` is fixed at `LOOKUP_SMOOTHING` (50) and not tuned: it is not chosen on any split. Two
    levels (instead of one) keep the prior of a rare class from being noisy.
    """
    y = np.asarray(train["y"], dtype=float)
    base = float(y.mean())
    fit = pd.DataFrame(
        {"g": _level_codes(train["gklas"]), "p": _level_codes(train["gbaup"]), "y": y}
    )
    by_class = fit.groupby("g")["y"].agg(["sum", "count"])
    class_rate = (by_class["sum"] + k * base) / (by_class["count"] + k)
    by_cell = fit.groupby(["g", "p"])["y"].agg(["sum", "count"])
    cell_prior = class_rate.reindex(by_cell.index.get_level_values("g")).to_numpy()
    cell_rate = pd.Series(
        (by_cell["sum"].to_numpy() + k * cell_prior) / (by_cell["count"].to_numpy() + k),
        index=by_cell.index,
    )
    g_new, p_new = _level_codes(df["gklas"]), _level_codes(df["gbaup"])
    own_class = pd.Series(g_new).map(class_rate).fillna(base).to_numpy()
    cell = cell_rate.reindex(pd.MultiIndex.from_arrays([g_new, p_new])).to_numpy()
    return np.where(np.isnan(cell), own_class, cell).astype(float)


# Feature groups of the LASSO matrix (`apply_features` column names) by name prefix. Used for the
# refits on subsets of groups (stage 04) and the report. Every column must match exactly one group.
FEATURE_GROUPS = {
    "type": ("dwellings", "gkat_", "gklas_", "floors", "log_footprint", "footprint_missing"),
    "period": ("gbaup_",),
    "roof": ("yield_d", "log_suitable_area", "suitable_share", "best_class_"),
    "neighbours": ("nbr_pv_share_", "log1p_nbr_n_"),
    "tariff": ("tariff_dev",),
}
# Refits of the LASSO on subsets of groups (the full model is the existing `lasso`)
ABLATION_VARIANTS = {
    "register": ("type", "period"),
    "register_roof": ("type", "period", "roof"),
    "register_roof_nbr": ("type", "period", "roof", "neighbours"),
    **{
        f"minus_{drop}": tuple(g for g in FEATURE_GROUPS if g != drop)
        for drop in ("period", "type", "roof", "neighbours")
    },
}
ABLATION_LABELS = {
    "lasso": "Full LASSO",
    "register_lookup": "Register lookup",
    "register": "Register only",
    "register_roof": "+ roof",
    "register_roof_nbr": "+ neighbours",
    "minus_period": "Minus period",
    "minus_type": "Minus type",
    "minus_roof": "Minus roof",
    "minus_neighbours": "Minus neighbours",
}


def feature_groups(columns):
    """Group of each feature column: {group: [columns in input order]}.

    Groups and prefixes are in `FEATURE_GROUPS`. Raises ValueError if a column matches no
    group or more than one.
    """
    out = {group: [] for group in FEATURE_GROUPS}
    for column in columns:
        hits = [g for g, prefixes in FEATURE_GROUPS.items() if str(column).startswith(prefixes)]
        if len(hits) != 1:
            raise ValueError(f"column {column!r} matches {len(hits)} feature groups: {hits}")
        out[hits[0]].append(column)
    return out


def ablation_columns(columns, variant):
    """Columns of `columns` that belong to the groups of the ablation `variant`, in input order."""
    groups = feature_groups(columns)
    wanted = set(ABLATION_VARIANTS[variant])
    keep = {c for g, cols in groups.items() if g in wanted for c in cols}
    return [c for c in columns if c in keep]


def grouped_cv(groups, n_splits=5):
    """Cross-validation folds in which no group (municipality) is split.

    Used to choose the LASSO penalty: validating on unseen municipalities checks
    generalisation across places, not only across buildings.

    `groups` is an array-like with one group id per row. Returns a list of
    `(fit_index, validation_index)` pairs of positional row indices from
    `GroupKFold` (deterministic, no shuffling): each group appears in the
    validation part of exactly one fold.
    """
    groups = np.asarray(groups)
    folds = GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups)
    return list(folds)


def cluster_bootstrap_indices(groups, n_boot, seed):
    """Row indices of cluster-bootstrap replicates (whole groups drawn with replacement).

    Resampling municipalities rather than buildings keeps the dependence between
    neighbouring buildings inside each replicate.

    `groups` is an array-like with one group id per row (for example the
    municipality). Each replicate draws as many groups as there are distinct
    groups, with replacement; a group drawn k times contributes all its rows
    k times. Returns a list of `n_boot` integer arrays of positional row
    indices. Within a replicate the indices are in ascending row order, so the
    copies of a row sit next to each other and a stable sort by score breaks
    ties the same way as in the original data. Deterministic for a given seed
    (`numpy.random.default_rng`); the same call gives the same draws for any
    model scored on the same rows.
    """
    codes = pd.factorize(np.asarray(groups))[0]
    n_groups = codes.max() + 1
    rng = np.random.default_rng(seed)
    replicates = []
    for _ in range(n_boot):
        drawn = rng.integers(0, n_groups, size=n_groups)
        times_drawn = np.bincount(drawn, minlength=n_groups)
        replicates.append(np.repeat(np.arange(len(codes)), times_drawn[codes]))
    return replicates


def fit_lasso(x, y, c):
    """L1-penalised logistic regression (the LASSO of stage 04) on `x`, `y` at penalty `c`."""
    # l1_ratio=1 is the pure L1 penalty (the `penalty` argument is deprecated)
    model = LogisticRegression(
        l1_ratio=1, C=c, solver="liblinear", class_weight="balanced",
        tol=1e-5, max_iter=1000, random_state=0,
    )  # fmt: skip
    return model.fit(x, y)


def _cv_task(c, x_fit, y_fit, x_val, y_val):
    model = fit_lasso(x_fit, y_fit, c)
    return roc_auc_score(y_val, model.decision_function(x_val)), int((model.coef_ != 0).sum())


def lasso_cv(x, y, folds, c_grid, n_jobs=N_JOBS):
    """Grouped cross-validation of the LASSO over a grid of penalties, folds fitted in parallel.

    `folds` comes from `grouped_cv`. One task per (C, fold); liblinear is single-threaded, so
    there is no nested parallelism. Returns a DataFrame with one row per C, in grid order:
    `C`, `mean_auc`, `se_auc` (standard error over folds) and `mean_nonzero`. The fits do not
    depend on the number of workers, so the table is the same for any `n_jobs`.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    parts = [(x[fit], y[fit], x[val], y[val]) for fit, val in folds]
    tasks = (joblib.delayed(_cv_task)(c, *part) for c in c_grid for part in parts)
    results = joblib.Parallel(n_jobs=n_jobs)(tasks)
    n_folds = len(folds)
    rows = []
    for i, c in enumerate(c_grid):
        chunk = results[i * n_folds : (i + 1) * n_folds]
        aucs = [r[0] for r in chunk]
        n_nonzero = [r[1] for r in chunk]
        rows.append(
            {
                "C": c,
                "mean_auc": np.mean(aucs),
                "se_auc": np.std(aucs, ddof=1) / np.sqrt(len(aucs)),
                "mean_nonzero": np.mean(n_nonzero),
            }
        )
    return pd.DataFrame(rows)


def fit_lasso_many(specs, n_jobs=N_JOBS):
    """Fit several LASSOs in parallel: `specs` is a list of `(x, y, c)`, returns the fitted
    models in the same order (each identical to `fit_lasso(x, y, c)`)."""
    return joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(fit_lasso)(x, y, c) for x, y, c in specs)


def _boot_chunk(y, score, chunk, metric_fn):
    return [metric_fn(y[idx], score[idx]) for idx in chunk]


def bootstrap_metrics(y, score, replicates, metric_fn, names, n_jobs=N_JOBS):
    """Metrics of `metric_fn(y[idx], score[idx])` on every bootstrap replicate, in parallel.

    `replicates` is the list of index arrays of `cluster_bootstrap_indices` (drawn once by the
    caller, so the draws do not depend on the number of workers); `metric_fn` returns a dict
    with the keys `names`. Returns `{name: array with one value per replicate}`, in replicate
    order: the same as a serial loop over the replicates.
    """
    y, score = np.asarray(y), np.asarray(score)
    n_chunks = min(len(replicates), 8 * max(1, joblib.effective_n_jobs(n_jobs)))
    chunks = [list(c) for c in np.array_split(np.arange(len(replicates)), n_chunks) if len(c)]
    tasks = (
        joblib.delayed(_boot_chunk)(y, score, [replicates[i] for i in chunk], metric_fn)
        for chunk in chunks
    )
    values = [v for part in joblib.Parallel(n_jobs=n_jobs)(tasks) for v in part]
    return {m: np.array([v[m] for v in values]) for m in names}


def grid_cell(x, y, size):
    """Lower-left corner of the square grid cell holding each point.

    `x`, `y` are coordinates (LV95 metres) and `size` the cell side in metres.
    Returns two arrays: the corners are the coordinates floored to a multiple
    of `size`. A point on a cell's lower or left edge belongs to that cell.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.floor(x / size) * size, np.floor(y / size) * size


# Readable names of the models for tables and figures (identifiers stay in the CSV files).
# Drafted with an AI assistant, see docs/ai_log.md.
MODEL_LABELS = {
    "random": "Random",
    "roof_yield": "Roof yield",
    "nbr_share": "Neighbour PV share",
    "register_lookup": "Register lookup",
    "lasso": "LASSO",
    "mlp": "Neural net (16)",
    "mlp_wide": "Neural net (32, 16)",
    "lasso_heat_source": "LASSO + heating source",
    "lasso_heat_date": "LASSO + heating source and date",
}

# Register code lists (kodes_codes_codici.csv in the register download), wording shortened.
# GKAT: building category. GKLAS: building class. GBAUP: construction period.
# Used by `feature_label` to name one-hot columns.
GKAT_LABELS = {
    1020: "Residential only",
    1030: "Residential with ancillary use",
    1040: "Partly residential",
}
GKLAS_LABELS = {
    1110: "One dwelling",
    1121: "Two dwellings",
    1122: "Three or more dwellings",
    1130: "Communal housing",
}
GBAUP_LABELS = {
    8011: "before 1919",
    8012: "1919 to 1945",
    8013: "1946 to 1960",
    8014: "1961 to 1970",
    8015: "1971 to 1980",
    8016: "1981 to 1985",
    8017: "1986 to 1990",
    8018: "1991 to 1995",
    8019: "1996 to 2000",
    8020: "2001 to 2005",
    8021: "2006 to 2010",
    8022: "2011 to 2015",
    8023: "after 2015",
}

# Feature columns that are not one level of a categorical variable
FEATURE_LABELS = {
    "log_suitable_area": "Log suitable roof area",
    "log_suitable_area_sq": "Log suitable roof area, squared",
    "suitable_share": "Suitable share of roof area",
    "dwellings_1": "Dwelling count: 1",
    "dwellings_2": "Dwelling count: 2",
    "dwellings_3": "Dwelling count: 3",
    "dwellings_4plus": "Dwelling count: 4 or more",
    "dwellings_missing": "Dwelling count not recorded",
    "gbaup_missing": "Construction period not recorded",
    "gklas_other": "Other building class",
    "gklas_missing": "Building class not recorded",
    "floors": "Floors",
    "floors_missing": "Floors not recorded",
    "log_footprint": "Log footprint",
    "footprint_missing": "Footprint not recorded",
    "nbr_pv_share_100": "Neighbour PV share, 100 m",
    "nbr_pv_share_250": "Neighbour PV share, 250 m",
    "log1p_nbr_n_250": "Log (1 + buildings within 250 m)",
    "tariff_dev": "Tariff minus canton median",
    "heat_updated_after": "Heating record updated after cut-off",
    "heat_date_missing": "Heating record date missing",
}
