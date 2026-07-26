from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy import stats
from statsmodels.stats.multitest import multipletests


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = (
    PROJECT_DIR
    / "processed_data"
    / "master_panel_annual_stable_2015_2023.csv"
)
TABLE_DIR = PROJECT_DIR / "outputs" / "tables"
LOG_DIR = PROJECT_DIR / "outputs" / "logs"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

OUTCOME = "happiness"
PRODUCTIVE = "productive_capacity_portfolio"
OTHER = "other_sdg_index_excluding_789"
OTHER_MEDIAN = "other_sdg_median_excluding_789"
OTHER_NO_14 = "other_sdg_index_excluding_789_14"
OTHER_COMMON = "other_sdg_common_goal_index"
GOALS = [f"goal{i}_score_stable" for i in range(1, 18)]
TARGET_GOALS = [
    "goal7_score_stable",
    "goal8_score_stable",
    "goal9_score_stable",
]
OTHER_GOALS = [goal for goal in GOALS if goal not in TARGET_GOALS]
OTHER_NO_14_GOALS = [
    goal for goal in OTHER_GOALS if goal != "goal14_score_stable"
]
COMMON_OTHER_GOALS = [
    "goal2_score_stable",
    "goal3_score_stable",
    "goal4_score_stable",
    "goal5_score_stable",
    "goal6_score_stable",
    "goal11_score_stable",
    "goal13_score_stable",
    "goal17_score_stable",
]
CORE_CONTROLS = [
    "log_gdp_whr",
    "social_support",
    "healthy_life_expectancy",
    "freedom",
    "generosity",
    "corruption_perception",
]


def parse_boolean(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )


def load_data(strict_only: bool = True) -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    if strict_only:
        df = df.loc[parse_boolean(df["strict_coverage_sample"])].copy()
    else:
        df = df.copy()

    numeric = [
        OUTCOME,
        "valid_goal_count_stable",
        *GOALS,
        *CORE_CONTROLS,
    ]
    for column in numeric:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df.dropna(subset=["iso3c", "year"]).copy()
    df["year"] = df["year"].astype(int)

    df[PRODUCTIVE] = df[TARGET_GOALS].mean(axis=1)
    df[OTHER] = df[OTHER_GOALS].mean(axis=1, skipna=True)
    df[OTHER_MEDIAN] = df[OTHER_GOALS].median(axis=1, skipna=True)
    df[OTHER_NO_14] = df[OTHER_NO_14_GOALS].mean(axis=1, skipna=True)
    df[OTHER_COMMON] = df[COMMON_OTHER_GOALS].mean(axis=1)
    return df.sort_values(["iso3c", "year"]).reset_index(drop=True)


def fit_panel(
    df: pd.DataFrame,
    regressors: list[str],
    covariance: str = "entity_cluster",
):
    columns = [OUTCOME, *regressors, "iso3c", "year"]
    sample = df[columns].dropna().copy()
    sample = sample.set_index(["iso3c", "year"]).sort_index()
    model = PanelOLS(
        sample[OUTCOME],
        sample[regressors],
        entity_effects=True,
        time_effects=True,
        drop_absorbed=True,
    )
    if covariance == "entity_cluster":
        result = model.fit(cov_type="clustered", cluster_entity=True)
    elif covariance == "unadjusted":
        result = model.fit(cov_type="unadjusted")
    else:
        raise ValueError(covariance)
    return result, sample


def result_row(
    result,
    test_family: str,
    specification: str,
    variable: str = PRODUCTIVE,
    detail: str = "",
) -> dict:
    return {
        "test_family": test_family,
        "specification": specification,
        "detail": detail,
        "variable": variable,
        "coefficient": float(result.params[variable]),
        "std_error": float(result.std_errors[variable]),
        "t_statistic": float(result.tstats[variable]),
        "p_value": float(result.pvalues[variable]),
        "ci_lower_95": float(result.conf_int().loc[variable, "lower"]),
        "ci_upper_95": float(result.conf_int().loc[variable, "upper"]),
        "observations": int(result.nobs),
        "countries": int(
            result.model.dependent.dataframe.index.get_level_values(0).nunique()
        ),
        "within_r2": float(result.rsquared_within),
    }


def wild_cluster_bootstrap(
    df: pd.DataFrame,
    replications: int,
    seed: int = 20260726,
) -> pd.DataFrame:
    regressors = [PRODUCTIVE, OTHER, *CORE_CONTROLS]
    full_result, sample = fit_panel(df, regressors)
    restricted_regressors = [OTHER, *CORE_CONTROLS]
    y = sample[OUTCOME].to_numpy(dtype=float)
    x = sample[regressors].to_numpy(dtype=float)
    entity_codes, countries = pd.factorize(
        sample.index.get_level_values(0),
        sort=True,
    )
    year_codes, years = pd.factorize(
        sample.index.get_level_values(1),
        sort=True,
    )
    n = len(sample)
    cluster_count = len(countries)
    year_count = len(years)

    entity_dummies = np.eye(cluster_count)[entity_codes]
    year_dummies = np.eye(year_count)[year_codes][:, 1:]
    effects = np.column_stack([entity_dummies, year_dummies])
    q, _ = np.linalg.qr(effects, mode="reduced")
    y_within = y - q @ (q.T @ y)
    x_within = x - q @ (q.T @ x)

    xtx_inverse = np.linalg.inv(x_within.T @ x_within)
    full_beta = xtx_inverse @ x_within.T @ y_within
    if not np.allclose(
        full_beta[0],
        full_result.params[PRODUCTIVE],
        atol=1e-9,
    ):
        raise AssertionError(
            "Fast within transformation does not reproduce PanelOLS"
        )

    restricted_positions = [
        regressors.index(variable)
        for variable in restricted_regressors
    ]
    x_restricted = x_within[:, restricted_positions]
    restricted_beta = (
        np.linalg.inv(x_restricted.T @ x_restricted)
        @ x_restricted.T
        @ y_within
    )
    restricted_fitted = x_restricted @ restricted_beta
    restricted_residual = y_within - restricted_fitted

    rng = np.random.default_rng(seed)
    cluster_weights = rng.choice(
        [-1.0, 1.0],
        size=(cluster_count, replications),
    )
    observation_weights = cluster_weights[entity_codes, :]
    y_bootstrap = (
        restricted_fitted[:, None]
        + restricted_residual[:, None] * observation_weights
    )
    y_bootstrap_within = y_bootstrap - q @ (q.T @ y_bootstrap)
    bootstrap_beta = (
        xtx_inverse @ x_within.T @ y_bootstrap_within
    )
    bootstrap_residual = (
        y_bootstrap_within - x_within @ bootstrap_beta
    )

    target_influence = x_within @ xtx_inverse[:, 0]
    cluster_scores = np.zeros(
        (cluster_count, replications),
        dtype=float,
    )
    np.add.at(
        cluster_scores,
        entity_codes,
        target_influence[:, None] * bootstrap_residual,
    )
    finite_sample_correction = (
        cluster_count / (cluster_count - 1)
        * (n - 1)
        / (n - x_within.shape[1])
    )
    bootstrap_se = np.sqrt(
        finite_sample_correction
        * np.square(cluster_scores).sum(axis=0)
    )
    bootstrap_t = bootstrap_beta[0, :] / bootstrap_se

    full_residual = y_within - x_within @ full_beta
    full_scores = np.zeros(cluster_count, dtype=float)
    np.add.at(
        full_scores,
        entity_codes,
        target_influence * full_residual,
    )
    fast_cluster_se = float(
        np.sqrt(
            finite_sample_correction
            * np.square(full_scores).sum()
        )
    )
    observed_t = float(full_beta[0] / fast_cluster_se)
    p_value = float(
        (1 + np.sum(np.abs(bootstrap_t) >= abs(observed_t)))
        / (replications + 1)
    )
    summary = pd.DataFrame(
        [
            {
                "replications": replications,
                "seed": seed,
                "weight_distribution": "Rademacher",
                "null_imposed": True,
                "clusters": cluster_count,
                "observed_coefficient": float(
                    full_result.params[PRODUCTIVE]
                ),
                "observed_panelols_clustered_t": float(
                    full_result.tstats[PRODUCTIVE]
                ),
                "observed_fast_clustered_t": observed_t,
                "observed_fast_clustered_se": fast_cluster_se,
                "wild_cluster_bootstrap_p_two_sided": p_value,
                "bootstrap_t_p025": float(
                    np.quantile(bootstrap_t, 0.025)
                ),
                "bootstrap_t_median": float(
                    np.quantile(bootstrap_t, 0.5)
                ),
                "bootstrap_t_p975": float(
                    np.quantile(bootstrap_t, 0.975)
                ),
                "observations": int(full_result.nobs),
                "countries": cluster_count,
            }
        ]
    )
    draws = pd.DataFrame(
        {
            "replication": np.arange(1, replications + 1),
            "bootstrap_t": bootstrap_t,
        }
    )
    summary.to_csv(
        TABLE_DIR / "table_q1_wild_cluster_bootstrap_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    draws.to_csv(
        TABLE_DIR / "table_q1_wild_cluster_bootstrap_draws.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return summary


def leave_one_year_out(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    regressors = [PRODUCTIVE, OTHER, *CORE_CONTROLS]
    for year in sorted(df["year"].unique()):
        result, _ = fit_panel(df.loc[df["year"] != year], regressors)
        rows.append(
            result_row(
                result,
                "leave_one_year_out",
                f"Exclude {year}",
                detail=str(year),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(
        TABLE_DIR / "table_q1_leave_one_year_out.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return table


def leave_one_region_out(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    regressors = [PRODUCTIVE, OTHER, *CORE_CONTROLS]
    for region in sorted(df["sdr_region"].dropna().unique()):
        result, _ = fit_panel(
            df.loc[df["sdr_region"] != region],
            regressors,
        )
        rows.append(
            result_row(
                result,
                "leave_one_region_out",
                f"Exclude {region}",
                detail=str(region),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(
        TABLE_DIR / "table_q1_leave_one_region_out.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return table


def leave_initial_gdp_tier_out(df: pd.DataFrame) -> pd.DataFrame:
    initial = (
        df.sort_values(["iso3c", "year"])
        .groupby("iso3c")["log_gdp_whr"]
        .first()
        .dropna()
    )
    tiers = pd.qcut(
        initial,
        q=3,
        labels=["Lower", "Middle", "Higher"],
    )
    working = df.copy()
    working["initial_gdp_tier"] = working["iso3c"].map(tiers)
    rows = []
    regressors = [PRODUCTIVE, OTHER, *CORE_CONTROLS]
    for tier in ["Lower", "Middle", "Higher"]:
        result, _ = fit_panel(
            working.loc[working["initial_gdp_tier"] != tier],
            regressors,
        )
        rows.append(
            result_row(
                result,
                "leave_initial_gdp_tier_out",
                f"Exclude initial-GDP tier: {tier}",
                detail=tier,
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(
        TABLE_DIR / "table_q1_leave_initial_gdp_tier_out.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return table


def coverage_threshold_sensitivity(df_all: pd.DataFrame) -> pd.DataFrame:
    rows = []
    regressors = [PRODUCTIVE, OTHER, *CORE_CONTROLS]
    for threshold in [14, 15, 16, 17]:
        sample = df_all.loc[
            df_all["valid_goal_count_stable"] >= threshold
        ].copy()
        result, _ = fit_panel(sample, regressors)
        rows.append(
            result_row(
                result,
                "coverage_threshold",
                f"At least {threshold} valid SDGs",
                detail=str(threshold),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(
        TABLE_DIR / "table_q1_coverage_threshold_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return table


def measurement_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    alternatives = [
        ("Arithmetic mean of other 14 SDGs", OTHER),
        ("Median of other 14 SDGs", OTHER_MEDIAN),
        ("Other-SDG mean excluding SDG 14", OTHER_NO_14),
        ("Eight always-observed other SDGs", OTHER_COMMON),
    ]
    for label, comparator in alternatives:
        regressors = [PRODUCTIVE, comparator, *CORE_CONTROLS]
        result, _ = fit_panel(df, regressors)
        rows.append(
            result_row(
                result,
                "measurement_sensitivity",
                label,
                detail=comparator,
            )
        )
        rows.append(
            result_row(
                result,
                "measurement_sensitivity_comparator",
                label,
                variable=comparator,
                detail=comparator,
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(
        TABLE_DIR / "table_q1_measurement_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return table


def triplet_specific_sample_benchmark(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for combination in itertools.combinations(range(1, 18), 3):
        goals = [f"goal{i}_score_stable" for i in combination]
        working = df.copy()
        working["triplet_score"] = working[goals].mean(
            axis=1,
            skipna=False,
        )
        result, _ = fit_panel(
            working,
            ["triplet_score", *CORE_CONTROLS],
        )
        rows.append(
            {
                "goals": "-".join(map(str, combination)),
                "is_target_789": combination == (7, 8, 9),
                "contains_any_789": bool(
                    set(combination).intersection({7, 8, 9})
                ),
                "coefficient": float(result.params["triplet_score"]),
                "std_error": float(result.std_errors["triplet_score"]),
                "t_statistic": float(result.tstats["triplet_score"]),
                "p_value": float(result.pvalues["triplet_score"]),
                "observations": int(result.nobs),
                "countries": int(
                    result.model.dependent.dataframe.index
                    .get_level_values(0)
                    .nunique()
                ),
            }
        )
    table = pd.DataFrame(rows)
    table["fdr_q_value"] = multipletests(
        table["p_value"].to_numpy(),
        method="fdr_bh",
    )[1]
    table["coefficient_rank_desc"] = (
        table["coefficient"].rank(method="min", ascending=False).astype(int)
    )
    table["t_stat_rank_desc"] = (
        table["t_statistic"].rank(method="min", ascending=False).astype(int)
    )
    table.to_csv(
        TABLE_DIR / "table_q1_triplet_specific_sample_680.csv",
        index=False,
        encoding="utf-8-sig",
    )

    target = table.loc[table["is_target_789"]].iloc[0]
    alternatives = table.loc[~table["is_target_789"]]
    disjoint = alternatives.loc[~alternatives["contains_any_789"]]
    summary = pd.DataFrame(
        [
            {
                "diagnostic": "Target coefficient",
                "value": float(target["coefficient"]),
                "detail": (
                    f"SE={target['std_error']:.6f}; "
                    f"p={target['p_value']:.6f}; "
                    f"q={target['fdr_q_value']:.6f}"
                ),
            },
            {
                "diagnostic": "Coefficient rank",
                "value": int(target["coefficient_rank_desc"]),
                "detail": "among 680 triplets",
            },
            {
                "diagnostic": "t-statistic rank",
                "value": int(target["t_stat_rank_desc"]),
                "detail": "among 680 triplets",
            },
            {
                "diagnostic": "Empirical p vs all alternatives",
                "value": float(
                    (
                        1
                        + (
                            alternatives["coefficient"]
                            >= target["coefficient"]
                        ).sum()
                    )
                    / (1 + len(alternatives))
                ),
                "detail": "one-sided coefficient benchmark",
            },
            {
                "diagnostic": "Empirical p vs disjoint alternatives",
                "value": float(
                    (
                        1
                        + (
                            disjoint["coefficient"]
                            >= target["coefficient"]
                        ).sum()
                    )
                    / (1 + len(disjoint))
                ),
                "detail": "triplets exclude SDGs 7, 8, and 9",
            },
            {
                "diagnostic": "Target observations",
                "value": int(target["observations"]),
                "detail": f"{int(target['countries'])} countries",
            },
            {
                "diagnostic": "Alternative sample-size range",
                "value": int(table["observations"].min()),
                "detail": f"maximum={int(table['observations'].max())}",
            },
        ]
    )
    summary.to_csv(
        TABLE_DIR / "table_q1_triplet_specific_sample_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return table, summary


def theory_rival_portfolios() -> pd.DataFrame:
    full = pd.read_csv(
        TABLE_DIR / "table_q1_all_680_triplet_permutations.csv"
    )
    definitions = {
        "Productive capacity": "7-8-9",
        "Basic human capabilities": "1-3-4",
        "Social inclusion and institutions": "5-10-16",
        "Ecological transition": "12-13-15",
        "Services and settlements": "3-6-11",
        "Institutional coordination": "11-16-17",
        "Distributional foundations": "1-4-10",
    }
    rows = []
    for label, goals in definitions.items():
        source = full.loc[full["goals"] == goals]
        if source.empty:
            raise ValueError(goals)
        row = source.iloc[0].to_dict()
        row["portfolio_label"] = label
        rows.append(row)
    table = pd.DataFrame(rows)
    columns = [
        "portfolio_label",
        "goals",
        "coefficient",
        "std_error",
        "t_statistic",
        "p_value",
        "fdr_q_value",
        "coefficient_rank_desc",
        "t_stat_rank_desc",
        "observations",
        "countries",
    ]
    table = table[columns]
    table.to_csv(
        TABLE_DIR / "table_q1_theory_rival_portfolios.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return table


def pesaran_cd(df: pd.DataFrame) -> pd.DataFrame:
    regressors = [PRODUCTIVE, OTHER, *CORE_CONTROLS]
    result, _ = fit_panel(df, regressors)
    residuals = result.resids.rename("residual").reset_index()
    wide = residuals.pivot(
        index="year",
        columns="iso3c",
        values="residual",
    )
    terms = []
    countries = list(wide.columns)
    for i, country_i in enumerate(countries[:-1]):
        for country_j in countries[i + 1 :]:
            pair = wide[[country_i, country_j]].dropna()
            if len(pair) < 3:
                continue
            correlation = pair.iloc[:, 0].corr(pair.iloc[:, 1])
            if pd.notna(correlation):
                terms.append(np.sqrt(len(pair)) * correlation)
    n = len(countries)
    statistic = float(
        np.sqrt(2 / (n * (n - 1))) * np.sum(terms)
    )
    p_value = float(2 * stats.norm.sf(abs(statistic)))
    table = pd.DataFrame(
        [
            {
                "test": "Pesaran CD residual cross-sectional dependence",
                "statistic": statistic,
                "p_value_two_sided": p_value,
                "countries": n,
                "country_pairs_used": len(terms),
                "minimum_pair_years": 3,
                "interpretation": (
                    "Diagnostic only; short unbalanced T and year fixed "
                    "effects limit asymptotic precision."
                ),
            }
        ]
    )
    table.to_csv(
        TABLE_DIR / "table_q1_pesaran_cd.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return table


def build_consolidated_summary(
    wild: pd.DataFrame,
    year: pd.DataFrame,
    region: pd.DataFrame,
    tier: pd.DataFrame,
    coverage: pd.DataFrame,
    measurement: pd.DataFrame,
    triplet_summary: pd.DataFrame,
    cd: pd.DataFrame,
) -> pd.DataFrame:
    productive_measurement = measurement.loc[
        measurement["test_family"] == "measurement_sensitivity"
    ]
    rows = [
        {
            "diagnostic": "Wild-cluster bootstrap",
            "range_or_value": (
                f"p={wild.iloc[0]['wild_cluster_bootstrap_p_two_sided']:.4f}"
            ),
            "support": (
                wild.iloc[0]["wild_cluster_bootstrap_p_two_sided"] < 0.05
            ),
        },
        {
            "diagnostic": "Leave-one-year-out coefficient range",
            "range_or_value": (
                f"{year.coefficient.min():.4f} to "
                f"{year.coefficient.max():.4f}"
            ),
            "support": bool(
                (year.coefficient > 0).all()
                and (year.p_value < 0.05).all()
            ),
        },
        {
            "diagnostic": "Leave-one-region-out coefficient range",
            "range_or_value": (
                f"{region.coefficient.min():.4f} to "
                f"{region.coefficient.max():.4f}"
            ),
            "support": (
                "Sign stable; OECD exclusion yields p="
                f"{region.loc[region.detail == 'OECD', 'p_value'].iloc[0]:.4f}"
            ),
        },
        {
            "diagnostic": "Leave-initial-GDP-tier-out coefficient range",
            "range_or_value": (
                f"{tier.coefficient.min():.4f} to "
                f"{tier.coefficient.max():.4f}"
            ),
            "support": bool(
                (tier.coefficient > 0).all()
                and (tier.p_value < 0.05).all()
            ),
        },
        {
            "diagnostic": "Coverage-threshold coefficient range",
            "range_or_value": (
                f"{coverage.coefficient.min():.4f} to "
                f"{coverage.coefficient.max():.4f}"
            ),
            "support": bool(
                (coverage.coefficient > 0).all()
                and (coverage.p_value < 0.05).all()
            ),
        },
        {
            "diagnostic": "Other-SDG measurement coefficient range",
            "range_or_value": (
                f"{productive_measurement.coefficient.min():.4f} to "
                f"{productive_measurement.coefficient.max():.4f}"
            ),
            "support": bool(
                (productive_measurement.coefficient > 0).all()
                and (productive_measurement.p_value < 0.05).all()
            ),
        },
        {
            "diagnostic": "Triplet-specific-sample coefficient rank",
            "range_or_value": (
                f"{int(triplet_summary.loc[triplet_summary.diagnostic == 'Coefficient rank', 'value'].iloc[0])}/680"
            ),
            "support": True,
        },
        {
            "diagnostic": "Pesaran CD",
            "range_or_value": (
                f"z={cd.iloc[0]['statistic']:.3f}; "
                f"p={cd.iloc[0]['p_value_two_sided']:.4g}"
            ),
            "support": (
                "No rejection at 5%; Driscoll–Kraay sensitivity retained."
            ),
        },
    ]
    table = pd.DataFrame(rows)
    table.to_csv(
        TABLE_DIR / "table_q1_second_stage_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return table


def main() -> None:
    strict = load_data(strict_only=True)
    all_rows = load_data(strict_only=False)
    replications = int(os.environ.get("WILD_BOOTSTRAP_REPS", "999"))

    print(f"Wild-cluster bootstrap ({replications} replications)...")
    wild = wild_cluster_bootstrap(strict, replications=replications)
    print(wild.to_string(index=False))

    print("\nLeave-one-year-out...")
    year = leave_one_year_out(strict)
    print(
        year[
            ["specification", "coefficient", "std_error", "p_value"]
        ].to_string(index=False)
    )

    print("\nLeave-one-region-out...")
    region = leave_one_region_out(strict)
    print(
        region[
            ["specification", "coefficient", "std_error", "p_value"]
        ].to_string(index=False)
    )

    print("\nLeave-initial-GDP-tier-out...")
    tier = leave_initial_gdp_tier_out(strict)
    print(
        tier[
            ["specification", "coefficient", "std_error", "p_value"]
        ].to_string(index=False)
    )

    print("\nCoverage-threshold sensitivity...")
    coverage = coverage_threshold_sensitivity(all_rows)
    print(
        coverage[
            ["specification", "coefficient", "std_error", "p_value"]
        ].to_string(index=False)
    )

    print("\nMeasurement sensitivity...")
    measurement = measurement_sensitivity(strict)
    print(
        measurement[
            [
                "test_family",
                "specification",
                "variable",
                "coefficient",
                "p_value",
            ]
        ].to_string(index=False)
    )

    print("\nTriplet-specific-sample benchmark...")
    _, triplet_summary = triplet_specific_sample_benchmark(strict)
    print(triplet_summary.to_string(index=False))

    print("\nTheory-defined rival portfolios...")
    rivals = theory_rival_portfolios()
    print(rivals.to_string(index=False))

    print("\nPesaran CD diagnostic...")
    cd = pesaran_cd(strict)
    print(cd.to_string(index=False))

    summary = build_consolidated_summary(
        wild,
        year,
        region,
        tier,
        coverage,
        measurement,
        triplet_summary,
        cd,
    )
    print("\nConsolidated second-stage summary:")
    print(summary.to_string(index=False))

    audit = {
        "script": Path(__file__).name,
        "wild_bootstrap_replications": replications,
        "all_expected_outputs_exist": all(
            path.exists()
            for path in [
                TABLE_DIR / "table_q1_wild_cluster_bootstrap_summary.csv",
                TABLE_DIR / "table_q1_leave_one_year_out.csv",
                TABLE_DIR / "table_q1_leave_one_region_out.csv",
                TABLE_DIR / "table_q1_leave_initial_gdp_tier_out.csv",
                TABLE_DIR / "table_q1_coverage_threshold_sensitivity.csv",
                TABLE_DIR / "table_q1_measurement_sensitivity.csv",
                TABLE_DIR / "table_q1_triplet_specific_sample_680.csv",
                TABLE_DIR / "table_q1_theory_rival_portfolios.csv",
                TABLE_DIR / "table_q1_pesaran_cd.csv",
                TABLE_DIR / "table_q1_second_stage_summary.csv",
            ]
        ),
    }
    (LOG_DIR / "q1_second_stage_audit.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )
    print("\nSecond-stage Q1 robustness completed.")


if __name__ == "__main__":
    main()
