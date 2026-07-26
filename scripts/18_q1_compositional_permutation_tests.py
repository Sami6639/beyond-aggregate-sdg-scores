from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from statsmodels.stats.multitest import multipletests


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = (
    PROJECT_DIR
    / "processed_data"
    / "master_panel_annual_stable_2015_2023.csv"
)
OUTPUT_DIR = PROJECT_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
LOG_DIR = OUTPUT_DIR / "logs"

for directory in (TABLE_DIR, FIGURE_DIR, LOG_DIR):
    directory.mkdir(parents=True, exist_ok=True)


OUTCOME = "happiness"
PRODUCTIVE = "productive_capacity_portfolio"
OTHER_SDG = "other_sdg_index_excluding_789"
GOALS = [f"goal{i}_score_stable" for i in range(1, 18)]
TARGET_GOALS = [
    "goal7_score_stable",
    "goal8_score_stable",
    "goal9_score_stable",
]
OTHER_GOALS = [goal for goal in GOALS if goal not in TARGET_GOALS]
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


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    strict = parse_boolean(df["strict_coverage_sample"])
    df = df.loc[strict].copy()

    numeric = [OUTCOME, *GOALS, *CORE_CONTROLS]
    for column in numeric:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df.dropna(subset=["iso3c", "year"]).copy()
    df["year"] = df["year"].astype(int)

    df[PRODUCTIVE] = df[TARGET_GOALS].mean(axis=1)
    df["other_sdg_valid_goal_count"] = df[OTHER_GOALS].notna().sum(axis=1)
    df[OTHER_SDG] = df[OTHER_GOALS].mean(axis=1, skipna=True)
    df.loc[df["other_sdg_valid_goal_count"] < 12, OTHER_SDG] = np.nan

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
    elif covariance == "two_way_cluster":
        result = model.fit(
            cov_type="clustered",
            cluster_entity=True,
            cluster_time=True,
        )
    elif covariance == "driscoll_kraay":
        result = model.fit(cov_type="kernel", kernel="bartlett", bandwidth=2)
    else:
        raise ValueError(f"Unknown covariance estimator: {covariance}")

    return result, sample


def coefficient_row(
    result,
    variable: str,
    model_name: str,
    covariance: str,
) -> dict:
    return {
        "model": model_name,
        "covariance": covariance,
        "variable": variable,
        "coefficient": float(result.params.get(variable, np.nan)),
        "std_error": float(result.std_errors.get(variable, np.nan)),
        "t_statistic": float(result.tstats.get(variable, np.nan)),
        "p_value": float(result.pvalues.get(variable, np.nan)),
        "ci_lower_95": float(
            result.conf_int().loc[variable, "lower"]
            if variable in result.params.index
            else np.nan
        ),
        "ci_upper_95": float(
            result.conf_int().loc[variable, "upper"]
            if variable in result.params.index
            else np.nan
        ),
        "observations": int(result.nobs),
        "countries": int(
            result.model.dependent.dataframe.index.get_level_values(0).nunique()
        ),
        "within_r2": float(result.rsquared_within),
    }


def run_compositional_models(df: pd.DataFrame) -> pd.DataFrame:
    specifications = [
        ("M1: productive capacity only", [PRODUCTIVE]),
        (
            "M2: productive capacity + GDP",
            [PRODUCTIVE, "log_gdp_whr"],
        ),
        (
            "M3: productive capacity + other SDGs",
            [PRODUCTIVE, OTHER_SDG],
        ),
        (
            "M4: productive capacity + other SDGs + core controls",
            [PRODUCTIVE, OTHER_SDG, *CORE_CONTROLS],
        ),
    ]

    rows: list[dict] = []
    for name, regressors in specifications:
        result, _ = fit_panel(df, regressors)
        for variable in regressors:
            rows.append(
                coefficient_row(
                    result,
                    variable,
                    name,
                    "country-clustered",
                )
            )

    full_regressors = [PRODUCTIVE, OTHER_SDG, *CORE_CONTROLS]
    for covariance, label in [
        ("two_way_cluster", "country-and-year-clustered"),
        ("driscoll_kraay", "Driscoll-Kraay, bandwidth 2"),
    ]:
        result, _ = fit_panel(df, full_regressors, covariance=covariance)
        rows.append(
            coefficient_row(
                result,
                PRODUCTIVE,
                "M4 inference sensitivity",
                label,
            )
        )

    table = pd.DataFrame(rows)
    table.to_csv(
        TABLE_DIR / "table_q1_compositional_separation.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return table


def run_triplet_permutation(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fixed_columns = [OUTCOME, *GOALS, *CORE_CONTROLS, "iso3c", "year"]
    fixed_sample = df[fixed_columns].dropna().copy()

    rows: list[dict] = []
    for combination in itertools.combinations(range(1, 18), 3):
        goal_columns = [f"goal{i}_score_stable" for i in combination]
        variable = "triplet_score"
        working = fixed_sample.copy()
        working[variable] = working[goal_columns].mean(axis=1)
        result, _ = fit_panel(working, [variable, *CORE_CONTROLS])
        rows.append(
            {
                "goals": "-".join(map(str, combination)),
                "goal_1": combination[0],
                "goal_2": combination[1],
                "goal_3": combination[2],
                "contains_any_789": bool(
                    set(combination).intersection({7, 8, 9})
                ),
                "is_target_789": combination == (7, 8, 9),
                "coefficient": float(result.params[variable]),
                "std_error": float(result.std_errors[variable]),
                "t_statistic": float(result.tstats[variable]),
                "p_value": float(result.pvalues[variable]),
                "observations": int(result.nobs),
                "countries": int(
                    fixed_sample["iso3c"].nunique()
                ),
            }
        )

    results = pd.DataFrame(rows)
    results["fdr_q_value"] = multipletests(
        results["p_value"].to_numpy(),
        method="fdr_bh",
    )[1]
    results["coefficient_rank_desc"] = (
        results["coefficient"].rank(method="min", ascending=False).astype(int)
    )
    results["t_stat_rank_desc"] = (
        results["t_statistic"].rank(method="min", ascending=False).astype(int)
    )
    results.to_csv(
        TABLE_DIR / "table_q1_all_680_triplet_permutations.csv",
        index=False,
        encoding="utf-8-sig",
    )

    target = results.loc[results["is_target_789"]].iloc[0]
    non_target = results.loc[~results["is_target_789"]]
    disjoint = results.loc[
        (~results["is_target_789"]) & (~results["contains_any_789"])
    ]

    def empirical_p(reference: pd.DataFrame, column: str) -> float:
        return float(
            (1 + (reference[column] >= target[column]).sum())
            / (1 + len(reference))
        )

    summary = pd.DataFrame(
        [
            {
                "diagnostic": "Target SDG 7-8-9 estimate",
                "value": float(target["coefficient"]),
                "detail": (
                    f"SE={target['std_error']:.6f}; "
                    f"t={target['t_statistic']:.3f}; "
                    f"p={target['p_value']:.6f}; "
                    f"FDR q={target['fdr_q_value']:.6f}"
                ),
            },
            {
                "diagnostic": "Coefficient percentile among all 680 triplets",
                "value": float(
                    100
                    * (results["coefficient"] <= target["coefficient"]).mean()
                ),
                "detail": (
                    f"descending rank={int(target['coefficient_rank_desc'])}/680"
                ),
            },
            {
                "diagnostic": "t-statistic percentile among all 680 triplets",
                "value": float(
                    100
                    * (results["t_statistic"] <= target["t_statistic"]).mean()
                ),
                "detail": (
                    f"descending rank={int(target['t_stat_rank_desc'])}/680"
                ),
            },
            {
                "diagnostic": "One-sided empirical p vs 679 alternative triplets",
                "value": empirical_p(non_target, "coefficient"),
                "detail": "Coefficient-based diagnostic; overlapping triplets are dependent",
            },
            {
                "diagnostic": "One-sided empirical p vs 364 disjoint triplets",
                "value": empirical_p(disjoint, "coefficient"),
                "detail": "Reference triplets exclude SDGs 7, 8, and 9",
            },
            {
                "diagnostic": "Fixed common sample observations",
                "value": int(len(fixed_sample)),
                "detail": f"{fixed_sample['iso3c'].nunique()} countries",
            },
        ]
    )
    summary.to_csv(
        TABLE_DIR / "table_q1_triplet_permutation_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.hist(
        results.loc[~results["is_target_789"], "coefficient"],
        bins=36,
        color="#8AA6B8",
        edgecolor="white",
        linewidth=0.5,
    )
    ax.axvline(
        target["coefficient"],
        color="#B22222",
        linewidth=2.2,
        label="SDG 7–8–9 productive-capacity portfolio",
    )
    ax.set_xlabel("Two-way fixed-effects coefficient")
    ax.set_ylabel("Number of alternative three-goal portfolios")
    ax.set_title("Coefficient distribution across 679 alternative SDG triplets")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "figure_q1_triplet_permutation.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    return results, summary


def run_leave_one_country_out(df: pd.DataFrame) -> pd.DataFrame:
    regressors = [PRODUCTIVE, OTHER_SDG, *CORE_CONTROLS]
    base_result, base_sample = fit_panel(df, regressors)
    countries = sorted(
        base_sample.index.get_level_values("iso3c").unique()
    )

    rows: list[dict] = []
    for country in countries:
        reduced = df.loc[df["iso3c"] != country].copy()
        result, _ = fit_panel(reduced, regressors)
        rows.append(
            {
                "excluded_country": country,
                "coefficient": float(result.params[PRODUCTIVE]),
                "std_error": float(result.std_errors[PRODUCTIVE]),
                "p_value": float(result.pvalues[PRODUCTIVE]),
                "observations": int(result.nobs),
            }
        )

    results = pd.DataFrame(rows)
    results.to_csv(
        TABLE_DIR / "table_q1_leave_one_country_out.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = pd.DataFrame(
        [
            {
                "diagnostic": "Full-sample coefficient",
                "value": float(base_result.params[PRODUCTIVE]),
            },
            {
                "diagnostic": "Minimum leave-one-country-out coefficient",
                "value": float(results["coefficient"].min()),
            },
            {
                "diagnostic": "Maximum leave-one-country-out coefficient",
                "value": float(results["coefficient"].max()),
            },
            {
                "diagnostic": "Share positive",
                "value": float((results["coefficient"] > 0).mean()),
            },
            {
                "diagnostic": "Share p < 0.05",
                "value": float((results["p_value"] < 0.05).mean()),
            },
        ]
    )
    summary.to_csv(
        TABLE_DIR / "table_q1_leave_one_country_out_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.hist(
        results["coefficient"],
        bins=24,
        color="#739E82",
        edgecolor="white",
        linewidth=0.5,
    )
    ax.axvline(
        base_result.params[PRODUCTIVE],
        color="#1F4E79",
        linewidth=2.2,
        label="Full-sample estimate",
    )
    ax.axvline(0, color="#444444", linewidth=0.9, linestyle="--")
    ax.set_xlabel("Productive-capacity coefficient")
    ax.set_ylabel("Leave-one-country-out replications")
    ax.set_title("Country influence sensitivity")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "figure_q1_leave_one_country_out.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    return summary


def run_data_quality_audit(df: pd.DataFrame) -> dict:
    expected_productive = df[TARGET_GOALS].mean(axis=1)
    common = df.dropna(
        subset=[OUTCOME, *GOALS, *CORE_CONTROLS]
    )
    audit = {
        "strict_sample_rows": int(len(df)),
        "strict_sample_countries": int(df["iso3c"].nunique()),
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
        "duplicate_country_year_rows": int(
            df.duplicated(["iso3c", "year"]).sum()
        ),
        "happiness_min": float(df[OUTCOME].min()),
        "happiness_max": float(df[OUTCOME].max()),
        "all_goal_score_min": float(df[GOALS].min().min()),
        "all_goal_score_max": float(df[GOALS].max().max()),
        "productive_portfolio_max_absolute_reconstruction_error": float(
            (
                expected_productive
                - df["economic_technology_portfolio_stable"]
            )
            .abs()
            .max()
        ),
        "other_sdg_valid_goal_count_min": int(
            df["other_sdg_valid_goal_count"].min()
        ),
        "fixed_common_sample_rows": int(len(common)),
        "fixed_common_sample_countries": int(common["iso3c"].nunique()),
        "missing_by_goal": {
            goal: int(df[goal].isna().sum()) for goal in GOALS
        },
    }
    (LOG_DIR / "q1_data_quality_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return audit


def main() -> None:
    print("Loading strict-coverage panel...")
    df = load_data()
    audit = run_data_quality_audit(df)
    print(json.dumps(audit, indent=2, ensure_ascii=False))

    print("\nRunning compositional separation models...")
    compositional = run_compositional_models(df)
    print(
        compositional.loc[
            compositional["variable"].isin([PRODUCTIVE, OTHER_SDG])
        ].to_string(index=False)
    )

    print("\nRunning 680 fixed-sample triplet comparisons...")
    _, permutation_summary = run_triplet_permutation(df)
    print(permutation_summary.to_string(index=False))

    print("\nRunning leave-one-country-out sensitivity...")
    influence_summary = run_leave_one_country_out(df)
    print(influence_summary.to_string(index=False))

    print("\nQ1 enhancement tests completed.")


if __name__ == "__main__":
    main()
