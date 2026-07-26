from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from statsmodels.stats.outliers_influence import variance_inflation_factor


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "processed_data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"

TABLE_DIR.mkdir(parents=True, exist_ok=True)


DATA_FILE = (
    PROCESSED_DIR
    / "master_panel_annual_stable_2015_2023.csv"
)


MACRO_CONTROLS = [
    "log_gdp_whr",
]

CORE_CONTROLS = [
    "log_gdp_whr",
    "social_support",
    "healthy_life_expectancy",
    "freedom",
    "generosity",
    "corruption_perception",
]

EXTENDED_CONTROLS = CORE_CONTROLS + [
    "positive_affect",
    "negative_affect",
]


PORTFOLIOS = {
    "human": "human_wellbeing_portfolio_stable",
    "economic_technology":
        "economic_technology_portfolio_stable",
    "ecological": "ecological_portfolio_stable",
    "institutional":
        "institutional_social_portfolio_stable",
}


def section(title: str) -> None:
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)


def stars(p_value: float) -> str:
    if pd.isna(p_value):
        return ""

    if p_value < 0.01:
        return "***"

    if p_value < 0.05:
        return "**"

    if p_value < 0.10:
        return "*"

    return ""


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)

    df["year"] = pd.to_numeric(
        df["year"],
        errors="coerce",
    ).astype("Int64")

    df = df[
        df["strict_coverage_sample"].astype(bool)
    ].copy()

    numeric_columns = [
        "happiness",
        "sdg_index_stable",
        "goal7_score_stable",
        "goal8_score_stable",
        "goal9_score_stable",
        *PORTFOLIOS.values(),
        *EXTENDED_CONTROLS,
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    df = df.sort_values(
        ["iso3c", "year"]
    ).reset_index(drop=True)

    return df


def standardize_within(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    result = df.copy()

    for column in columns:
        country_mean = (
            result.groupby("iso3c")[column]
            .transform("mean")
        )

        within = result[column] - country_mean
        within_std = within.std(ddof=1)

        standardized_column = (
            f"{column}_within_z"
        )

        if pd.isna(within_std) or within_std == 0:
            result[standardized_column] = np.nan
        else:
            result[standardized_column] = (
                within / within_std
            )

    happiness_mean = (
        result.groupby("iso3c")["happiness"]
        .transform("mean")
    )

    happiness_within = (
        result["happiness"] - happiness_mean
    )

    happiness_std = happiness_within.std(ddof=1)

    result["happiness_within_z"] = (
        happiness_within / happiness_std
    )

    return result


def prepare_panel(
    df: pd.DataFrame,
    dependent: str,
    regressors: list[str],
) -> pd.DataFrame:
    required = [
        "iso3c",
        "year",
        dependent,
        *regressors,
    ]

    model_df = (
        df[required]
        .dropna()
        .copy()
        .set_index(["iso3c", "year"])
    )

    return model_df


def estimate_model(
    df: pd.DataFrame,
    model_name: str,
    dependent: str,
    regressors: list[str],
    covariance: str,
) -> pd.DataFrame:
    model_df = prepare_panel(
        df=df,
        dependent=dependent,
        regressors=regressors,
    )

    formula = (
        f"{dependent} ~ 1 + "
        + " + ".join(regressors)
        + " + EntityEffects + TimeEffects"
    )

    model = PanelOLS.from_formula(
        formula=formula,
        data=model_df,
        drop_absorbed=True,
    )

    if covariance == "entity_clustered":
        result = model.fit(
            cov_type="clustered",
            cluster_entity=True,
        )

    elif covariance == "two_way_clustered":
        result = model.fit(
            cov_type="clustered",
            cluster_entity=True,
            cluster_time=True,
        )

    elif covariance == "driscoll_kraay":
        result = model.fit(
            cov_type="kernel",
            kernel="bartlett",
            bandwidth=2,
        )

    else:
        result = model.fit(
            cov_type="robust",
        )

    rows = []

    for variable in result.params.index:
        rows.append(
            {
                "model": model_name,
                "variable": variable,
                "coefficient": float(
                    result.params[variable]
                ),
                "std_error": float(
                    result.std_errors[variable]
                ),
                "t_stat": float(
                    result.tstats[variable]
                ),
                "p_value": float(
                    result.pvalues[variable]
                ),
                "stars": stars(
                    result.pvalues[variable]
                ),
                "observations": int(result.nobs),
                "entities": int(
                    model_df.index
                    .get_level_values("iso3c")
                    .nunique()
                ),
                "within_r2": float(
                    result.rsquared_within
                ),
                "covariance": covariance,
            }
        )

    return pd.DataFrame(rows)


def estimate_all_covariances(
    df: pd.DataFrame,
    model_name: str,
    dependent: str,
    regressors: list[str],
) -> list[pd.DataFrame]:
    results = []

    for covariance in [
        "entity_clustered",
        "two_way_clustered",
        "driscoll_kraay",
    ]:
        try:
            table = estimate_model(
                df=df,
                model_name=model_name,
                dependent=dependent,
                regressors=regressors,
                covariance=covariance,
            )
            results.append(table)

        except Exception as exc:
            print(
                f"HATA — {model_name} / "
                f"{covariance}: {exc}"
            )

    return results


def run_control_architecture(
    df: pd.DataFrame,
) -> list[pd.DataFrame]:
    section("KONTROL MİMARİSİ")

    specifications = [
        (
            "A1_EconTech_NoControls",
            [
                PORTFOLIOS[
                    "economic_technology"
                ]
            ],
        ),
        (
            "A2_EconTech_Macro",
            [
                PORTFOLIOS[
                    "economic_technology"
                ],
                *MACRO_CONTROLS,
            ],
        ),
        (
            "A3_EconTech_Core",
            [
                PORTFOLIOS[
                    "economic_technology"
                ],
                *CORE_CONTROLS,
            ],
        ),
        (
            "A4_EconTech_Extended",
            [
                PORTFOLIOS[
                    "economic_technology"
                ],
                *EXTENDED_CONTROLS,
            ],
        ),
        (
            "A5_TotalSDG_NoControls",
            [
                "sdg_index_stable",
            ],
        ),
        (
            "A6_TotalSDG_Macro",
            [
                "sdg_index_stable",
                *MACRO_CONTROLS,
            ],
        ),
        (
            "A7_TotalSDG_Core",
            [
                "sdg_index_stable",
                *CORE_CONTROLS,
            ],
        ),
        (
            "A8_TotalSDG_Extended",
            [
                "sdg_index_stable",
                *EXTENDED_CONTROLS,
            ],
        ),
    ]

    outputs = []

    for model_name, regressors in specifications:
        print(f"Tahmin ediliyor: {model_name}")

        outputs.extend(
            estimate_all_covariances(
                df=df,
                model_name=model_name,
                dependent="happiness",
                regressors=regressors,
            )
        )

    return outputs


def run_separate_portfolios(
    df: pd.DataFrame,
) -> list[pd.DataFrame]:
    section("PORTFÖYLERİN AYRI VE ORTAK MODELLERİ")

    outputs = []

    for short_name, variable in PORTFOLIOS.items():
        model_name = (
            f"B1_Separate_{short_name}"
        )

        outputs.extend(
            estimate_all_covariances(
                df=df,
                model_name=model_name,
                dependent="happiness",
                regressors=[
                    variable,
                    *CORE_CONTROLS,
                ],
            )
        )

    outputs.extend(
        estimate_all_covariances(
            df=df,
            model_name="B2_All_Portfolios",
            dependent="happiness",
            regressors=[
                *PORTFOLIOS.values(),
                *CORE_CONTROLS,
            ],
        )
    )

    return outputs


def run_goal_789_models(
    df: pd.DataFrame,
) -> list[pd.DataFrame]:
    section("SDG 7, SDG 8 VE SDG 9 AYRIŞTIRMASI")

    outputs = []

    goal_variables = [
        "goal7_score_stable",
        "goal8_score_stable",
        "goal9_score_stable",
    ]

    for variable in goal_variables:
        model_name = (
            "C1_Separate_"
            + variable.replace(
                "_score_stable",
                "",
            )
        )

        outputs.extend(
            estimate_all_covariances(
                df=df,
                model_name=model_name,
                dependent="happiness",
                regressors=[
                    variable,
                    *CORE_CONTROLS,
                ],
            )
        )

    outputs.extend(
        estimate_all_covariances(
            df=df,
            model_name="C2_Goals_7_8_9_Joint",
            dependent="happiness",
            regressors=[
                *goal_variables,
                *CORE_CONTROLS,
            ],
        )
    )

    return outputs


def run_leave_one_out(
    df: pd.DataFrame,
) -> list[pd.DataFrame]:
    section("EKONOMİK–TEKNOLOJİK PORTFÖY LEAVE-ONE-OUT")

    outputs = []

    goal_map = {
        7: "goal7_score_stable",
        8: "goal8_score_stable",
        9: "goal9_score_stable",
    }

    combinations = {
        "D1_Exclude_Goal7": [8, 9],
        "D2_Exclude_Goal8": [7, 9],
        "D3_Exclude_Goal9": [7, 8],
    }

    working_df = df.copy()

    for model_name, goals in combinations.items():
        new_variable = (
            model_name.lower()
            + "_portfolio"
        )

        columns = [
            goal_map[goal]
            for goal in goals
        ]

        working_df[new_variable] = (
            working_df[columns]
            .mean(axis=1)
        )

        outputs.extend(
            estimate_all_covariances(
                df=working_df,
                model_name=model_name,
                dependent="happiness",
                regressors=[
                    new_variable,
                    *CORE_CONTROLS,
                ],
            )
        )

    return outputs


def calculate_within_vif(
    df: pd.DataFrame,
) -> pd.DataFrame:
    section("WITHIN-VIF VE ÇOKLU BAĞLANTI")

    variables = [
        *PORTFOLIOS.values(),
        *CORE_CONTROLS,
    ]

    demeaned = pd.DataFrame(
        index=df.index
    )

    for variable in variables:
        country_mean = (
            df.groupby("iso3c")[variable]
            .transform("mean")
        )

        year_mean = (
            df.groupby("year")[variable]
            .transform("mean")
        )

        overall_mean = df[variable].mean()

        demeaned[variable] = (
            df[variable]
            - country_mean
            - year_mean
            + overall_mean
        )

    demeaned = (
        demeaned
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    rows = []

    matrix = demeaned.to_numpy(
        dtype=float
    )

    for index, variable in enumerate(variables):
        try:
            vif_value = variance_inflation_factor(
                matrix,
                index,
            )
        except Exception:
            vif_value = np.nan

        rows.append(
            {
                "variable": variable,
                "within_vif": vif_value,
            }
        )

    table = pd.DataFrame(rows)

    print(
        table.round(3).to_string(
            index=False
        )
    )

    table.to_csv(
        TABLE_DIR
        / "table_within_vif.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return table


def run_standardized_models(
    df: pd.DataFrame,
) -> list[pd.DataFrame]:
    section("STANDARDİZE WITHIN KATSAYILARI")

    variables = [
        *PORTFOLIOS.values(),
        "goal7_score_stable",
        "goal8_score_stable",
        "goal9_score_stable",
        *CORE_CONTROLS,
    ]

    standardized = standardize_within(
        df=df,
        columns=variables,
    )

    outputs = []

    standardized_portfolios = [
        f"{variable}_within_z"
        for variable in PORTFOLIOS.values()
    ]

    standardized_controls = [
        f"{variable}_within_z"
        for variable in CORE_CONTROLS
    ]

    outputs.extend(
        estimate_all_covariances(
            df=standardized,
            model_name=(
                "E1_Standardized_Portfolios"
            ),
            dependent="happiness_within_z",
            regressors=[
                *standardized_portfolios,
                *standardized_controls,
            ],
        )
    )

    outputs.extend(
        estimate_all_covariances(
            df=standardized,
            model_name=(
                "E2_Standardized_Goals789"
            ),
            dependent="happiness_within_z",
            regressors=[
                "goal7_score_stable_within_z",
                "goal8_score_stable_within_z",
                "goal9_score_stable_within_z",
                *standardized_controls,
            ],
        )
    )

    return outputs


def summarize_results(
    results: pd.DataFrame,
) -> pd.DataFrame:
    section("ANA SAĞLAMLIK KATSAYILARI")

    key_patterns = [
        "economic_technology",
        "goal7",
        "goal8",
        "goal9",
        "exclude_goal",
        "sdg_index_stable",
    ]

    mask = pd.Series(
        False,
        index=results.index,
    )

    variable_lower = (
        results["variable"]
        .astype(str)
        .str.lower()
    )

    for pattern in key_patterns:
        mask = mask | variable_lower.str.contains(
            pattern,
            regex=False,
        )

    summary = results[
        mask
    ].copy()

    summary["estimate"] = (
        summary["coefficient"]
        .round(4)
        .astype(str)
        + summary["stars"]
    )

    display_columns = [
        "model",
        "variable",
        "estimate",
        "std_error",
        "p_value",
        "observations",
        "entities",
        "within_r2",
        "covariance",
    ]

    print(
        summary[
            display_columns
        ]
        .round(4)
        .to_string(index=False)
    )

    summary.to_csv(
        TABLE_DIR
        / "table_portfolio_robustness_key_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return summary


def main() -> None:
    df = load_data()

    section("ÖRNEKLEM")
    print(f"Gözlem sayısı: {len(df):,}")
    print(
        f"Ülke sayısı: "
        f"{df['iso3c'].nunique():,}"
    )
    print(
        f"Dönem: {df['year'].min()}–"
        f"{df['year'].max()}"
    )

    all_results = []

    all_results.extend(
        run_control_architecture(df)
    )

    all_results.extend(
        run_separate_portfolios(df)
    )

    all_results.extend(
        run_goal_789_models(df)
    )

    all_results.extend(
        run_leave_one_out(df)
    )

    within_vif = calculate_within_vif(df)

    all_results.extend(
        run_standardized_models(df)
    )

    if not all_results:
        raise RuntimeError(
            "Hiçbir model başarıyla tahmin edilemedi."
        )

    results = pd.concat(
        all_results,
        ignore_index=True,
    )

    results.to_csv(
        TABLE_DIR
        / "table_portfolio_robustness_all_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    key_results = summarize_results(
        results
    )

    metadata = {
        "observations": int(len(df)),
        "countries": int(
            df["iso3c"].nunique()
        ),
        "period": [
            int(df["year"].min()),
            int(df["year"].max()),
        ],
        "models": sorted(
            results["model"]
            .dropna()
            .unique()
            .tolist()
        ),
        "maximum_within_vif": float(
            within_vif["within_vif"].max()
        ),
    }

    with (
        OUTPUT_DIR
        / "portfolio_robustness_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 110)
    print(
        "PORTFÖY SAĞLAMLIK ANALİZLERİ TAMAMLANDI"
    )
    print("=" * 110)


if __name__ == "__main__":
    main()