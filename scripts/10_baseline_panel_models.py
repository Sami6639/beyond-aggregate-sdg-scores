from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy import stats


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "processed_data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"

TABLE_DIR.mkdir(parents=True, exist_ok=True)


ANNUAL_FILE = (
    PROCESSED_DIR
    / "master_panel_annual_stable_2015_2023.csv"
)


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


MAIN_VARIABLES = [
    "happiness",
    "sdg_index_published",
    "sdg_index_rebuilt",
    "sdg_index_stable",
    "sdg_balance_cv_stable",
    "human_wellbeing_portfolio_stable",
    "economic_technology_portfolio_stable",
    "ecological_portfolio_stable",
    "institutional_social_portfolio_stable",
    "social_ecological_gap_stable",
    "economic_ecological_gap_stable",
    *EXTENDED_CONTROLS,
]


def section(title: str) -> None:
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)


def significance_stars(p_value: float) -> str:
    if pd.isna(p_value):
        return ""

    if p_value < 0.01:
        return "***"

    if p_value < 0.05:
        return "**"

    if p_value < 0.10:
        return "*"

    return ""


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(ANNUAL_FILE)

    df["year"] = pd.to_numeric(
        df["year"],
        errors="coerce",
    ).astype("Int64")

    df = df[
        df["strict_coverage_sample"].astype(bool)
    ].copy()

    for column in MAIN_VARIABLES:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    df = df.sort_values(
        ["iso3c", "year"]
    ).reset_index(drop=True)

    df["sdg_index_stable_lag1"] = (
        df.groupby("iso3c")["sdg_index_stable"]
        .shift(1)
    )

    df["sdg_balance_lag1"] = (
        df.groupby("iso3c")[
            "sdg_balance_cv_stable"
        ]
        .shift(1)
    )

    portfolio_columns = [
        "human_wellbeing_portfolio_stable",
        "economic_technology_portfolio_stable",
        "ecological_portfolio_stable",
        "institutional_social_portfolio_stable",
    ]

    for column in portfolio_columns:
        df[f"{column}_lag1"] = (
            df.groupby("iso3c")[column]
            .shift(1)
        )

    df["covid_period"] = (
        df["year"].between(2020, 2022)
    ).astype(int)

    df["post_covid_period"] = (
        df["year"] >= 2023
    ).astype(int)

    df["sdg_x_covid"] = (
        df["sdg_index_stable"]
        * df["covid_period"]
    )

    df["sdg_x_postcovid"] = (
        df["sdg_index_stable"]
        * df["post_covid_period"]
    )

    df["balance_x_covid"] = (
        df["sdg_balance_cv_stable"]
        * df["covid_period"]
    )

    df["balance_x_postcovid"] = (
        df["sdg_balance_cv_stable"]
        * df["post_covid_period"]
    )

    return df


def descriptive_statistics(
    df: pd.DataFrame,
) -> pd.DataFrame:
    section("TANIMLAYICI İSTATİSTİKLER")

    variables = [
        variable
        for variable in MAIN_VARIABLES
        if variable in df.columns
    ]

    rows = []

    for variable in variables:
        series = df[variable].dropna()

        rows.append(
            {
                "variable": variable,
                "observations": int(series.count()),
                "mean": float(series.mean()),
                "std_dev": float(series.std(ddof=1)),
                "minimum": float(series.min()),
                "p25": float(series.quantile(0.25)),
                "median": float(series.median()),
                "p75": float(series.quantile(0.75)),
                "maximum": float(series.max()),
            }
        )

    table = pd.DataFrame(rows)

    print(
        table.round(4).to_string(index=False)
    )

    table.to_csv(
        TABLE_DIR / "table_descriptive_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return table


def correlation_matrix(
    df: pd.DataFrame,
) -> pd.DataFrame:
    section("KORELASYON MATRİSİ")

    variables = [
        "happiness",
        "sdg_index_stable",
        "sdg_balance_cv_stable",
        "human_wellbeing_portfolio_stable",
        "economic_technology_portfolio_stable",
        "ecological_portfolio_stable",
        "institutional_social_portfolio_stable",
        *CORE_CONTROLS,
    ]

    variables = [
        variable
        for variable in variables
        if variable in df.columns
    ]

    correlation = (
        df[variables]
        .corr()
        .round(4)
    )

    print(correlation.to_string())

    correlation.to_csv(
        TABLE_DIR / "table_correlation_matrix.csv",
        encoding="utf-8-sig",
    )

    return correlation


def within_between_variation(
    df: pd.DataFrame,
) -> pd.DataFrame:
    section("WITHIN–BETWEEN VARYANS AYRIMI")

    variables = [
        "happiness",
        "sdg_index_stable",
        "sdg_balance_cv_stable",
        "human_wellbeing_portfolio_stable",
        "economic_technology_portfolio_stable",
        "ecological_portfolio_stable",
        "institutional_social_portfolio_stable",
        *CORE_CONTROLS,
    ]

    rows = []

    for variable in variables:
        if variable not in df.columns:
            continue

        overall_std = df[variable].std(ddof=1)

        country_means = (
            df.groupby("iso3c")[variable]
            .transform("mean")
        )

        within_component = (
            df[variable] - country_means
        )

        within_std = within_component.std(ddof=1)

        between_means = (
            df.groupby("iso3c")[variable]
            .mean()
        )

        between_std = between_means.std(ddof=1)

        rows.append(
            {
                "variable": variable,
                "overall_std": overall_std,
                "within_std": within_std,
                "between_std": between_std,
                "within_share": (
                    within_std / overall_std
                    if overall_std > 0
                    else np.nan
                ),
            }
        )

    table = pd.DataFrame(rows)

    print(
        table.round(4).to_string(index=False)
    )

    table.to_csv(
        TABLE_DIR / "table_within_between_variation.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return table


def prepare_panel_data(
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

    model_df = df[
        required
    ].dropna().copy()

    model_df = model_df.set_index(
        ["iso3c", "year"]
    )

    return model_df


def estimate_twfe(
    df: pd.DataFrame,
    model_name: str,
    dependent: str,
    regressors: list[str],
    covariance: str = "clustered",
) -> tuple[object, pd.DataFrame]:
    model_df = prepare_panel_data(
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

    if covariance == "clustered":
        result = model.fit(
            cov_type="clustered",
            cluster_entity=True,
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
                "coefficient": result.params[variable],
                "std_error": result.std_errors[variable],
                "t_stat": result.tstats[variable],
                "p_value": result.pvalues[variable],
                "stars": significance_stars(
                    result.pvalues[variable]
                ),
                "observations": int(result.nobs),
                "entities": int(
                    model_df.index
                    .get_level_values(0)
                    .nunique()
                ),
                "within_r2": float(
                    result.rsquared_within
                ),
                "overall_r2": float(
                    result.rsquared_overall
                ),
                "covariance": covariance,
            }
        )

    return result, pd.DataFrame(rows)


def run_model_suite(
    df: pd.DataFrame,
) -> pd.DataFrame:
    section("İKİ YÖNLÜ SABİT ETKİLİ MODELLER")

    specifications = [
        {
            "name": "M1_Published_SDG",
            "regressors": [
                "sdg_index_published",
                *CORE_CONTROLS,
            ],
        },
        {
            "name": "M2_Rebuilt_SDG",
            "regressors": [
                "sdg_index_rebuilt",
                *CORE_CONTROLS,
            ],
        },
        {
            "name": "M3_Stable_SDG",
            "regressors": [
                "sdg_index_stable",
                *CORE_CONTROLS,
            ],
        },
        {
            "name": "M4_Stable_SDG_Extended",
            "regressors": [
                "sdg_index_stable",
                *EXTENDED_CONTROLS,
            ],
        },
        {
            "name": "M5_SDG_Balance",
            "regressors": [
                "sdg_index_stable",
                "sdg_balance_cv_stable",
                *CORE_CONTROLS,
            ],
        },
        {
            "name": "M6_Portfolios",
            "regressors": [
                "human_wellbeing_portfolio_stable",
                "economic_technology_portfolio_stable",
                "ecological_portfolio_stable",
                "institutional_social_portfolio_stable",
                *CORE_CONTROLS,
            ],
        },
        {
            "name": "M7_Social_Ecological_Gap",
            "regressors": [
                "sdg_index_stable",
                "social_ecological_gap_stable",
                *CORE_CONTROLS,
            ],
        },
        {
            "name": "M8_Lagged_SDG",
            "regressors": [
                "sdg_index_stable_lag1",
                *CORE_CONTROLS,
            ],
        },
        {
            "name": "M9_Lagged_SDG_Balance",
            "regressors": [
                "sdg_index_stable_lag1",
                "sdg_balance_lag1",
                *CORE_CONTROLS,
            ],
        },
        {
            "name": "M10_Covid_Activation",
            "regressors": [
                "sdg_index_stable",
                "sdg_x_covid",
                "sdg_x_postcovid",
                *CORE_CONTROLS,
            ],
        },
        {
            "name": "M11_Balance_Covid_Activation",
            "regressors": [
                "sdg_index_stable",
                "sdg_balance_cv_stable",
                "balance_x_covid",
                "balance_x_postcovid",
                *CORE_CONTROLS,
            ],
        },
    ]

    all_results = []

    for specification in specifications:
        print(
            f"\nTahmin ediliyor: "
            f"{specification['name']}"
        )

        try:
            clustered_result, clustered_table = (
                estimate_twfe(
                    df=df,
                    model_name=specification["name"],
                    dependent="happiness",
                    regressors=specification[
                        "regressors"
                    ],
                    covariance="clustered",
                )
            )

            print(clustered_result.summary)

            all_results.append(
                clustered_table
            )

            dk_name = (
                specification["name"]
                + "_DK"
            )

            _, dk_table = estimate_twfe(
                df=df,
                model_name=dk_name,
                dependent="happiness",
                regressors=specification[
                    "regressors"
                ],
                covariance="driscoll_kraay",
            )

            all_results.append(
                dk_table
            )

        except Exception as exc:
            print(
                f"HATA — {specification['name']}: "
                f"{exc}"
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
        TABLE_DIR / "table_baseline_twfe_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return results


def summarize_key_coefficients(
    results: pd.DataFrame,
) -> pd.DataFrame:
    section("ANA KATSAYILAR ÖZETİ")

    key_variables = [
        "sdg_index_published",
        "sdg_index_rebuilt",
        "sdg_index_stable",
        "sdg_balance_cv_stable",
        "human_wellbeing_portfolio_stable",
        "economic_technology_portfolio_stable",
        "ecological_portfolio_stable",
        "institutional_social_portfolio_stable",
        "social_ecological_gap_stable",
        "sdg_index_stable_lag1",
        "sdg_balance_lag1",
        "sdg_x_covid",
        "sdg_x_postcovid",
        "balance_x_covid",
        "balance_x_postcovid",
    ]

    summary = results[
        results["variable"].isin(
            key_variables
        )
    ].copy()

    summary["estimate"] = (
        summary["coefficient"].round(4).astype(str)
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
        ].round(4).to_string(index=False)
    )

    summary.to_csv(
        TABLE_DIR / "table_key_baseline_coefficients.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return summary


def main() -> None:
    df = load_panel()

    section("ÖRNEKLEM")
    print(f"Gözlem sayısı: {len(df):,}")
    print(f"Ülke sayısı: {df['iso3c'].nunique():,}")
    print(
        f"Dönem: {df['year'].min()}–"
        f"{df['year'].max()}"
    )

    descriptives = descriptive_statistics(df)
    correlations = correlation_matrix(df)
    variation = within_between_variation(df)

    model_results = run_model_suite(df)

    key_results = summarize_key_coefficients(
        model_results
    )

    metadata = {
        "sample": {
            "observations": int(len(df)),
            "countries": int(
                df["iso3c"].nunique()
            ),
            "start_year": int(df["year"].min()),
            "end_year": int(df["year"].max()),
        },
        "controls_core": CORE_CONTROLS,
        "controls_extended": EXTENDED_CONTROLS,
        "models_estimated": sorted(
            model_results["model"]
            .dropna()
            .unique()
            .tolist()
        ),
    }

    with (
        OUTPUT_DIR
        / "baseline_panel_models_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 110)
    print("TEMEL PANEL MODELLERİ TAMAMLANDI")
    print("=" * 110)


if __name__ == "__main__":
    main()