from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(
        encoding="utf-8",
        errors="replace",
    )

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(
        encoding="utf-8",
        errors="replace",
    )


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "processed_data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"

TABLE_DIR.mkdir(parents=True, exist_ok=True)


DATA_FILE = (
    PROCESSED_DIR
    / "master_panel_annual_stable_2015_2023.csv"
)


TARGET_EQUAL = (
    "economic_technology_portfolio_stable"
)

GOALS = [
    "goal7_score_stable",
    "goal8_score_stable",
    "goal9_score_stable",
]

CORE_CONTROLS = [
    "log_gdp_whr",
    "social_support",
    "healthy_life_expectancy",
    "freedom",
    "generosity",
    "corruption_perception",
]


def section(title: str) -> None:
    print("\n" + "=" * 112)
    print(title)
    print("=" * 112)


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


def parse_boolean(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(
            [
                "true",
                "1",
                "yes",
            ]
        )
    )


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)

    df["year"] = pd.to_numeric(
        df["year"],
        errors="coerce",
    )

    df = df.dropna(subset=["year"]).copy()
    df["year"] = df["year"].astype(int)

    if "strict_coverage_sample" in df.columns:
        strict = parse_boolean(
            df["strict_coverage_sample"]
        )

        df = df[strict].copy()

    numeric_columns = [
        "happiness",
        TARGET_EQUAL,
        "sdg_index_stable",
        *GOALS,
        *CORE_CONTROLS,
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    return (
        df.sort_values(
            ["iso3c", "year"]
        )
        .reset_index(drop=True)
    )


def construct_pca_portfolio(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    complete = df[GOALS].dropna().copy()

    scaler = StandardScaler()
    standardized = scaler.fit_transform(
        complete
    )

    pca = PCA(n_components=1)
    pca.fit(standardized)

    loadings = pca.components_[0].copy()

    # Yönü, yüksek SDG performansı pozitif olacak şekilde ayarla.
    if loadings.sum() < 0:
        loadings = -loadings

    # Ağırlıkları toplamı 1 olacak şekilde normalize et.
    loading_sum = loadings.sum()

    if np.isclose(loading_sum, 0):
        weights = (
            np.abs(loadings)
            / np.abs(loadings).sum()
        )
    else:
        weights = (
            loadings / loading_sum
        )

    result = df.copy()

    result["econtech_pca_weighted"] = (
        result[GOALS]
        .mul(weights, axis=1)
        .sum(axis=1, min_count=len(GOALS))
    )

    weights_table = pd.DataFrame(
        {
            "goal": GOALS,
            "pca_loading": loadings,
            "pca_weight": weights,
        }
    )

    weights_table[
        "explained_variance_ratio"
    ] = pca.explained_variance_ratio_[0]

    return result, weights_table


def construct_inverse_volatility_portfolio(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = df.copy()

    within_volatility = {}

    for goal in GOALS:
        country_mean = (
            result.groupby("iso3c")[goal]
            .transform("mean")
        )

        within_component = (
            result[goal] - country_mean
        )

        volatility = within_component.std(
            ddof=1
        )

        within_volatility[goal] = volatility

    inverse_values = {
        goal: (
            1.0 / volatility
            if (
                pd.notna(volatility)
                and volatility > 0
            )
            else np.nan
        )
        for goal, volatility
        in within_volatility.items()
    }

    inverse_series = pd.Series(
        inverse_values,
        dtype=float,
    )

    weights = (
        inverse_series
        / inverse_series.sum()
    )

    result[
        "econtech_inverse_volatility"
    ] = (
        result[GOALS]
        .mul(
            weights.reindex(GOALS).values,
            axis=1,
        )
        .sum(
            axis=1,
            min_count=len(GOALS),
        )
    )

    table = pd.DataFrame(
        {
            "goal": GOALS,
            "within_volatility": [
                within_volatility[goal]
                for goal in GOALS
            ],
            "inverse_volatility_weight": [
                weights[goal]
                for goal in GOALS
            ],
        }
    )

    return result, table


def construct_nonlinearity_variables(
    df: pd.DataFrame,
) -> pd.DataFrame:
    result = df.copy()

    country_mean = (
        result.groupby("iso3c")[
            TARGET_EQUAL
        ]
        .transform("mean")
    )

    result["econtech_within_centered"] = (
        result[TARGET_EQUAL]
        - country_mean
    )

    result["econtech_within_squared"] = (
        result[
            "econtech_within_centered"
        ] ** 2
    )

    return result


def construct_initial_level_groups(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = df.copy()

    initial = (
        result.sort_values(
            ["iso3c", "year"]
        )
        .groupby("iso3c", as_index=False)
        .first()[
            [
                "iso3c",
                "year",
                TARGET_EQUAL,
            ]
        ]
        .rename(
            columns={
                "year": "initial_year",
                TARGET_EQUAL:
                    "initial_econtech",
            }
        )
    )

    initial["initial_group"] = pd.qcut(
        initial["initial_econtech"],
        q=3,
        labels=[
            "Low",
            "Middle",
            "High",
        ],
        duplicates="drop",
    )

    result = result.merge(
        initial[
            [
                "iso3c",
                "initial_year",
                "initial_econtech",
                "initial_group",
            ]
        ],
        on="iso3c",
        how="left",
    )

    country_mean = (
        result.groupby("iso3c")[
            TARGET_EQUAL
        ]
        .transform("mean")
    )

    result["econtech_within"] = (
        result[TARGET_EQUAL]
        - country_mean
    )

    for group_name in [
        "Low",
        "Middle",
        "High",
    ]:
        variable = (
            "econtech_within_"
            + group_name.lower()
        )

        result[variable] = np.where(
            result["initial_group"]
            == group_name,
            result["econtech_within"],
            0.0,
        )

    group_table = (
        initial.groupby(
            "initial_group",
            observed=False,
        )
        .agg(
            countries=("iso3c", "nunique"),
            mean_initial_econtech=(
                "initial_econtech",
                "mean",
            ),
            minimum_initial_econtech=(
                "initial_econtech",
                "min",
            ),
            maximum_initial_econtech=(
                "initial_econtech",
                "max",
            ),
        )
        .reset_index()
    )

    return result, group_table


def estimate_twfe(
    df: pd.DataFrame,
    model_name: str,
    regressors: list[str],
) -> tuple[object, pd.DataFrame]:
    required = [
        "iso3c",
        "year",
        "happiness",
        *regressors,
    ]

    model_df = (
        df[required]
        .dropna()
        .copy()
        .set_index(
            ["iso3c", "year"]
        )
    )

    formula = (
        "happiness ~ 1 + "
        + " + ".join(regressors)
        + " + EntityEffects + TimeEffects"
    )

    model = PanelOLS.from_formula(
        formula=formula,
        data=model_df,
        drop_absorbed=True,
    )

    result = model.fit(
        cov_type="clustered",
        cluster_entity=True,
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
                "observations": int(
                    result.nobs
                ),
                "entities": int(
                    model_df.index
                    .get_level_values("iso3c")
                    .nunique()
                ),
                "within_r2": float(
                    result.rsquared_within
                ),
                "estimator":
                    "TWFE_entity_clustered",
            }
        )

    return result, pd.DataFrame(rows)


def run_alternative_weight_models(
    df: pd.DataFrame,
) -> pd.DataFrame:
    section(
        "ALTERNATİF PORTFÖY AĞIRLIKLARI"
    )

    specifications = [
        (
            "W1_Equal_Weight_Core",
            TARGET_EQUAL,
            [
                TARGET_EQUAL,
                *CORE_CONTROLS,
            ],
        ),
        (
            "W2_PCA_Weight_Core",
            "econtech_pca_weighted",
            [
                "econtech_pca_weighted",
                *CORE_CONTROLS,
            ],
        ),
        (
            "W3_Inverse_Volatility_Core",
            "econtech_inverse_volatility",
            [
                "econtech_inverse_volatility",
                *CORE_CONTROLS,
            ],
        ),
        (
            "W4_Equal_Weight_Total_SDG",
            TARGET_EQUAL,
            [
                TARGET_EQUAL,
                "sdg_index_stable",
                *CORE_CONTROLS,
            ],
        ),
        (
            "W5_PCA_Weight_Total_SDG",
            "econtech_pca_weighted",
            [
                "econtech_pca_weighted",
                "sdg_index_stable",
                *CORE_CONTROLS,
            ],
        ),
        (
            "W6_Inverse_Volatility_Total_SDG",
            "econtech_inverse_volatility",
            [
                "econtech_inverse_volatility",
                "sdg_index_stable",
                *CORE_CONTROLS,
            ],
        ),
    ]

    outputs = []

    for (
        model_name,
        key_variable,
        regressors,
    ) in specifications:
        print(
            f"Tahmin ediliyor: {model_name}"
        )

        try:
            _, table = estimate_twfe(
                df=df,
                model_name=model_name,
                regressors=regressors,
            )

            table["key_variable"] = (
                key_variable
            )

            outputs.append(table)

        except Exception as exc:
            print(
                f"HATA — {model_name}: {exc}"
            )

    if not outputs:
        raise RuntimeError(
            "Alternatif ağırlık modelleri çalışmadı."
        )

    return pd.concat(
        outputs,
        ignore_index=True,
    )


def run_quadratic_model(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    section(
        "DOĞRUSAL OLMAYANLIK — QUADRATIC MODEL"
    )

    regressors = [
        "econtech_within_centered",
        "econtech_within_squared",
        *CORE_CONTROLS,
    ]

    result, table = estimate_twfe(
        df=df,
        model_name="N1_Within_Quadratic",
        regressors=regressors,
    )

    linear = result.params[
        "econtech_within_centered"
    ]

    quadratic = result.params[
        "econtech_within_squared"
    ]

    turning_point = np.nan

    if not np.isclose(quadratic, 0):
        turning_point = (
            -linear
            / (2 * quadratic)
        )

    quantiles = (
        df["econtech_within_centered"]
        .dropna()
        .quantile(
            [0.10, 0.25, 0.50, 0.75, 0.90]
        )
    )

    covariance = result.cov

    rows = []

    for quantile, value in quantiles.items():
        marginal_effect = (
            linear
            + 2
            * quadratic
            * value
        )

        variance = (
            covariance.loc[
                "econtech_within_centered",
                "econtech_within_centered",
            ]
            + (
                2 * value
            ) ** 2
            * covariance.loc[
                "econtech_within_squared",
                "econtech_within_squared",
            ]
            + 2
            * (
                2 * value
            )
            * covariance.loc[
                "econtech_within_centered",
                "econtech_within_squared",
            ]
        )

        std_error = (
            np.sqrt(variance)
            if variance >= 0
            else np.nan
        )

        t_stat = (
            marginal_effect / std_error
            if (
                pd.notna(std_error)
                and std_error > 0
            )
            else np.nan
        )

        p_value = (
            2
            * (
                1
                - __import__(
                    "scipy"
                ).stats.norm.cdf(
                    abs(t_stat)
                )
            )
            if pd.notna(t_stat)
            else np.nan
        )

        rows.append(
            {
                "quantile": quantile,
                "econtech_within_value":
                    value,
                "marginal_effect":
                    marginal_effect,
                "std_error":
                    std_error,
                "t_stat":
                    t_stat,
                "p_value":
                    p_value,
                "stars":
                    stars(p_value),
                "turning_point":
                    turning_point,
            }
        )

    marginal_table = pd.DataFrame(
        rows
    )

    return table, marginal_table


def run_initial_level_heterogeneity(
    df: pd.DataFrame,
) -> pd.DataFrame:
    section(
        "BAŞLANGIÇ DÜZEYİ HETEROJENLİĞİ"
    )

    slope_variables = [
        "econtech_within_low",
        "econtech_within_middle",
        "econtech_within_high",
    ]

    regressors = [
        *slope_variables,
        *CORE_CONTROLS,
    ]

    _, table = estimate_twfe(
        df=df,
        model_name=(
            "H1_Initial_EconTech_Tertiles"
        ),
        regressors=regressors,
    )

    return table


def coefficient_difference_tests(
    heterogeneity: pd.DataFrame,
    df: pd.DataFrame,
) -> pd.DataFrame:
    regressors = [
        "econtech_within_low",
        "econtech_within_middle",
        "econtech_within_high",
        *CORE_CONTROLS,
    ]

    result, _ = estimate_twfe(
        df=df,
        model_name=(
            "H1_Initial_EconTech_Tertiles"
        ),
        regressors=regressors,
    )

    comparisons = [
        (
            "Low vs Middle",
            "econtech_within_low",
            "econtech_within_middle",
        ),
        (
            "Low vs High",
            "econtech_within_low",
            "econtech_within_high",
        ),
        (
            "Middle vs High",
            "econtech_within_middle",
            "econtech_within_high",
        ),
    ]

    rows = []

    for (
        label,
        variable_a,
        variable_b,
    ) in comparisons:
        difference = (
            result.params[variable_a]
            - result.params[variable_b]
        )

        variance = (
            result.cov.loc[
                variable_a,
                variable_a,
            ]
            + result.cov.loc[
                variable_b,
                variable_b,
            ]
            - 2
            * result.cov.loc[
                variable_a,
                variable_b,
            ]
        )

        std_error = (
            np.sqrt(variance)
            if variance >= 0
            else np.nan
        )

        t_stat = (
            difference / std_error
            if (
                pd.notna(std_error)
                and std_error > 0
            )
            else np.nan
        )

        p_value = (
            2
            * (
                1
                - __import__(
                    "scipy"
                ).stats.norm.cdf(
                    abs(t_stat)
                )
            )
            if pd.notna(t_stat)
            else np.nan
        )

        rows.append(
            {
                "comparison": label,
                "coefficient_difference":
                    difference,
                "std_error":
                    std_error,
                "t_stat":
                    t_stat,
                "p_value":
                    p_value,
                "stars":
                    stars(p_value),
            }
        )

    return pd.DataFrame(rows)


def summarize_key_results(
    all_results: pd.DataFrame,
) -> pd.DataFrame:
    key_variables = [
        TARGET_EQUAL,
        "econtech_pca_weighted",
        "econtech_inverse_volatility",
        "sdg_index_stable",
        "econtech_within_centered",
        "econtech_within_squared",
        "econtech_within_low",
        "econtech_within_middle",
        "econtech_within_high",
    ]

    key = all_results[
        all_results["variable"].isin(
            key_variables
        )
    ].copy()

    key["estimate"] = (
        key["coefficient"]
        .round(4)
        .astype(str)
        + key["stars"]
    )

    section("ANA İLERİ SAĞLAMLIK SONUÇLARI")

    print(
        key[
            [
                "model",
                "variable",
                "estimate",
                "std_error",
                "p_value",
                "observations",
                "entities",
                "within_r2",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    return key


def main() -> None:
    df = load_data()

    section("ÖRNEKLEM")

    print(
        f"Gözlem sayısı: {len(df):,}"
    )

    print(
        f"Ülke sayısı: "
        f"{df['iso3c'].nunique():,}"
    )

    print(
        f"Dönem: "
        f"{df['year'].min()}–"
        f"{df['year'].max()}"
    )

    df, pca_weights = (
        construct_pca_portfolio(df)
    )

    df, volatility_weights = (
        construct_inverse_volatility_portfolio(
            df
        )
    )

    df = construct_nonlinearity_variables(
        df
    )

    df, initial_groups = (
        construct_initial_level_groups(df)
    )

    section("PORTFÖY AĞIRLIKLARI")

    print("\nPCA ağırlıkları:")
    print(
        pca_weights
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nTers within-oynaklık ağırlıkları:"
    )

    print(
        volatility_weights
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nBaşlangıç düzeyi grupları:"
    )

    print(
        initial_groups
        .round(4)
        .to_string(index=False)
    )

    all_results = []

    weight_results = (
        run_alternative_weight_models(df)
    )

    all_results.append(
        weight_results
    )

    quadratic_results, marginal_effects = (
        run_quadratic_model(df)
    )

    all_results.append(
        quadratic_results
    )

    heterogeneity_results = (
        run_initial_level_heterogeneity(df)
    )

    all_results.append(
        heterogeneity_results
    )

    difference_tests = (
        coefficient_difference_tests(
            heterogeneity_results,
            df,
        )
    )

    results = pd.concat(
        all_results,
        ignore_index=True,
    )

    key_results = summarize_key_results(
        results
    )

    results.to_csv(
        TABLE_DIR
        / (
            "table_advanced_portfolio_"
            "robustness_all_results.csv"
        ),
        index=False,
        encoding="utf-8-sig",
    )

    key_results.to_csv(
        TABLE_DIR
        / (
            "table_advanced_portfolio_"
            "robustness_key_results.csv"
        ),
        index=False,
        encoding="utf-8-sig",
    )

    pca_weights.to_csv(
        TABLE_DIR
        / "table_pca_portfolio_weights.csv",
        index=False,
        encoding="utf-8-sig",
    )

    volatility_weights.to_csv(
        TABLE_DIR
        / (
            "table_inverse_volatility_"
            "weights.csv"
        ),
        index=False,
        encoding="utf-8-sig",
    )

    initial_groups.to_csv(
        TABLE_DIR
        / (
            "table_initial_econtech_"
            "groups.csv"
        ),
        index=False,
        encoding="utf-8-sig",
    )

    marginal_effects.to_csv(
        TABLE_DIR
        / (
            "table_quadratic_"
            "marginal_effects.csv"
        ),
        index=False,
        encoding="utf-8-sig",
    )

    difference_tests.to_csv(
        TABLE_DIR
        / (
            "table_initial_level_"
            "slope_differences.csv"
        ),
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "\nQUADRATIC MARJİNAL ETKİLER"
    )

    print(
        marginal_effects
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nBAŞLANGIÇ GRUBU EĞİM FARKLARI"
    )

    print(
        difference_tests
        .round(4)
        .to_string(index=False)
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
        "pca_explained_variance_ratio":
            float(
                pca_weights[
                    "explained_variance_ratio"
                ].iloc[0]
            ),
        "pca_weights": {
            row["goal"]: float(
                row["pca_weight"]
            )
            for _, row
            in pca_weights.iterrows()
        },
        "inverse_volatility_weights": {
            row["goal"]: float(
                row[
                    "inverse_volatility_weight"
                ]
            )
            for _, row
            in volatility_weights.iterrows()
        },
        "models_completed": sorted(
            results["model"]
            .dropna()
            .unique()
            .tolist()
        ),
    }

    with (
        OUTPUT_DIR
        / (
            "advanced_portfolio_"
            "robustness_summary.json"
        )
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

    print("\n" + "=" * 112)
    print(
        "İLERİ PORTFÖY SAĞLAMLIK "
        "ANALİZLERİ TAMAMLANDI"
    )
    print("=" * 112)


if __name__ == "__main__":
    main()