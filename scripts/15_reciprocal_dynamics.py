from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS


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

TARGET = "economic_technology_portfolio_stable"

CORE_CONTROLS = [
    "log_gdp_whr",
    "social_support",
    "healthy_life_expectancy",
    "freedom",
    "generosity",
    "corruption_perception",
]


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

    df = df[
        df["strict_coverage_sample"].astype(bool)
    ].copy()

    df["year"] = pd.to_numeric(
        df["year"],
        errors="coerce",
    )

    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)

    numeric_columns = [
        "happiness",
        TARGET,
        *CORE_CONTROLS,
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.sort_values(
        ["iso3c", "year"]
    ).reset_index(drop=True)

    group = df.groupby("iso3c")

    df["happiness_lag1"] = (
        group["happiness"].shift(1)
    )

    df["happiness_lag2"] = (
        group["happiness"].shift(2)
    )

    df[f"{TARGET}_lag1"] = (
        group[TARGET].shift(1)
    )

    df[f"{TARGET}_lag2"] = (
        group[TARGET].shift(2)
    )

    return df


def balanced_sample(
    df: pd.DataFrame,
) -> pd.DataFrame:
    counts = (
        df.groupby("iso3c")["year"]
        .nunique()
    )

    countries = counts[
        counts == 9
    ].index

    return df[
        df["iso3c"].isin(countries)
    ].copy()


def estimate_model(
    df: pd.DataFrame,
    model_name: str,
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

    result = model.fit(
        cov_type="clustered",
        cluster_entity=True,
    )

    rows = []

    for variable in result.params.index:
        rows.append(
            {
                "model": model_name,
                "dependent": dependent,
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
                "estimator": (
                    "Dynamic_TWFE_entity_clustered"
                ),
            }
        )

    return pd.DataFrame(rows)


def standardize_within(
    df: pd.DataFrame,
) -> pd.DataFrame:
    result = df.copy()

    variables = [
        "happiness",
        TARGET,
    ]

    for variable in variables:
        country_mean = (
            result.groupby("iso3c")[variable]
            .transform("mean")
        )

        within = (
            result[variable]
            - country_mean
        )

        within_std = within.std(ddof=1)

        result[f"{variable}_within_z"] = (
            within / within_std
        )

    group = result.groupby("iso3c")

    result["happiness_within_z_lag1"] = (
        group["happiness_within_z"]
        .shift(1)
    )

    result[f"{TARGET}_within_z_lag1"] = (
        group[f"{TARGET}_within_z"]
        .shift(1)
    )

    return result


def main() -> None:
    df = load_data()
    balanced = balanced_sample(df)

    print("=" * 105)
    print("KARŞILIKLI KALKINMA–MUTLULUK DİNAMİKLERİ")
    print("=" * 105)
    print(f"Ana panel gözlemleri: {len(df):,}")
    print(f"Ana panel ülkeleri: {df['iso3c'].nunique():,}")
    print(
        f"Dengeli panel gözlemleri: "
        f"{len(balanced):,}"
    )
    print(
        f"Dengeli panel ülkeleri: "
        f"{balanced['iso3c'].nunique():,}"
    )

    results = []

    specifications = [
        (
            df,
            "R1_EconTech_to_Happiness",
            "happiness",
            [
                "happiness_lag1",
                f"{TARGET}_lag1",
                *CORE_CONTROLS,
            ],
        ),
        (
            df,
            "R2_Happiness_to_EconTech",
            TARGET,
            [
                f"{TARGET}_lag1",
                "happiness_lag1",
                *CORE_CONTROLS,
            ],
        ),
        (
            df,
            "R3_Two_Lag_Happiness",
            "happiness",
            [
                "happiness_lag1",
                "happiness_lag2",
                f"{TARGET}_lag1",
                f"{TARGET}_lag2",
                *CORE_CONTROLS,
            ],
        ),
        (
            df,
            "R4_Two_Lag_EconTech",
            TARGET,
            [
                f"{TARGET}_lag1",
                f"{TARGET}_lag2",
                "happiness_lag1",
                "happiness_lag2",
                *CORE_CONTROLS,
            ],
        ),
        (
            balanced,
            "R5_Balanced_EconTech_to_Happiness",
            "happiness",
            [
                "happiness_lag1",
                f"{TARGET}_lag1",
                *CORE_CONTROLS,
            ],
        ),
        (
            balanced,
            "R6_Balanced_Happiness_to_EconTech",
            TARGET,
            [
                f"{TARGET}_lag1",
                "happiness_lag1",
                *CORE_CONTROLS,
            ],
        ),
    ]

    for (
        sample,
        model_name,
        dependent,
        regressors,
    ) in specifications:
        try:
            print(f"Tahmin ediliyor: {model_name}")

            results.append(
                estimate_model(
                    df=sample,
                    model_name=model_name,
                    dependent=dependent,
                    regressors=regressors,
                )
            )

        except Exception as exc:
            print(
                f"HATA — {model_name}: {exc}"
            )

    standardized = standardize_within(df)

    try:
        results.append(
            estimate_model(
                df=standardized,
                model_name=(
                    "R7_Standardized_"
                    "EconTech_to_Happiness"
                ),
                dependent="happiness_within_z",
                regressors=[
                    "happiness_within_z_lag1",
                    f"{TARGET}_within_z_lag1",
                ],
            )
        )
    except Exception as exc:
        print(
            "HATA — standartlaştırılmış "
            f"EconTech→Happiness: {exc}"
        )

    try:
        results.append(
            estimate_model(
                df=standardized,
                model_name=(
                    "R8_Standardized_"
                    "Happiness_to_EconTech"
                ),
                dependent=f"{TARGET}_within_z",
                regressors=[
                    f"{TARGET}_within_z_lag1",
                    "happiness_within_z_lag1",
                ],
            )
        )
    except Exception as exc:
        print(
            "HATA — standartlaştırılmış "
            f"Happiness→EconTech: {exc}"
        )

    if not results:
        raise RuntimeError(
            "Karşılıklı modellerin hiçbiri çalışmadı."
        )

    table = pd.concat(
        results,
        ignore_index=True,
    )

    table["estimate"] = (
        table["coefficient"]
        .round(4)
        .astype(str)
        + table["stars"]
    )

    table.to_csv(
        TABLE_DIR
        / "table_reciprocal_dynamics_all_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    key_variables = [
        "happiness_lag1",
        "happiness_lag2",
        f"{TARGET}_lag1",
        f"{TARGET}_lag2",
        "happiness_within_z_lag1",
        f"{TARGET}_within_z_lag1",
    ]

    key = table[
        table["variable"].isin(
            key_variables
        )
    ].copy()

    key.to_csv(
        TABLE_DIR
        / "table_reciprocal_dynamics_key_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nANA KARŞILIKLI DİNAMİK SONUÇLARI")
    print(
        key[
            [
                "model",
                "dependent",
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

    metadata = {
        "observations": int(len(df)),
        "countries": int(
            df["iso3c"].nunique()
        ),
        "balanced_observations": int(
            len(balanced)
        ),
        "balanced_countries": int(
            balanced["iso3c"].nunique()
        ),
        "models_completed": sorted(
            table["model"]
            .unique()
            .tolist()
        ),
        "methodological_note": (
            "Dynamic TWFE estimates are complementary "
            "because the short time dimension may create "
            "lagged-dependent-variable bias."
        ),
    }

    with (
        OUTPUT_DIR
        / "reciprocal_dynamics_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 105)
    print("KARŞILIKLI DİNAMİK MODELLER TAMAMLANDI")
    print("=" * 105)


if __name__ == "__main__":
    main()