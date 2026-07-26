from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf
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

    # Kritik düzeltme: nullable Int64 değil, normal int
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

    df[f"{TARGET}_lag1"] = group[TARGET].shift(1)
    df[f"{TARGET}_lag2"] = group[TARGET].shift(2)
    df[f"{TARGET}_lead1"] = group[TARGET].shift(-1)
    df[f"{TARGET}_lead2"] = group[TARGET].shift(-2)

    df["happiness_lag1"] = group["happiness"].shift(1)
    df["happiness_lead1"] = group["happiness"].shift(-1)

    df["delta_happiness"] = group["happiness"].diff()
    df[f"delta_{TARGET}"] = group[TARGET].diff()

    for control in CORE_CONTROLS:
        df[f"delta_{control}"] = group[control].diff()

    df["country_time_index"] = (
        df["year"] - df["year"].min()
    ).astype(float)

    return df


def result_row(
    model_name: str,
    variable: str,
    result,
    observations: int,
    entities: int,
    estimator: str,
) -> dict:
    return {
        "model": model_name,
        "variable": variable,
        "coefficient": float(result.params[variable]),
        "std_error": float(result.bse[variable]),
        "t_stat": float(result.tvalues[variable]),
        "p_value": float(result.pvalues[variable]),
        "stars": stars(result.pvalues[variable]),
        "observations": int(observations),
        "entities": int(entities),
        "estimator": estimator,
    }


def first_difference(df: pd.DataFrame) -> list[dict]:
    regressors = [
        f"delta_{TARGET}",
        *[
            f"delta_{control}"
            for control in CORE_CONTROLS
        ],
    ]

    required = [
        "iso3c",
        "year",
        "delta_happiness",
        *regressors,
    ]

    model_df = df[required].dropna().copy()

    formula = (
        "delta_happiness ~ "
        + " + ".join(regressors)
        + " + C(year)"
    )

    result = smf.ols(
        formula=formula,
        data=model_df,
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": model_df["iso3c"]},
    )

    return [
        result_row(
            model_name="F1_First_Difference",
            variable=f"delta_{TARGET}",
            result=result,
            observations=int(result.nobs),
            entities=model_df["iso3c"].nunique(),
            estimator="First_difference_clustered",
        )
    ]


def country_trends(df: pd.DataFrame) -> list[dict]:
    required = [
        "iso3c",
        "year",
        "happiness",
        TARGET,
        "country_time_index",
        *CORE_CONTROLS,
    ]

    model_df = df[required].dropna().copy()

    formula = (
        "happiness ~ "
        + TARGET
        + " + "
        + " + ".join(CORE_CONTROLS)
        + " + C(iso3c) + C(year)"
        + " + C(iso3c):country_time_index"
    )

    result = smf.ols(
        formula=formula,
        data=model_df,
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": model_df["iso3c"]},
    )

    return [
        result_row(
            model_name="F2_Country_Specific_Trends",
            variable=TARGET,
            result=result,
            observations=int(result.nobs),
            entities=model_df["iso3c"].nunique(),
            estimator="Country_trends_clustered",
        )
    ]


def reverse_direction_model(df: pd.DataFrame) -> list[dict]:
    required = [
        "iso3c",
        "year",
        TARGET,
        "happiness_lag1",
        *CORE_CONTROLS,
    ]

    model_df = (
        df[required]
        .dropna()
        .copy()
        .set_index(["iso3c", "year"])
    )

    formula = (
        f"{TARGET} ~ 1 + happiness_lag1 + "
        + " + ".join(CORE_CONTROLS)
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

    variable = "happiness_lag1"

    return [
        {
            "model": "F3_Reverse_Direction",
            "variable": variable,
            "coefficient": float(result.params[variable]),
            "std_error": float(result.std_errors[variable]),
            "t_stat": float(result.tstats[variable]),
            "p_value": float(result.pvalues[variable]),
            "stars": stars(result.pvalues[variable]),
            "observations": int(result.nobs),
            "entities": int(
                model_df.index
                .get_level_values("iso3c")
                .nunique()
            ),
            "estimator": "TWFE_entity_clustered",
        }
    ]


def distributed_lead_lag(df: pd.DataFrame) -> list[dict]:
    regressors = [
        f"{TARGET}_lag2",
        f"{TARGET}_lag1",
        TARGET,
        f"{TARGET}_lead1",
        f"{TARGET}_lead2",
        *CORE_CONTROLS,
    ]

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
        .set_index(["iso3c", "year"])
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

    for variable in [
        f"{TARGET}_lag2",
        f"{TARGET}_lag1",
        TARGET,
        f"{TARGET}_lead1",
        f"{TARGET}_lead2",
    ]:
        rows.append(
            {
                "model": "F4_Distributed_Lead_Lag",
                "variable": variable,
                "coefficient": float(result.params[variable]),
                "std_error": float(result.std_errors[variable]),
                "t_stat": float(result.tstats[variable]),
                "p_value": float(result.pvalues[variable]),
                "stars": stars(result.pvalues[variable]),
                "observations": int(result.nobs),
                "entities": int(
                    model_df.index
                    .get_level_values("iso3c")
                    .nunique()
                ),
                "estimator": "TWFE_entity_clustered",
            }
        )

    return rows


def main() -> None:
    df = load_data()

    print("=" * 100)
    print("DÜZELTİLMİŞ ZAMANSAL VE TERS YÖNLÜLÜK TESTLERİ")
    print("=" * 100)

    rows = []

    for name, function in [
        ("First difference", first_difference),
        ("Country trends", country_trends),
        ("Reverse direction", reverse_direction_model),
        ("Distributed lead-lag", distributed_lead_lag),
    ]:
        try:
            print(f"Çalıştırılıyor: {name}")
            rows.extend(function(df))
        except Exception as exc:
            print(f"HATA — {name}: {exc}")

    if not rows:
        raise RuntimeError(
            "Düzeltilmiş modellerin hiçbiri çalışmadı."
        )

    results = pd.DataFrame(rows)

    results["estimate"] = (
        results["coefficient"]
        .round(4)
        .astype(str)
        + results["stars"]
    )

    results.to_csv(
        TABLE_DIR
        / "table_temporal_falsification_corrected.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nANA SONUÇLAR")
    print(
        results[
            [
                "model",
                "variable",
                "estimate",
                "std_error",
                "p_value",
                "observations",
                "entities",
                "estimator",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    metadata = {
        "observations": int(len(df)),
        "countries": int(df["iso3c"].nunique()),
        "models_completed": sorted(
            results["model"].unique().tolist()
        ),
    }

    with (
        OUTPUT_DIR
        / "temporal_falsification_corrected_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 100)
    print("DÜZELTİLMİŞ ZAMANSAL TESTLER TAMAMLANDI")
    print("=" * 100)


if __name__ == "__main__":
    main()