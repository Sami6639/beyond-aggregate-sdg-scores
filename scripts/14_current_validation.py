from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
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


CURRENT_FILE = (
    PROCESSED_DIR
    / "current_validation_stable_2015_2025.csv"
)

NONOVERLAP_FILE = (
    PROCESSED_DIR
    / "current_validation_nonoverlap_windows.csv"
)

TARGET = "economic_technology_portfolio_stable"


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


def load_current() -> pd.DataFrame:
    df = pd.read_csv(CURRENT_FILE)

    df["year"] = pd.to_numeric(
        df["year"],
        errors="coerce",
    )

    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)

    df["strict_coverage_sample"] = (
        df["strict_coverage_sample"]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
    )

    df = df[
        df["strict_coverage_sample"]
    ].copy()

    numeric_columns = [
        "happiness_3yr_average",
        TARGET,
        "sdg_index_stable",
        "sdg_balance_cv_stable",
        "goal7_score_stable",
        "goal8_score_stable",
        "goal9_score_stable",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    return df.sort_values(
        ["iso3c", "year"]
    ).reset_index(drop=True)


def estimate_panel(
    df: pd.DataFrame,
    model_name: str,
    regressors: list[str],
) -> pd.DataFrame:
    required = [
        "iso3c",
        "year",
        "happiness_3yr_average",
        *regressors,
    ]

    model_df = (
        df[required]
        .dropna()
        .copy()
        .set_index(["iso3c", "year"])
    )

    formula = (
        "happiness_3yr_average ~ 1 + "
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
                "observations": int(result.nobs),
                "entities": int(
                    model_df.index
                    .get_level_values("iso3c")
                    .nunique()
                ),
                "within_r2": float(
                    result.rsquared_within
                ),
                "estimator": "TWFE_entity_clustered",
            }
        )

    return pd.DataFrame(rows)


def estimate_nonoverlap(
    df: pd.DataFrame,
) -> pd.DataFrame:
    sample = df[
        df["year"].isin(
            [2015, 2018, 2021, 2024]
        )
    ].copy()

    return estimate_panel(
        df=sample,
        model_name="V4_Nonoverlapping_Windows",
        regressors=[TARGET],
    )


def estimate_2025_cross_section(
    df: pd.DataFrame,
) -> pd.DataFrame:
    sample = df[
        df["year"] == 2025
    ].dropna(
        subset=[
            "happiness_3yr_average",
            TARGET,
            "sdg_index_stable",
        ]
    ).copy()

    formula = (
        "happiness_3yr_average ~ "
        + TARGET
        + " + sdg_index_stable"
    )

    result = smf.ols(
        formula=formula,
        data=sample,
    ).fit(cov_type="HC3")

    rows = []

    for variable in [
        TARGET,
        "sdg_index_stable",
    ]:
        rows.append(
            {
                "model": "V5_Cross_Section_2025",
                "variable": variable,
                "coefficient": float(
                    result.params[variable]
                ),
                "std_error": float(
                    result.bse[variable]
                ),
                "t_stat": float(
                    result.tvalues[variable]
                ),
                "p_value": float(
                    result.pvalues[variable]
                ),
                "stars": stars(
                    result.pvalues[variable]
                ),
                "observations": int(result.nobs),
                "entities": int(
                    sample["iso3c"].nunique()
                ),
                "within_r2": float(
                    result.rsquared
                ),
                "estimator": "Cross_section_HC3",
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    df = load_current()

    print("=" * 100)
    print("2015–2025 GÜNCEL DOĞRULAMA")
    print("=" * 100)
    print(f"Gözlem sayısı: {len(df):,}")
    print(f"Ülke sayısı: {df['iso3c'].nunique():,}")
    print(f"Dönem: {df['year'].min()}–{df['year'].max()}")

    results = []

    specifications = [
        (
            "V1_EconTech",
            [TARGET],
        ),
        (
            "V2_Total_SDG",
            ["sdg_index_stable"],
        ),
        (
            "V3_EconTech_and_Total",
            [
                TARGET,
                "sdg_index_stable",
            ],
        ),
        (
            "V6_Goals_7_8_9",
            [
                "goal7_score_stable",
                "goal8_score_stable",
                "goal9_score_stable",
            ],
        ),
        (
            "V7_EconTech_and_Balance",
            [
                TARGET,
                "sdg_balance_cv_stable",
            ],
        ),
    ]

    for model_name, regressors in specifications:
        try:
            print(f"Tahmin ediliyor: {model_name}")

            results.append(
                estimate_panel(
                    df=df,
                    model_name=model_name,
                    regressors=regressors,
                )
            )

        except Exception as exc:
            print(
                f"HATA — {model_name}: {exc}"
            )

    try:
        results.append(
            estimate_nonoverlap(df)
        )
    except Exception as exc:
        print(
            f"HATA — Non-overlap: {exc}"
        )

    try:
        results.append(
            estimate_2025_cross_section(df)
        )
    except Exception as exc:
        print(
            f"HATA — 2025 cross-section: {exc}"
        )

    if not results:
        raise RuntimeError(
            "Hiçbir doğrulama modeli çalışmadı."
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
        / "table_current_validation_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    key_variables = [
        TARGET,
        "sdg_index_stable",
        "goal7_score_stable",
        "goal8_score_stable",
        "goal9_score_stable",
        "sdg_balance_cv_stable",
    ]

    key = table[
        table["variable"].isin(
            key_variables
        )
    ].copy()

    key.to_csv(
        TABLE_DIR
        / "table_current_validation_key_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nANA SONUÇLAR")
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
                "estimator",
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
        "period": [
            int(df["year"].min()),
            int(df["year"].max()),
        ],
        "models_completed": sorted(
            table["model"]
            .unique()
            .tolist()
        ),
    }

    with (
        OUTPUT_DIR
        / "current_validation_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 100)
    print("GÜNCEL DOĞRULAMA ANALİZLERİ TAMAMLANDI")
    print("=" * 100)


if __name__ == "__main__":
    main()