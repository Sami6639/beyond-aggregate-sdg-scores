from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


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
    PROCESSED_DIR / "master_panel_annual_2015_2023.csv"
)

CURRENT_FILE = (
    PROCESSED_DIR / "current_validation_2015_2025.csv"
)

CULTURE_FILE = (
    PROCESSED_DIR / "master_panel_culture_2015_2023.csv"
)


MIN_INDICATOR_PANEL_COVERAGE = 0.80
MIN_GOAL_INTERNAL_COVERAGE = 0.50
MIN_VALID_GOALS = 15

EXCLUDED_INDICATORS = {
    "n_sdg3_swb",
}


PORTFOLIOS = {
    "human_wellbeing_portfolio_stable": [1, 2, 3, 4, 5, 10],
    "economic_technology_portfolio_stable": [7, 8, 9],
    "ecological_portfolio_stable": [6, 12, 13, 14, 15],
    "institutional_social_portfolio_stable": [11, 16, 17],
}


def section(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def identify_normalized_indicators(
    df: pd.DataFrame,
) -> dict[int, list[str]]:
    pattern = re.compile(r"^n_sdg(\d+)_")
    goal_map: dict[int, list[str]] = {}

    for column in df.columns:
        match = pattern.match(str(column))

        if not match:
            continue

        goal = int(match.group(1))

        if 1 <= goal <= 17 and column not in EXCLUDED_INDICATORS:
            goal_map.setdefault(goal, []).append(column)

    return goal_map


def select_stable_indicators(
    df: pd.DataFrame,
    goal_map: dict[int, list[str]],
) -> tuple[dict[int, list[str]], pd.DataFrame]:
    section("SABİT BİLEŞİMLİ GÖSTERGE SEÇİMİ")

    stable_map: dict[int, list[str]] = {}
    audit_rows = []

    for goal in range(1, 18):
        candidates = goal_map.get(goal, [])
        stable_columns = []

        for column in candidates:
            coverage = float(df[column].notna().mean())

            selected = (
                coverage >= MIN_INDICATOR_PANEL_COVERAGE
            )

            if selected:
                stable_columns.append(column)

            audit_rows.append(
                {
                    "goal": goal,
                    "indicator": column,
                    "panel_coverage": coverage,
                    "selected_stable": selected,
                }
            )

        stable_map[goal] = stable_columns

        print(
            f"SDG {goal:02d}: "
            f"{len(stable_columns)}/{len(candidates)} "
            "gösterge sabit sepete alındı"
        )

    audit = pd.DataFrame(audit_rows)

    audit.to_csv(
        TABLE_DIR / "stable_indicator_selection.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return stable_map, audit


def create_stable_measures(
    df: pd.DataFrame,
    stable_map: dict[int, list[str]],
) -> pd.DataFrame:
    result = df.copy()

    valid_goal_columns = []

    for goal in range(1, 18):
        columns = stable_map.get(goal, [])

        score_column = f"goal{goal}_score_stable"
        ratio_column = f"goal{goal}_coverage_ratio_stable"
        valid_column = f"goal{goal}_valid_stable"

        if not columns:
            result[score_column] = np.nan
            result[ratio_column] = 0.0
            result[valid_column] = False
            continue

        for column in columns:
            result[column] = numeric(result[column])

        result[ratio_column] = (
            result[columns].notna().sum(axis=1)
            / len(columns)
        )

        result[valid_column] = (
            result[ratio_column]
            >= MIN_GOAL_INTERNAL_COVERAGE
        )

        raw_score = result[columns].mean(
            axis=1,
            skipna=True,
        )

        result[score_column] = raw_score.where(
            result[valid_column],
            np.nan,
        )

        valid_goal_columns.append(score_column)

    result["valid_goal_count_stable"] = result[
        valid_goal_columns
    ].notna().sum(axis=1)

    result["strict_coverage_sample"] = (
        result["valid_goal_count_stable"]
        >= MIN_VALID_GOALS
    )

    result["sdg_index_stable"] = result[
        valid_goal_columns
    ].mean(axis=1, skipna=True)

    result.loc[
        ~result["strict_coverage_sample"],
        "sdg_index_stable",
    ] = np.nan

    for portfolio_name, goals in PORTFOLIOS.items():
        columns = [
            f"goal{goal}_score_stable"
            for goal in goals
        ]

        result[portfolio_name] = result[
            columns
        ].mean(axis=1, skipna=True)

        result[f"{portfolio_name}_valid_goals"] = result[
            columns
        ].notna().sum(axis=1)

    goal_matrix_columns = [
        f"goal{goal}_score_stable"
        for goal in range(1, 18)
    ]

    goal_mean = result[
        goal_matrix_columns
    ].mean(axis=1, skipna=True)

    goal_std = result[
        goal_matrix_columns
    ].std(axis=1, skipna=True, ddof=0)

    result["sdg_goal_dispersion_stable"] = goal_std

    result["sdg_balance_cv_stable"] = np.where(
        goal_mean > 0,
        1 - goal_std / goal_mean,
        np.nan,
    )

    result["sdg_balance_cv_stable"] = result[
        "sdg_balance_cv_stable"
    ].clip(lower=0, upper=1)

    result["social_ecological_gap_stable"] = (
        result["human_wellbeing_portfolio_stable"]
        - result["ecological_portfolio_stable"]
    )

    result["economic_ecological_gap_stable"] = (
        result["economic_technology_portfolio_stable"]
        - result["ecological_portfolio_stable"]
    )

    return result


def summarize(
    df: pd.DataFrame,
    dataset_name: str,
    happiness_column: str,
) -> dict:
    section(dataset_name)

    strict = df[df["strict_coverage_sample"]].copy()

    correlation_published = df[
        [happiness_column, "sdg_index_published"]
    ].corr().iloc[0, 1]

    correlation_rebuilt = df[
        [happiness_column, "sdg_index_rebuilt"]
    ].corr().iloc[0, 1]

    correlation_stable = strict[
        [happiness_column, "sdg_index_stable"]
    ].corr().iloc[0, 1]

    index_agreement = strict[
        ["sdg_index_rebuilt", "sdg_index_stable"]
    ].corr().iloc[0, 1]

    print(f"Tüm gözlemler: {len(df):,}")
    print(f"Katı kapsama gözlemleri: {len(strict):,}")
    print(
        f"Katı kapsama oranı: "
        f"{len(strict) / len(df):.3%}"
    )
    print(
        f"Katı örneklem ülke sayısı: "
        f"{strict['iso3c'].nunique():,}"
    )
    print(
        f"Mutluluk–yayımlanmış SDG korelasyonu: "
        f"{correlation_published:.4f}"
    )
    print(
        f"Mutluluk–yeniden oluşturulmuş SDG korelasyonu: "
        f"{correlation_rebuilt:.4f}"
    )
    print(
        f"Mutluluk–sabit bileşimli SDG korelasyonu: "
        f"{correlation_stable:.4f}"
    )
    print(
        f"Yeniden oluşturulmuş–sabit bileşimli "
        f"endeks korelasyonu: {index_agreement:.4f}"
    )

    yearly = (
        df.groupby("year")
        .agg(
            observations=("iso3c", "size"),
            strict_observations=(
                "strict_coverage_sample",
                "sum",
            ),
            mean_valid_goals=(
                "valid_goal_count_stable",
                "mean",
            ),
        )
        .reset_index()
    )

    print("\nYıllara göre katı örneklem:")
    print(yearly.round(3).to_string(index=False))

    return {
        "dataset": dataset_name,
        "observations": int(len(df)),
        "strict_observations": int(len(strict)),
        "strict_share": float(len(strict) / len(df)),
        "strict_countries": int(
            strict["iso3c"].nunique()
        ),
        "corr_happiness_published": float(
            correlation_published
        ),
        "corr_happiness_rebuilt": float(
            correlation_rebuilt
        ),
        "corr_happiness_stable": float(
            correlation_stable
        ),
        "corr_rebuilt_stable": float(
            index_agreement
        ),
        "yearly": yearly.to_dict(orient="records"),
    }


def main() -> None:
    annual = pd.read_csv(ANNUAL_FILE)
    current = pd.read_csv(CURRENT_FILE)
    culture = pd.read_csv(CULTURE_FILE)

    goal_map = identify_normalized_indicators(annual)

    stable_map, selection_audit = select_stable_indicators(
        annual,
        goal_map,
    )

    annual_stable = create_stable_measures(
        annual,
        stable_map,
    )

    current_stable = create_stable_measures(
        current,
        stable_map,
    )

    culture_stable = create_stable_measures(
        culture,
        stable_map,
    )

    reports = {
        "annual": summarize(
            annual_stable,
            "ANA YILLIK PANEL",
            "happiness",
        ),
        "current": summarize(
            current_stable,
            "GÜNCEL DOĞRULAMA PANELİ",
            "happiness_3yr_average",
        ),
        "culture": summarize(
            culture_stable,
            "KÜLTÜR MEKANİZMA PANELİ",
            "happiness",
        ),
    }

    annual_stable.to_csv(
        PROCESSED_DIR
        / "master_panel_annual_stable_2015_2023.csv",
        index=False,
        encoding="utf-8-sig",
    )

    current_stable.to_csv(
        PROCESSED_DIR
        / "current_validation_stable_2015_2025.csv",
        index=False,
        encoding="utf-8-sig",
    )

    culture_stable.to_csv(
        PROCESSED_DIR
        / "master_panel_culture_stable_2015_2023.csv",
        index=False,
        encoding="utf-8-sig",
    )

    strict_annual = annual_stable[
        annual_stable["strict_coverage_sample"]
    ].copy()

    strict_annual.to_csv(
        PROCESSED_DIR
        / "master_panel_annual_strict_2015_2023.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metadata = {
        "minimum_indicator_panel_coverage": (
            MIN_INDICATOR_PANEL_COVERAGE
        ),
        "minimum_goal_internal_coverage": (
            MIN_GOAL_INTERNAL_COVERAGE
        ),
        "minimum_valid_goals": MIN_VALID_GOALS,
        "excluded_indicators": sorted(
            EXCLUDED_INDICATORS
        ),
        "stable_goal_map": {
            str(goal): columns
            for goal, columns in stable_map.items()
        },
        "reports": reports,
    }

    with (
        OUTPUT_DIR / "stable_sdg_measure_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print("\n" + "=" * 100)
    print("SABİT BİLEŞİMLİ SDG ÖLÇÜLERİ TAMAMLANDI")
    print("=" * 100)


if __name__ == "__main__":
    main()