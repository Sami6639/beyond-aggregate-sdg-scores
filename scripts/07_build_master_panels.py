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
RAW_DIR = PROJECT_DIR / "raw_data"
LEGACY_DIR = RAW_DIR / "legacy"
PROCESSED_DIR = PROJECT_DIR / "processed_data"
OUTPUT_DIR = PROJECT_DIR / "outputs"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


SDR_FILE = RAW_DIR / "database_2026.xlsx"
WHR_FILE = LEGACY_DIR / "Research_data.xlsx"
OWID_FILE = RAW_DIR / "owid_happiness_cantril_ladder.csv"


def log(message: str) -> None:
    print(message)


def clean_iso3(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.upper()
        .replace({"": pd.NA, "NAN": pd.NA})
    )


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def load_backdated_sdg() -> pd.DataFrame:
    log("=" * 90)
    log("1. SDR 2026 geriye dönük SDG paneli okunuyor")
    log("=" * 90)

    df = pd.read_excel(
        SDR_FILE,
        sheet_name="Backdated SDG Index",
    )

    df.columns = [str(column).strip() for column in df.columns]

    required = {"id", "country", "year", "sdgi_s"}
    missing = required.difference(df.columns)

    if missing:
        raise ValueError(
            f"Backdated SDG Index sayfasında eksik sütunlar: {missing}"
        )

    df = df.rename(
        columns={
            "id": "iso3c",
            "country": "country_sdr",
            "year": "year",
            "indexreg_": "sdr_region",
            "sdgi_s": "sdg_index_published",
        }
    )

    df["iso3c"] = clean_iso3(df["iso3c"])
    df["year"] = numeric(df["year"]).astype("Int64")
    df["sdg_index_published"] = numeric(
        df["sdg_index_published"]
    )

    df = df[
        df["iso3c"].notna()
        & df["year"].between(2015, 2025)
    ].copy()

    normalized_columns = [
        column
        for column in df.columns
        if column.startswith("n_sdg")
    ]

    for column in normalized_columns:
        df[column] = numeric(df[column])

    log(f"SDR satır sayısı: {len(df):,}")
    log(f"SDR ülke sayısı: {df['iso3c'].nunique():,}")
    log(
        f"SDR dönemi: {int(df['year'].min())}–"
        f"{int(df['year'].max())}"
    )
    log(f"Normalize gösterge sayısı: {len(normalized_columns)}")

    return df


def identify_goal_columns(
    df: pd.DataFrame,
) -> dict[int, list[str]]:
    goal_map: dict[int, list[str]] = {}

    pattern = re.compile(r"^n_sdg(\d+)_")

    for column in df.columns:
        match = pattern.match(column)

        if not match:
            continue

        goal_number = int(match.group(1))

        if 1 <= goal_number <= 17:
            goal_map.setdefault(goal_number, []).append(column)

    return goal_map


def build_goal_scores(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, list[str]]]:
    log("=" * 90)
    log("2. Döngüsellikten arındırılmış SDG hedef skorları hesaplanıyor")
    log("=" * 90)

    goal_map = identify_goal_columns(df)

    if not goal_map:
        raise ValueError(
            "Normalize SDG gösterge sütunları bulunamadı."
        )

    excluded_variables = {
        "n_sdg3_swb",
    }

    used_goal_map: dict[int, list[str]] = {}

    for goal_number in range(1, 18):
        columns = goal_map.get(goal_number, [])

        cleaned_columns = [
            column
            for column in columns
            if column not in excluded_variables
        ]

        if not cleaned_columns:
            log(
                f"UYARI: SDG {goal_number} için kullanılabilir "
                "normalize gösterge yok."
            )
            df[f"goal{goal_number}_score_rebuilt"] = np.nan
            df[f"goal{goal_number}_coverage"] = 0
            continue

        used_goal_map[goal_number] = cleaned_columns

        df[f"goal{goal_number}_score_rebuilt"] = df[
            cleaned_columns
        ].mean(axis=1, skipna=True)

        df[f"goal{goal_number}_coverage"] = df[
            cleaned_columns
        ].notna().sum(axis=1)

        log(
            f"SDG {goal_number:02d}: "
            f"{len(cleaned_columns)} gösterge"
        )

    goal_score_columns = [
        f"goal{goal_number}_score_rebuilt"
        for goal_number in range(1, 18)
    ]

    df["sdg_index_rebuilt"] = df[
        goal_score_columns
    ].mean(axis=1, skipna=True)

    df["sdg_goal_coverage"] = df[
        goal_score_columns
    ].notna().sum(axis=1)

    return df, used_goal_map


def build_sdg_portfolios(
    df: pd.DataFrame,
) -> pd.DataFrame:
    log("=" * 90)
    log("3. SDG portföyleri ve denge ölçüleri oluşturuluyor")
    log("=" * 90)

    portfolio_definitions = {
        "human_wellbeing_portfolio": [1, 2, 3, 4, 5, 10],
        "economic_technology_portfolio": [7, 8, 9],
        "ecological_portfolio": [6, 12, 13, 14, 15],
        "institutional_social_portfolio": [11, 16, 17],
    }

    for portfolio_name, goals in portfolio_definitions.items():
        columns = [
            f"goal{goal}_score_rebuilt"
            for goal in goals
        ]

        df[portfolio_name] = df[
            columns
        ].mean(axis=1, skipna=True)

        df[f"{portfolio_name}_coverage"] = df[
            columns
        ].notna().sum(axis=1)

    goal_columns = [
        f"goal{goal}_score_rebuilt"
        for goal in range(1, 18)
    ]

    goal_mean = df[goal_columns].mean(axis=1, skipna=True)
    goal_std = df[goal_columns].std(
        axis=1,
        skipna=True,
        ddof=0,
    )

    df["sdg_goal_dispersion"] = goal_std

    df["sdg_balance_cv"] = np.where(
        goal_mean > 0,
        1 - (goal_std / goal_mean),
        np.nan,
    )

    df["sdg_balance_cv"] = df[
        "sdg_balance_cv"
    ].clip(lower=0, upper=1)

    goal_array = df[goal_columns].to_numpy(dtype=float)
    row_sum = np.nansum(goal_array, axis=1)

    shares = np.divide(
        goal_array,
        row_sum[:, None],
        out=np.full_like(goal_array, np.nan),
        where=row_sum[:, None] > 0,
    )

    hhi = np.nansum(shares**2, axis=1)

    df["sdg_concentration_hhi"] = hhi
    df["sdg_diversification"] = 1 - hhi

    df["social_ecological_gap"] = (
        df["human_wellbeing_portfolio"]
        - df["ecological_portfolio"]
    )

    df["economic_ecological_gap"] = (
        df["economic_technology_portfolio"]
        - df["ecological_portfolio"]
    )

    return df


def load_annual_happiness() -> pd.DataFrame:
    log("=" * 90)
    log("4. Gerçek yıllık mutluluk paneli okunuyor")
    log("=" * 90)

    df = pd.read_excel(
        WHR_FILE,
        sheet_name="WHR_coded",
    )

    df.columns = [str(column).strip() for column in df.columns]

    rename_map = {
        "Country": "country_whr",
        "Code": "iso3c",
        "Year": "year",
        "Happy": "happiness",
        "Income": "log_gdp_whr",
        "Support": "social_support",
        "Health": "healthy_life_expectancy",
        "Freedom": "freedom",
        "Generosity": "generosity",
        "Corruption": "corruption_perception",
        "Positive": "positive_affect",
        "Negative": "negative_affect",
    }

    df = df.rename(columns=rename_map)

    df["iso3c"] = clean_iso3(df["iso3c"])
    df["year"] = numeric(df["year"]).astype("Int64")

    numeric_columns = [
        "happiness",
        "log_gdp_whr",
        "social_support",
        "healthy_life_expectancy",
        "freedom",
        "generosity",
        "corruption_perception",
        "positive_affect",
        "negative_affect",
    ]

    for column in numeric_columns:
        df[column] = numeric(df[column])

    df = df[
        df["iso3c"].notna()
        & df["year"].between(2015, 2023)
    ].copy()

    duplicate_count = df.duplicated(
        ["iso3c", "year"]
    ).sum()

    if duplicate_count:
        raise ValueError(
            f"WHR panelinde {duplicate_count} yinelenen ülke-yıl var."
        )

    log(f"WHR satır sayısı: {len(df):,}")
    log(f"WHR ülke sayısı: {df['iso3c'].nunique():,}")
    log(
        f"WHR dönemi: {int(df['year'].min())}–"
        f"{int(df['year'].max())}"
    )

    return df


def load_globe_culture() -> pd.DataFrame:
    log("=" * 90)
    log("5. GLOBE kültür verisi okunuyor")
    log("=" * 90)

    df = pd.read_excel(
        WHR_FILE,
        sheet_name="GLOBE_recoded",
    )

    df.columns = [str(column).strip() for column in df.columns]

    df = df.rename(
        columns={
            "code": "iso3c",
        }
    )

    df["iso3c"] = clean_iso3(df["iso3c"])

    culture_columns = [
        "UA",
        "FO",
        "PD",
        "IC1",
        "HO",
        "PO",
        "IC2",
        "GE",
        "AS",
    ]

    for column in culture_columns:
        df[column] = numeric(df[column])

    df = df.drop_duplicates("iso3c")

    log(f"GLOBE ülke sayısı: {df['iso3c'].nunique():,}")

    return df[
        ["iso3c", "culture_cluster", *culture_columns]
    ].copy()


def load_current_happiness() -> pd.DataFrame:
    log("=" * 90)
    log("6. Güncel üç yıllık mutluluk serisi okunuyor")
    log("=" * 90)

    df = pd.read_csv(OWID_FILE)

    value_columns = [
        column
        for column in df.columns
        if column not in {"Entity", "Code", "Year"}
    ]

    if len(value_columns) != 1:
        raise ValueError(
            "OWID mutluluk dosyasındaki değer sütunu "
            f"belirsiz: {value_columns}"
        )

    value_column = value_columns[0]

    df = df.rename(
        columns={
            "Entity": "country_current",
            "Code": "iso3c",
            "Year": "year",
            value_column: "happiness_3yr_average",
        }
    )

    df["iso3c"] = clean_iso3(df["iso3c"])
    df["year"] = numeric(df["year"]).astype("Int64")
    df["happiness_3yr_average"] = numeric(
        df["happiness_3yr_average"]
    )

    df = df[
        df["iso3c"].notna()
        & df["year"].between(2015, 2025)
    ].copy()

    df["happiness_window_start"] = df["year"] - 2
    df["happiness_window_end"] = df["year"]

    df["nonoverlap_window"] = df["year"].isin(
        [2015, 2018, 2021, 2024]
    )

    log(f"Güncel mutluluk satır sayısı: {len(df):,}")
    log(f"Ülke sayısı: {df['iso3c'].nunique():,}")

    return df


def merge_annual_panel(
    sdg: pd.DataFrame,
    whr: pd.DataFrame,
    culture: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    log("=" * 90)
    log("7. Yıllık ana panel birleştiriliyor")
    log("=" * 90)

    panel = whr.merge(
        sdg,
        on=["iso3c", "year"],
        how="inner",
        validate="one_to_one",
    )

    panel = panel.merge(
        culture,
        on="iso3c",
        how="left",
        validate="many_to_one",
    )

    panel["covid_period"] = panel["year"].between(
        2020,
        2022,
    ).astype(int)

    panel["post_covid_period"] = (
        panel["year"] >= 2023
    ).astype(int)

    panel["pre_covid_period"] = (
        panel["year"] <= 2019
    ).astype(int)

    culture_columns = [
        "UA",
        "FO",
        "PD",
        "IC1",
        "HO",
        "PO",
        "IC2",
        "GE",
        "AS",
    ]

    panel["has_globe_culture"] = panel[
        culture_columns
    ].notna().all(axis=1)

    culture_panel = panel[
        panel["has_globe_culture"]
    ].copy()

    log(f"Ana panel gözlem sayısı: {len(panel):,}")
    log(f"Ana panel ülke sayısı: {panel['iso3c'].nunique():,}")
    log(
        f"Kültür paneli gözlem sayısı: "
        f"{len(culture_panel):,}"
    )
    log(
        f"Kültür paneli ülke sayısı: "
        f"{culture_panel['iso3c'].nunique():,}"
    )

    return panel, culture_panel


def merge_current_panel(
    sdg: pd.DataFrame,
    current_happiness: pd.DataFrame,
    culture: pd.DataFrame,
) -> pd.DataFrame:
    log("=" * 90)
    log("8. 2015–2025 güncel doğrulama paneli oluşturuluyor")
    log("=" * 90)

    panel = current_happiness.merge(
        sdg,
        on=["iso3c", "year"],
        how="inner",
        validate="one_to_one",
    )

    panel = panel.merge(
        culture,
        on="iso3c",
        how="left",
        validate="many_to_one",
    )

    panel["covid_period"] = panel["year"].between(
        2020,
        2022,
    ).astype(int)

    panel["post_covid_period"] = (
        panel["year"] >= 2023
    ).astype(int)

    log(f"Güncel panel gözlem sayısı: {len(panel):,}")
    log(f"Güncel panel ülke sayısı: {panel['iso3c'].nunique():,}")

    return panel


def save_coverage_table(
    annual_panel: pd.DataFrame,
    culture_panel: pd.DataFrame,
    current_panel: pd.DataFrame,
) -> None:
    rows = []

    datasets = {
        "annual_main_panel": annual_panel,
        "culture_mechanism_panel": culture_panel,
        "current_validation_panel": current_panel,
    }

    for dataset_name, df in datasets.items():
        for year, group in df.groupby("year"):
            rows.append(
                {
                    "dataset": dataset_name,
                    "year": int(year),
                    "observations": int(len(group)),
                    "countries": int(
                        group["iso3c"].nunique()
                    ),
                    "happiness_nonmissing": int(
                        group[
                            "happiness"
                            if "happiness" in group.columns
                            else "happiness_3yr_average"
                        ].notna().sum()
                    ),
                    "sdg_index_nonmissing": int(
                        group[
                            "sdg_index_rebuilt"
                        ].notna().sum()
                    ),
                }
            )

    coverage = pd.DataFrame(rows)

    coverage.to_csv(
        OUTPUT_DIR / "panel_coverage_by_year.csv",
        index=False,
        encoding="utf-8-sig",
    )


def main() -> None:
    if not SDR_FILE.exists():
        raise FileNotFoundError(SDR_FILE)

    if not WHR_FILE.exists():
        raise FileNotFoundError(WHR_FILE)

    if not OWID_FILE.exists():
        raise FileNotFoundError(OWID_FILE)

    sdg = load_backdated_sdg()
    sdg, used_goal_map = build_goal_scores(sdg)
    sdg = build_sdg_portfolios(sdg)

    whr = load_annual_happiness()
    culture = load_globe_culture()
    current_happiness = load_current_happiness()

    annual_panel, culture_panel = merge_annual_panel(
        sdg=sdg,
        whr=whr,
        culture=culture,
    )

    current_panel = merge_current_panel(
        sdg=sdg,
        current_happiness=current_happiness,
        culture=culture,
    )

    sdg.to_csv(
        PROCESSED_DIR / "sdr_backdated_rebuilt_2015_2025.csv",
        index=False,
        encoding="utf-8-sig",
    )

    annual_panel.to_csv(
        PROCESSED_DIR / "master_panel_annual_2015_2023.csv",
        index=False,
        encoding="utf-8-sig",
    )

    culture_panel.to_csv(
        PROCESSED_DIR / "master_panel_culture_2015_2023.csv",
        index=False,
        encoding="utf-8-sig",
    )

    current_panel.to_csv(
        PROCESSED_DIR / "current_validation_2015_2025.csv",
        index=False,
        encoding="utf-8-sig",
    )

    nonoverlap_panel = current_panel[
        current_panel["nonoverlap_window"]
    ].copy()

    nonoverlap_panel.to_csv(
        PROCESSED_DIR
        / "current_validation_nonoverlap_windows.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_coverage_table(
        annual_panel=annual_panel,
        culture_panel=culture_panel,
        current_panel=current_panel,
    )

    metadata = {
        "sdr_vintage": 2026,
        "annual_main_period": "2015-2023",
        "current_validation_period": "2015-2025",
        "excluded_from_rebuilt_index": [
            "n_sdg3_swb"
        ],
        "reason_for_exclusion": (
            "Subjective well-being is the dependent variable; "
            "including it in the SDG index would create "
            "mechanical circularity."
        ),
        "goal_indicator_map": {
            str(goal): columns
            for goal, columns in used_goal_map.items()
        },
    }

    with (
        OUTPUT_DIR / "master_panel_metadata.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    log("=" * 90)
    log("TAMAMLANDI")
    log("=" * 90)
    log(
        "Ana panel: "
        "processed_data\\master_panel_annual_2015_2023.csv"
    )
    log(
        "Kültür paneli: "
        "processed_data\\master_panel_culture_2015_2023.csv"
    )
    log(
        "Güncel doğrulama: "
        "processed_data\\current_validation_2015_2025.csv"
    )
    log(
        "Örtüşmeyen pencereler: "
        "processed_data\\current_validation_nonoverlap_windows.csv"
    )


if __name__ == "__main__":
    main()