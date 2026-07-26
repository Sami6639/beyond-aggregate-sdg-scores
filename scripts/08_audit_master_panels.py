from __future__ import annotations

import json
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


ANNUAL_FILE = PROCESSED_DIR / "master_panel_annual_2015_2023.csv"
CULTURE_FILE = PROCESSED_DIR / "master_panel_culture_2015_2023.csv"
CURRENT_FILE = PROCESSED_DIR / "current_validation_2015_2025.csv"
NONOVERLAP_FILE = (
    PROCESSED_DIR / "current_validation_nonoverlap_windows.csv"
)


def section(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def summarize_panel(
    df: pd.DataFrame,
    name: str,
    happiness_col: str,
) -> dict:
    section(name)

    print(f"Boyut: {df.shape}")
    print(f"Ülke sayısı: {df['iso3c'].nunique()}")
    print(f"Dönem: {df['year'].min()}–{df['year'].max()}")

    duplicate_count = df.duplicated(
        ["iso3c", "year"]
    ).sum()

    print(f"Yinelenen ülke-yıl: {duplicate_count}")

    print("\nYıllara göre gözlem sayısı:")
    yearly = (
        df.groupby("year")
        .agg(
            observations=("iso3c", "size"),
            countries=("iso3c", "nunique"),
            happiness_nonmissing=(happiness_col, "count"),
            sdg_published_nonmissing=(
                "sdg_index_published",
                "count",
            ),
            sdg_rebuilt_nonmissing=(
                "sdg_index_rebuilt",
                "count",
            ),
        )
        .reset_index()
    )
    print(yearly.to_string(index=False))

    print("\nTemel değişkenlerde eksiklik (%):")
    key_columns = [
        happiness_col,
        "sdg_index_published",
        "sdg_index_rebuilt",
        "sdg_balance_cv",
        "sdg_diversification",
        "human_wellbeing_portfolio",
        "economic_technology_portfolio",
        "ecological_portfolio",
        "institutional_social_portfolio",
        "social_ecological_gap",
        "economic_ecological_gap",
    ]

    available_columns = [
        column
        for column in key_columns
        if column in df.columns
    ]

    missing = (
        df[available_columns]
        .isna()
        .mean()
        .mul(100)
        .round(2)
        .sort_values(ascending=False)
    )

    print(missing.to_string())

    return {
        "name": name,
        "rows": int(len(df)),
        "countries": int(df["iso3c"].nunique()),
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
        "duplicates": int(duplicate_count),
        "yearly": yearly.to_dict(orient="records"),
        "missing_percent": missing.to_dict(),
    }


def audit_index_reconstruction(
    df: pd.DataFrame,
) -> pd.DataFrame:
    section("YAYIMLANMIŞ VE YENİDEN OLUŞTURULMUŞ SDG ENDEKSİ")

    valid = df[
        [
            "sdg_index_published",
            "sdg_index_rebuilt",
        ]
    ].dropna()

    correlation = valid[
        "sdg_index_published"
    ].corr(
        valid["sdg_index_rebuilt"]
    )

    difference = (
        valid["sdg_index_rebuilt"]
        - valid["sdg_index_published"]
    )

    print(f"Gözlem sayısı: {len(valid)}")
    print(f"Pearson korelasyonu: {correlation:.6f}")
    print(f"Ortalama fark: {difference.mean():.6f}")
    print(f"Medyan fark: {difference.median():.6f}")
    print(f"MAE: {difference.abs().mean():.6f}")
    print(f"RMSE: {np.sqrt(np.mean(difference**2)):.6f}")
    print(
        f"Farkın standart sapması: "
        f"{difference.std(ddof=1):.6f}"
    )

    comparison = df[
        [
            "iso3c",
            "country_sdr",
            "year",
            "sdg_index_published",
            "sdg_index_rebuilt",
        ]
    ].copy()

    comparison["difference"] = (
        comparison["sdg_index_rebuilt"]
        - comparison["sdg_index_published"]
    )

    comparison["absolute_difference"] = (
        comparison["difference"].abs()
    )

    print("\nEn yüksek mutlak fark bulunan 20 gözlem:")
    print(
        comparison
        .sort_values(
            "absolute_difference",
            ascending=False,
        )
        .head(20)
        .to_string(index=False)
    )

    comparison.to_csv(
        TABLE_DIR / "index_reconstruction_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return comparison


def audit_happiness_circularity(
    df: pd.DataFrame,
) -> pd.DataFrame:
    section("MUTLULUK DÖNGÜSELLİĞİ DENETİMİ")

    columns = [
        "happiness",
        "sdg_index_published",
        "sdg_index_rebuilt",
        "goal3_score_rebuilt",
    ]

    existing = [
        column
        for column in columns
        if column in df.columns
    ]

    correlation_matrix = (
        df[existing]
        .corr()
        .round(4)
    )

    print(correlation_matrix.to_string())

    correlation_matrix.to_csv(
        TABLE_DIR / "circularity_correlation_matrix.csv",
        encoding="utf-8-sig",
    )

    return correlation_matrix


def audit_goal_coverage(
    df: pd.DataFrame,
) -> pd.DataFrame:
    section("SDG HEDEF KAPSAMA DENETİMİ")

    rows = []

    for goal in range(1, 18):
        score_col = f"goal{goal}_score_rebuilt"
        coverage_col = f"goal{goal}_coverage"

        if score_col not in df.columns:
            continue

        rows.append(
            {
                "goal": goal,
                "score_nonmissing": int(
                    df[score_col].notna().sum()
                ),
                "score_missing_percent": float(
                    df[score_col].isna().mean() * 100
                ),
                "mean_score": float(
                    df[score_col].mean()
                ),
                "sd_score": float(
                    df[score_col].std()
                ),
                "mean_indicator_coverage": float(
                    df[coverage_col].mean()
                    if coverage_col in df.columns
                    else np.nan
                ),
                "minimum_indicator_coverage": float(
                    df[coverage_col].min()
                    if coverage_col in df.columns
                    else np.nan
                ),
            }
        )

    coverage = pd.DataFrame(rows)

    print(coverage.round(3).to_string(index=False))

    coverage.to_csv(
        TABLE_DIR / "goal_coverage_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return coverage


def audit_country_coverage(
    annual: pd.DataFrame,
    culture: pd.DataFrame,
) -> pd.DataFrame:
    section("ANA PANEL VE KÜLTÜR PANELİ ÜLKE KAPSAMI")

    annual_countries = set(
        annual["iso3c"].dropna().unique()
    )
    culture_countries = set(
        culture["iso3c"].dropna().unique()
    )

    lost = sorted(
        annual_countries - culture_countries
    )

    retained = sorted(
        annual_countries & culture_countries
    )

    print(f"Ana panel ülkeleri: {len(annual_countries)}")
    print(f"Kültür panelinde kalan: {len(retained)}")
    print(f"Kültür verisi olmayan: {len(lost)}")

    print("\nKültür verisi olmayan ülkeler:")
    print(", ".join(lost))

    rows = []

    country_names = (
        annual[
            ["iso3c", "country_whr", "country_sdr"]
        ]
        .drop_duplicates("iso3c")
        .set_index("iso3c")
    )

    for iso3c in sorted(annual_countries):
        rows.append(
            {
                "iso3c": iso3c,
                "country_whr": (
                    country_names.loc[
                        iso3c,
                        "country_whr",
                    ]
                    if iso3c in country_names.index
                    else None
                ),
                "country_sdr": (
                    country_names.loc[
                        iso3c,
                        "country_sdr",
                    ]
                    if iso3c in country_names.index
                    else None
                ),
                "has_globe_culture": (
                    iso3c in culture_countries
                ),
            }
        )

    country_coverage = pd.DataFrame(rows)

    country_coverage.to_csv(
        TABLE_DIR / "country_coverage_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return country_coverage


def audit_time_invariant_variables(
    culture: pd.DataFrame,
) -> pd.DataFrame:
    section("KÜLTÜR DEĞİŞKENLERİ ZAMAN-SABİTLİK DENETİMİ")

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

    rows = []

    for column in culture_columns:
        within_unique = (
            culture.groupby("iso3c")[column]
            .nunique(dropna=True)
        )

        rows.append(
            {
                "variable": column,
                "countries": int(
                    within_unique.shape[0]
                ),
                "countries_with_variation": int(
                    (within_unique > 1).sum()
                ),
                "overall_mean": float(
                    culture[column].mean()
                ),
                "overall_sd": float(
                    culture[column].std()
                ),
            }
        )

    result = pd.DataFrame(rows)

    print(result.round(4).to_string(index=False))

    result.to_csv(
        TABLE_DIR / "culture_time_invariance_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return result


def main() -> None:
    annual = pd.read_csv(ANNUAL_FILE)
    culture = pd.read_csv(CULTURE_FILE)
    current = pd.read_csv(CURRENT_FILE)
    nonoverlap = pd.read_csv(NONOVERLAP_FILE)

    reports = {}

    reports["annual"] = summarize_panel(
        annual,
        "ANA YILLIK PANEL",
        "happiness",
    )

    reports["culture"] = summarize_panel(
        culture,
        "KÜLTÜR MEKANİZMA PANELİ",
        "happiness",
    )

    reports["current"] = summarize_panel(
        current,
        "GÜNCEL DOĞRULAMA PANELİ",
        "happiness_3yr_average",
    )

    reports["nonoverlap"] = summarize_panel(
        nonoverlap,
        "ÖRTÜŞMEYEN ÜÇ YILLIK PENCERELER",
        "happiness_3yr_average",
    )

    audit_index_reconstruction(annual)
    audit_happiness_circularity(annual)
    audit_goal_coverage(annual)
    audit_country_coverage(annual, culture)
    audit_time_invariant_variables(culture)

    output_path = OUTPUT_DIR / "master_panel_audit_summary.json"

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            reports,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print("\n" + "=" * 100)
    print("DENETİM TAMAMLANDI")
    print("=" * 100)
    print(
        f"Özet JSON: {output_path}"
    )
    print(
        f"Tablolar: {TABLE_DIR}"
    )


if __name__ == "__main__":
    main()