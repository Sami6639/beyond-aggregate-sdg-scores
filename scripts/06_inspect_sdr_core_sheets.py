from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import json
import zipfile
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "raw_data"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


TARGET_SHEETS = [
    "Overview",
    "Codebook",
    "SDR2026 Data",
    "All Raw Data",
    "Backdated SDG Index",
]


def find_sdr_file() -> Path:
    patterns = [
        "*SDR*2026*.xlsx",
        "*Sustainable*Development*2026*.xlsx",
        "*.xlsx",
    ]

    candidates: list[Path] = []

    for pattern in patterns:
        for path in RAW_DIR.glob(pattern):
            if path not in candidates:
                candidates.append(path)

    candidates = [
        path
        for path in candidates
        if "Research_data" not in path.name
    ]

    if not candidates:
        raise FileNotFoundError(
            f"SDR Excel dosyası bulunamadı: {RAW_DIR}"
        )

    preferred = [
        path
        for path in candidates
        if "2026" in path.name
        and (
            "sdr" in path.name.lower()
            or "sustainable" in path.name.lower()
        )
    ]

    return preferred[0] if preferred else candidates[0]


def inspect_sheet(
    excel_path: Path,
    sheet_name: str,
) -> dict:
    print("=" * 100)
    print(f"SAYFA: {sheet_name}")
    print("=" * 100)

    df = pd.read_excel(
        excel_path,
        sheet_name=sheet_name,
    )

    print(f"Boyut: {df.shape}")
    print("\nSÜTUNLAR:")

    for index, column in enumerate(df.columns, start=1):
        print(f"{index:03d}. {column}")

    print("\nİLK 10 SATIR:")
    print(df.head(10).to_string())

    print("\nVERİ TİPLERİ:")
    print(df.dtypes.astype(str).to_string())

    missing = (
        df.isna()
        .mean()
        .mul(100)
        .sort_values(ascending=False)
        .head(30)
        .round(2)
    )

    print("\nEKSİKLİĞİ EN YÜKSEK 30 SÜTUN:")
    print(missing.to_string())

    country_candidates = [
        column
        for column in df.columns
        if any(
            token in str(column).lower()
            for token in [
                "country",
                "iso3",
                "country code",
            ]
        )
    ]

    year_candidates = [
        column
        for column in df.columns
        if (
            str(column).strip().lower() == "year"
            or str(column).strip().isdigit()
            or "year" in str(column).lower()
        )
    ]

    goal_candidates = [
        column
        for column in df.columns
        if any(
            token in str(column).lower()
            for token in [
                "goal",
                "sdg1",
                "sdg2",
                "sdg3",
                "sdg4",
                "sdg5",
                "sdg6",
                "sdg7",
                "sdg8",
                "sdg9",
            ]
        )
    ]

    print("\nÜLKE KODU ADAYLARI:")
    print(country_candidates)

    print("\nYIL ADAYLARI:")
    print(year_candidates[:100])

    print("\nSDG/GOAL ADAYLARI:")
    print(goal_candidates[:200])

    return {
        "sheet": sheet_name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": [str(column) for column in df.columns],
        "country_candidates": [str(column) for column in country_candidates],
        "year_candidates": [str(column) for column in year_candidates],
        "goal_candidates": [str(column) for column in goal_candidates],
    }


def main() -> None:
    excel_path = find_sdr_file()

    print(f"SDR dosyası: {excel_path}")
    print()

    workbook = pd.ExcelFile(excel_path)

    results = {
        "file": str(excel_path),
        "sheets": [],
    }

    for sheet_name in TARGET_SHEETS:
        if sheet_name not in workbook.sheet_names:
            print(f"UYARI: Sayfa bulunamadı: {sheet_name}")
            continue

        result = inspect_sheet(
            excel_path=excel_path,
            sheet_name=sheet_name,
        )
        results["sheets"].append(result)

    json_path = OUTPUT_DIR / "sdr_core_sheets_structure.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    print("=" * 100)
    print(f"JSON raporu: {json_path}")
    print("=" * 100)


if __name__ == "__main__":
    main()