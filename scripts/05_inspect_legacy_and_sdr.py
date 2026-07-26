from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
LEGACY_DIR = PROJECT_DIR / "raw_data" / "legacy"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def inspect_csv(file_path: Path) -> dict:
    print("=" * 90)
    print(f"CSV: {file_path.name}")
    print("=" * 90)

    df = pd.read_csv(file_path)

    print(f"Boyut: {df.shape}")
    print("Sütunlar:")
    for i, column in enumerate(df.columns, start=1):
        print(f"{i:02d}. {column}")

    print("\nİlk 5 satır:")
    print(df.head().to_string())

    year_candidates = [
        col for col in df.columns
        if str(col).strip().lower() in {"year", "yıl", "time"}
    ]

    country_candidates = [
        col for col in df.columns
        if any(
            token in str(col).lower()
            for token in ["country", "nation", "ülke"]
        )
    ]

    print(f"\nYıl adayı sütunlar: {year_candidates}")
    print(f"Ülke adayı sütunlar: {country_candidates}")

    for year_col in year_candidates:
        year_values = pd.to_numeric(df[year_col], errors="coerce")

        if year_values.notna().any():
            print(
                f"{year_col}: "
                f"{int(year_values.min())}–{int(year_values.max())}"
            )

    for country_col in country_candidates:
        print(
            f"{country_col}: "
            f"{df[country_col].nunique(dropna=True)} benzersiz değer"
        )

    print("\nEksikliği en yüksek 15 sütun:")
    missing = (
        df.isna()
        .mean()
        .sort_values(ascending=False)
        .head(15)
        .mul(100)
        .round(2)
    )
    print(missing.to_string())

    return {
        "file": file_path.name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": [str(col) for col in df.columns],
        "year_candidates": year_candidates,
        "country_candidates": country_candidates,
    }


def inspect_excel(file_path: Path) -> dict:
    print("=" * 90)
    print(f"EXCEL: {file_path.name}")
    print("=" * 90)

    workbook = pd.ExcelFile(file_path)

    result = {
        "file": file_path.name,
        "sheets": [],
    }

    print("Sayfalar:")
    for i, sheet_name in enumerate(workbook.sheet_names, start=1):
        print(f"{i:02d}. {sheet_name}")

    for sheet_name in workbook.sheet_names:
        print("-" * 90)
        print(f"Sayfa: {sheet_name}")

        df = pd.read_excel(file_path, sheet_name=sheet_name)

        print(f"Boyut: {df.shape}")
        print("Sütunlar:")
        for i, column in enumerate(df.columns, start=1):
            print(f"{i:02d}. {column}")

        print("\nİlk 5 satır:")
        print(df.head().to_string())

        year_candidates = [
            col for col in df.columns
            if str(col).strip().lower() in {"year", "yıl", "time"}
        ]

        country_candidates = [
            col for col in df.columns
            if any(
                token in str(col).lower()
                for token in ["country", "nation", "ülke"]
            )
        ]

        print(f"\nYıl adayı sütunlar: {year_candidates}")
        print(f"Ülke adayı sütunlar: {country_candidates}")

        for year_col in year_candidates:
            year_values = pd.to_numeric(df[year_col], errors="coerce")

            if year_values.notna().any():
                print(
                    f"{year_col}: "
                    f"{int(year_values.min())}–{int(year_values.max())}"
                )

        for country_col in country_candidates:
            print(
                f"{country_col}: "
                f"{df[country_col].nunique(dropna=True)} benzersiz değer"
            )

        result["sheets"].append(
            {
                "sheet_name": sheet_name,
                "rows": int(df.shape[0]),
                "columns": int(df.shape[1]),
                "column_names": [str(col) for col in df.columns],
                "year_candidates": year_candidates,
                "country_candidates": country_candidates,
            }
        )

    return result


def inspect_sdr_structure() -> dict:
    structure_path = OUTPUT_DIR / "sdr_2026_structure.json"

    print("=" * 90)
    print("SDR 2026 SAYFA LİSTESİ")
    print("=" * 90)

    if not structure_path.exists():
        print(f"Dosya bulunamadı: {structure_path}")
        return {}

    with structure_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    for i, sheet in enumerate(data.get("sheets", []), start=1):
        sheet_name = sheet.get("sheet_name")
        column_count = len(sheet.get("columns", []))
        print(f"{i:02d}. {sheet_name} | {column_count} sütun")

    return data


def main() -> None:
    results = {
        "legacy_files": [],
        "sdr_structure": {},
    }

    csv_files = [
        LEGACY_DIR / "adjusted_data.csv",
        LEGACY_DIR / "final.csv",
    ]

    for file_path in csv_files:
        if file_path.exists():
            results["legacy_files"].append(inspect_csv(file_path))
        else:
            print(f"Dosya bulunamadı: {file_path}")

    excel_path = LEGACY_DIR / "Research_data.xlsx"

    if excel_path.exists():
        results["legacy_files"].append(inspect_excel(excel_path))
    else:
        print(f"Dosya bulunamadı: {excel_path}")

    results["sdr_structure"] = inspect_sdr_structure()

    output_path = OUTPUT_DIR / "legacy_and_sdr_inspection.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    print("=" * 90)
    print(f"İnceleme raporu kaydedildi: {output_path}")
    print("=" * 90)


if __name__ == "__main__":
    main()