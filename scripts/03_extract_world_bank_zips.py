from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "raw_data"
PROCESSED_DIR = PROJECT_DIR / "processed_data"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def find_main_csv(archive: zipfile.ZipFile) -> str:
    candidates = [
        name
        for name in archive.namelist()
        if name.lower().endswith(".csv")
        and "metadata" not in name.lower()
    ]

    if not candidates:
        raise ValueError("ZIP içinde ana veri CSV dosyası bulunamadı.")

    return candidates[0]


def extract_indicator_code(zip_name: str) -> str:
    match = re.search(r"API_(.+?)_DS2", zip_name)

    if not match:
        raise ValueError(f"Gösterge kodu dosya adından çıkarılamadı: {zip_name}")

    return match.group(1)


def convert_zip_to_long(zip_path: Path) -> pd.DataFrame:
    indicator_code = extract_indicator_code(zip_path.name)

    with zipfile.ZipFile(zip_path) as archive:
        main_csv = find_main_csv(archive)

        with archive.open(main_csv) as file:
            df = pd.read_csv(
                file,
                skiprows=4,
                encoding="utf-8",
            )

    df.columns = [str(col).strip() for col in df.columns]

    required_columns = {
        "Country Name",
        "Country Code",
        "Indicator Name",
        "Indicator Code",
    }

    missing = required_columns.difference(df.columns)

    if missing:
        raise ValueError(f"Eksik sütunlar: {missing}")

    year_columns = [
        col
        for col in df.columns
        if str(col).isdigit()
        and 2005 <= int(col) <= 2025
    ]

    if not year_columns:
        raise ValueError("2005–2025 dönemine ait yıl sütunları bulunamadı.")

    long_df = df.melt(
        id_vars=[
            "Country Name",
            "Country Code",
            "Indicator Name",
            "Indicator Code",
        ],
        value_vars=year_columns,
        var_name="year",
        value_name="value",
    )

    long_df = long_df.rename(
        columns={
            "Country Name": "country",
            "Country Code": "iso3c",
            "Indicator Name": "indicator_name",
            "Indicator Code": "indicator_code",
        }
    )

    long_df["year"] = pd.to_numeric(
        long_df["year"],
        errors="coerce",
    ).astype("Int64")

    long_df["value"] = pd.to_numeric(
        long_df["value"],
        errors="coerce",
    )

    long_df = long_df[
        long_df["iso3c"].notna()
        & long_df["year"].between(2005, 2025)
    ].copy()

    long_df["source_zip"] = zip_path.name

    long_df = long_df.sort_values(
        ["iso3c", "year"]
    ).reset_index(drop=True)

    output_path = PROCESSED_DIR / f"wb_{indicator_code}.csv"

    long_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    nonmissing = long_df["value"].notna().sum()

    if nonmissing:
        latest_year = long_df.loc[
            long_df["value"].notna(),
            "year",
        ].max()
    else:
        latest_year = None

    print(
        f"{indicator_code}: "
        f"{len(long_df):,} satır, "
        f"{nonmissing:,} dolu gözlem, "
        f"son dolu yıl={latest_year}"
    )

    print(f"Kaydedildi: {output_path}")

    return long_df


def main() -> None:
    zip_files = sorted(RAW_DIR.glob("API_*_DS2_EN_csv*.zip"))

    if not zip_files:
        raise FileNotFoundError(
            f"World Bank ZIP dosyası bulunamadı: {RAW_DIR}"
        )

    print(f"Bulunan ZIP sayısı: {len(zip_files)}")

    for zip_path in zip_files:
        try:
            convert_zip_to_long(zip_path)

        except Exception as exc:
            print(f"HATA — {zip_path.name}: {exc}")


if __name__ == "__main__":
    main()