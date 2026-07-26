from __future__ import annotations

import io
import time
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "raw_data"
LOG_DIR = PROJECT_DIR / "logs"

RAW_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "world_bank_bulk_log.txt"


INDICATORS = {
    "NY.GDP.PCAP.PP.KD": "wb_gdp_per_capita_ppp_constant.csv",
    "NY.GDP.PCAP.KD.ZG": "wb_gdp_per_capita_growth.csv",
    "FP.CPI.TOTL.ZG": "wb_inflation.csv",
    "SL.UEM.TOTL.ZS": "wb_unemployment.csv",
    "SI.POV.GINI": "wb_gini.csv",
    "SP.DYN.LE00.IN": "wb_life_expectancy.csv",
    "SP.URB.TOTL.IN.ZS": "wb_urban_population_share.csv",
    "NE.TRD.GNFS.ZS": "wb_trade_openness.csv",
    "EG.FEC.RNEW.ZS": "wb_renewable_energy_share.csv",
    "EN.ATM.CO2E.PC": "wb_co2_per_capita.csv",
    "EN.ATM.PM25.MC.M3": "wb_pm25_exposure.csv",
    "SP.POP.TOTL": "wb_population.csv",
}


def log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line)

    with LOG_FILE.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def request_with_retries(url: str, attempts: int = 4) -> requests.Response:
    last_error = None

    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(
                url,
                timeout=180,
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Accept": "application/zip,application/octet-stream,*/*",
                },
            )
            response.raise_for_status()
            return response

        except requests.RequestException as exc:
            last_error = exc
            log(f"Deneme {attempt}/{attempts} başarısız: {exc}")
            time.sleep(attempt * 5)

    raise RuntimeError(f"Bağlantı kurulamadı: {last_error}")


def find_main_csv(zip_file: zipfile.ZipFile) -> str:
    csv_names = [
        name
        for name in zip_file.namelist()
        if name.lower().endswith(".csv")
    ]

    main_candidates = [
        name
        for name in csv_names
        if "metadata" not in name.lower()
        and "country" not in name.lower()
        and "indicator" not in name.lower()
    ]

    if not main_candidates:
        raise ValueError(
            f"ZIP içinde ana veri CSV'si bulunamadı: {csv_names}"
        )

    return main_candidates[0]


def convert_wide_to_long(
    df: pd.DataFrame,
    indicator_code: str,
) -> pd.DataFrame:
    df.columns = [str(col).strip() for col in df.columns]

    country_col = next(
        col for col in df.columns
        if col.lower() == "country name"
    )
    iso_col = next(
        col for col in df.columns
        if col.lower() == "country code"
    )

    year_columns = [
        col for col in df.columns
        if str(col).isdigit()
        and 2005 <= int(col) <= 2025
    ]

    if not year_columns:
        raise ValueError("2005–2025 dönemine ait yıl sütunları bulunamadı.")

    long_df = df.melt(
        id_vars=[country_col, iso_col],
        value_vars=year_columns,
        var_name="year",
        value_name="value",
    )

    long_df = long_df.rename(
        columns={
            country_col: "country",
            iso_col: "iso3c",
        }
    )

    long_df["year"] = pd.to_numeric(
        long_df["year"],
        errors="coerce",
    )

    long_df["value"] = pd.to_numeric(
        long_df["value"],
        errors="coerce",
    )

    long_df["indicator_code"] = indicator_code

    long_df = long_df[
        long_df["iso3c"].notna()
        & (long_df["iso3c"].astype(str).str.len() == 3)
        & long_df["year"].between(2005, 2025)
    ].copy()

    return long_df.sort_values(
        ["iso3c", "year"]
    ).reset_index(drop=True)


def download_indicator(
    indicator_code: str,
    output_filename: str,
) -> None:
    url = (
        "https://api.worldbank.org/v2/country/all/indicator/"
        f"{indicator_code}"
        "?source=2&downloadformat=csv"
    )

    log(f"Toplu CSV deneniyor: {indicator_code}")

    response = request_with_retries(url)

    if not response.content.startswith(b"PK"):
        content_type = response.headers.get("content-type", "")
        raise ValueError(
            "Sunucu ZIP dosyası döndürmedi. "
            f"Content-Type: {content_type}"
        )

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        main_csv = find_main_csv(archive)

        with archive.open(main_csv) as csv_file:
            df = pd.read_csv(
                csv_file,
                skiprows=4,
                encoding="utf-8",
            )

    long_df = convert_wide_to_long(
        df=df,
        indicator_code=indicator_code,
    )

    output_path = RAW_DIR / output_filename
    long_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    nonmissing = int(long_df["value"].notna().sum())

    if nonmissing:
        latest_year = int(
            long_df.loc[
                long_df["value"].notna(),
                "year",
            ].max()
        )
    else:
        latest_year = None

    log(
        f"Kaydedildi: {output_filename}; "
        f"dolu gözlem={nonmissing:,}; "
        f"son dolu yıl={latest_year}"
    )


def main() -> None:
    log("=" * 70)
    log("World Bank toplu CSV indirme işlemi başladı.")

    success = 0
    failed = []

    for indicator_code, filename in INDICATORS.items():
        try:
            download_indicator(
                indicator_code=indicator_code,
                output_filename=filename,
            )
            success += 1

        except Exception as exc:
            failed.append(indicator_code)
            log(f"HATA: {indicator_code}: {exc}")

        time.sleep(2)

    log("-" * 70)
    log(f"Başarılı gösterge sayısı: {success}")
    log(f"Başarısız göstergeler: {failed}")
    log("World Bank toplu CSV indirme işlemi tamamlandı.")
    log("=" * 70)


if __name__ == "__main__":
    main()