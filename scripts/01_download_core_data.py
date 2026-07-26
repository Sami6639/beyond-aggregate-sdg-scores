from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "raw_data"
LOG_DIR = PROJECT_DIR / "logs"

RAW_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "download_log.txt"


def log(message: str) -> None:
    """Print and save a timestamped log message."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line)

    with LOG_FILE.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def download_file(url: str, output_path: Path) -> bool:
    """Download a file safely and validate that content was returned."""
    try:
        log(f"İndiriliyor: {url}")

        response = requests.get(
            url,
            timeout=120,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        response.raise_for_status()

        content_type = response.headers.get("content-type", "").lower()

        if "text/html" in content_type and output_path.suffix not in {".html", ".htm"}:
            log(
                f"UYARI: {output_path.name} için dosya yerine HTML sayfası döndü. "
                "Kaynak bağlantı manuel kontrol edilecek."
            )
            return False

        output_path.write_bytes(response.content)

        size_mb = output_path.stat().st_size / (1024 * 1024)
        log(f"Kaydedildi: {output_path.name} ({size_mb:.2f} MB)")
        return True

    except Exception as exc:
        log(f"HATA: {output_path.name} indirilemedi: {exc}")
        return False


def download_owid_happiness() -> None:
    """
    Download annual Cantril Ladder observations.

    This is used as a transparent public working series.
    The source vintage and original WHR source will be retained.
    """
    url = "https://ourworldindata.org/grapher/happiness-cantril-ladder.csv"
    output = RAW_DIR / "owid_happiness_cantril_ladder.csv"

    success = download_file(url, output)

    if not success:
        return

    df = pd.read_csv(output)

    expected = {"Entity", "Code", "Year"}
    missing = expected.difference(df.columns)

    if missing:
        raise ValueError(f"Mutluluk dosyasında eksik sütunlar var: {missing}")

    year_min = pd.to_numeric(df["Year"], errors="coerce").min()
    year_max = pd.to_numeric(df["Year"], errors="coerce").max()

    log(
        f"Mutluluk verisi: {len(df):,} gözlem; "
        f"dönem {int(year_min)}–{int(year_max)}"
    )

    metadata = {
        "dataset": "Self-reported life satisfaction / Cantril Ladder",
        "download_url": url,
        "download_date": datetime.now().isoformat(),
        "minimum_year": int(year_min),
        "maximum_year": int(year_max),
        "rows": int(len(df)),
        "working_source": "Our World in Data",
        "original_source": "World Happiness Report / Wellbeing Research Centre",
    }

    metadata_path = RAW_DIR / "owid_happiness_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def download_world_bank_indicator(
    indicator: str,
    filename: str,
    start_year: int = 2005,
    end_year: int = 2025,
) -> None:
    """Download a World Bank indicator through the official API."""
    url = (
        "https://api.worldbank.org/v2/country/all/indicator/"
        f"{indicator}?format=json&per_page=30000"
        f"&date={start_year}:{end_year}"
    )

    try:
        log(f"World Bank göstergesi indiriliyor: {indicator}")

        response = requests.get(url, timeout=120)
        response.raise_for_status()
        payload = response.json()

        if not isinstance(payload, list) or len(payload) < 2:
            raise ValueError("World Bank API beklenen veri yapısını döndürmedi.")

        rows = []

        for record in payload[1]:
            rows.append(
                {
                    "country": record.get("country", {}).get("value"),
                    "iso3c": record.get("countryiso3code"),
                    "year": record.get("date"),
                    "value": record.get("value"),
                    "indicator_code": indicator,
                }
            )

        df = pd.DataFrame(rows)

        if df.empty:
            raise ValueError("Gösterge için hiç gözlem dönmedi.")

        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

        df = df[
            df["iso3c"].notna()
            & (df["iso3c"].str.len() == 3)
            & df["year"].between(start_year, end_year)
        ].copy()

        output_path = RAW_DIR / filename
        df.to_csv(output_path, index=False, encoding="utf-8-sig")

        nonmissing = int(df["value"].notna().sum())
        latest_year = df.loc[df["value"].notna(), "year"].max()

        log(
            f"{indicator}: {len(df):,} satır; "
            f"{nonmissing:,} dolu gözlem; "
            f"son dolu yıl={latest_year}"
        )

    except Exception as exc:
        log(f"HATA: {indicator} indirilemedi: {exc}")


def main() -> None:
    log("=" * 70)
    log("Çekirdek veri indirme işlemi başladı.")

    download_owid_happiness()

    indicators = {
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

    for indicator_code, filename in indicators.items():
        download_world_bank_indicator(
            indicator=indicator_code,
            filename=filename,
            start_year=2005,
            end_year=2025,
        )

    log("Çekirdek veri indirme işlemi tamamlandı.")
    log(f"Veriler: {RAW_DIR}")
    log("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        log(f"KRİTİK HATA: {error}")
        sys.exit(1)