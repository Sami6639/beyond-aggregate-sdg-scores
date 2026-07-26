from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "raw_data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
LOG_DIR = PROJECT_DIR / "logs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


def list_candidate_files() -> list[Path]:
    candidates: list[Path] = []

    patterns = [
        "*SDR*2026*.xlsx",
        "*SDR*2026*.xls",
        "*SDR*2026*.zip",
        "*Sustainable*Development*2026*.xlsx",
        "*Sustainable*Development*2026*.xls",
        "*Sustainable*Development*2026*.zip",
        "*.xlsx",
        "*.xls",
    ]

    for pattern in patterns:
        for file_path in RAW_DIR.glob(pattern):
            if file_path not in candidates:
                candidates.append(file_path)

    return candidates


def extract_excel_from_zip(zip_path: Path) -> Path:
    extract_dir = RAW_DIR / f"_extracted_{zip_path.stem}"
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as archive:
        excel_members = [
            member
            for member in archive.namelist()
            if member.lower().endswith((".xlsx", ".xls"))
        ]

        if not excel_members:
            raise ValueError(
                f"ZIP içinde Excel dosyası bulunamadı: {zip_path.name}"
            )

        member = excel_members[0]
        archive.extract(member, extract_dir)

    return extract_dir / member


def inspect_excel(file_path: Path) -> dict:
    print("=" * 80)
    print(f"İncelenen dosya: {file_path}")
    print("=" * 80)

    workbook = pd.ExcelFile(file_path)
    print("Sayfalar:")

    result = {
        "file": str(file_path),
        "sheets": [],
    }

    for sheet_name in workbook.sheet_names:
        try:
            preview = pd.read_excel(
                file_path,
                sheet_name=sheet_name,
                nrows=8,
            )

            sheet_info = {
                "sheet_name": sheet_name,
                "columns": [str(column) for column in preview.columns],
                "preview_rows": int(len(preview)),
            }

            result["sheets"].append(sheet_info)

            print("-" * 80)
            print(f"Sayfa: {sheet_name}")
            print(f"Sütun sayısı: {len(preview.columns)}")
            print("Sütunlar:")
            print(list(preview.columns))
            print("İlk satırlar:")
            print(preview.head(3).to_string())

        except Exception as exc:
            print(f"HATA — {sheet_name}: {exc}")

    return result


def main() -> None:
    candidates = list_candidate_files()

    if not candidates:
        raise FileNotFoundError(
            "raw_data klasöründe SDR Excel/ZIP dosyası bulunamadı."
        )

    print("Bulunan aday dosyalar:")

    for index, path in enumerate(candidates, start=1):
        print(f"{index}. {path.name}")

    preferred = [
        path
        for path in candidates
        if "2026" in path.name
        and (
            "sdr" in path.name.lower()
            or "sustainable" in path.name.lower()
        )
    ]

    selected = preferred[0] if preferred else candidates[0]

    if selected.suffix.lower() == ".zip":
        selected = extract_excel_from_zip(selected)

    inspection = inspect_excel(selected)

    output_path = OUTPUT_DIR / "sdr_2026_structure.json"
    output_path.write_text(
        json.dumps(
            inspection,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    print("=" * 80)
    print(f"Yapı raporu kaydedildi: {output_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()