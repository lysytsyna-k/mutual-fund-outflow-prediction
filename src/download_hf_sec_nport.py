from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "trader298/sec-nport"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "sec_nport_hf"
TABLES = ["FUND_REPORTED_INFO", "SUBMISSION"]
YEARS = [2023, 2024, 2025]


def list_dataset_files() -> list[str]:
    api = HfApi()
    return sorted(api.list_repo_files(repo_id=REPO_ID, repo_type="dataset"))


def download_table_files() -> list[Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    for table in TABLES:
        for year in YEARS:
            for quarter in range(1, 5):
                filename = f"{table}/year={year}/quarter={quarter}/data.parquet"
                try:
                    local_path = hf_hub_download(
                        repo_id=REPO_ID,
                        repo_type="dataset",
                        filename=filename,
                        local_dir=str(RAW_DIR),
                        local_dir_use_symlinks=False,
                    )
                except Exception:
                    continue
                downloaded.append(Path(local_path))
                print(f"Downloaded: {local_path}")

    return downloaded


def summarize_table(paths: list[Path]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for path in paths:
        table = path.parent.parent.parent.name
        year = int(path.parent.parent.name.replace("year=", ""))
        quarter = int(path.parent.name.replace("quarter=", ""))
        parquet = pq.read_table(path)
        rows.append(
            {
                "table": table,
                "year": year,
                "quarter": quarter,
                "rows": parquet.num_rows,
                "file_size_mb": round(path.stat().st_size / (1024 * 1024), 3),
                "columns": len(parquet.schema.names),
            }
        )
    return pd.DataFrame(rows)


def inspect_join_quality(table_files: list[Path]) -> None:
    info = []
    for table in TABLES:
        table_paths = [p for p in table_files if p.parts[-4] == table]
        for path in table_paths:
            df = pd.read_parquet(path)
            info.append(
                {
                    "table": table,
                    "year": int(path.parent.parent.name.replace("year=", "")),
                    "quarter": int(path.parent.name.replace("quarter=", "")),
                    "rows": len(df),
                    "unique_accession": df["ACCESSION_NUMBER"].nunique() if "ACCESSION_NUMBER" in df.columns else None,
                    "duplicate_accession": int(df["ACCESSION_NUMBER"].duplicated().sum()) if "ACCESSION_NUMBER" in df.columns else None,
                    "last_filing_y": int(df["IS_LAST_FILING"].eq("Y").sum()) if "IS_LAST_FILING" in df.columns else None,
                }
            )

    summary = pd.DataFrame(info)
    print("\nJOIN/QUALITY SUMMARY")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    print("AVAILABLE FILES:", len(list_dataset_files()))
    print("Downloading 2023-2025 tables for FUND_REPORTED_INFO and SUBMISSION...")
    selected_paths = download_table_files()
    if not selected_paths:
        raise RuntimeError("No parquet files were downloaded for the requested tables and years.")

    print("\nRAW FILE SUMMARY")
    summary = summarize_table(selected_paths)
    print(summary.to_string(index=False))
    inspect_join_quality(selected_paths)
    print(f"\nRaw parquet directory: {RAW_DIR}")
