"""Append one official N-CEN quarterly archive to the compact classification data."""

import argparse
import csv
import io
import re
from pathlib import Path
from shutil import disk_usage
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_DIR = ROOT / "data" / "raw" / "sec_ncen"
COMPACT_PATH = ROOT / "data" / "processed" / "ncen_fund_classification.parquet"
FUND_COLUMNS = (
    "SERIES_ID", "ACCESSION_NUMBER", "IS_ETF", "IS_ETMF", "IS_INDEX",
    "IS_MULTI_INVERSE_INDEX", "IS_INTERVAL", "IS_FUND_OF_FUND", "IS_MASTER_FEEDER",
    "IS_MONEY_MARKET", "IS_TARGET_DATE", "IS_UNDERLYING_FUND", "IS_FUND_TYPE_NA",
)


def find_archive(year: int, quarter: int) -> Path:
    period = f"{year}q{quarter}"
    archives = sorted(ARCHIVE_DIR.glob(f"{period}_ncen*.zip"))
    if len(archives) != 1:
        raise ValueError(f"Expected one local {period} ZIP, found {len(archives)}. "
                         "Specify --archive or --url.")
    return archives[0]


def download_archive(url: str) -> Path:
    address = urlsplit(url)
    filename = address.path.rsplit("/", 1)[-1]
    if address.scheme not in ("http", "https") or not address.hostname:
        raise ValueError("Provide an HTTP or HTTPS archive URL.")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*[.]zip", filename, re.IGNORECASE):
        raise ValueError("The archive URL must end in a ZIP filename.")

    destination = ARCHIVE_DIR / filename
    if destination.is_file():
        return destination

    # Reserve space for the compact Parquet staging file before streaming.
    staging_space = 2 * COMPACT_PATH.stat().st_size + 1024**2
    download_budget = disk_usage(ARCHIVE_DIR.parent).free - staging_space
    if download_budget <= 0:
        raise OSError("Insufficient disk space for the archive and compact staging file.")

    partial = destination.with_name(f"{filename}.{uuid4().hex}.part")
    request = Request(url, headers={"User-Agent": "Mutual Fund Outflow Research archive inspection"})
    with urlopen(request, timeout=45) as response:
        content_length = response.headers.get("Content-Length")
        expected_bytes = int(content_length) if content_length is not None else None
        if expected_bytes is not None and expected_bytes > download_budget:
            raise OSError("Insufficient disk space for the archive and compact staging file.")
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        received_bytes = 0
        with partial.open("xb") as output:
            while chunk := response.read(256 * 1024):
                received_bytes += len(chunk)
                if received_bytes > download_budget:
                    raise OSError(f"Download exceeded available space. Partial file: {partial}")
                output.write(chunk)
        if expected_bytes is not None and received_bytes != expected_bytes:
            raise OSError(f"Incomplete download. Partial file: {partial}")
    with ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Archive integrity check failed: {partial}")
    partial.rename(destination)
    return destination


def read_columns(archive: ZipFile, member: str, columns: tuple[str, ...]) -> pd.DataFrame:
    matches = [name for name in archive.namelist() if Path(name).name.upper() == member]
    if len(matches) != 1:
        raise ValueError(f"Expected one {member} in the ZIP.")
    with archive.open(matches[0]) as binary, io.TextIOWrapper(
        binary, encoding="utf-8-sig", newline=""
    ) as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        missing = set(columns) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{member} is missing columns: {sorted(missing)}")
        return pd.DataFrame.from_records(
            (tuple(row[column] or None for column in columns) for row in reader),
            columns=columns,
        ).astype("string")


def append_archive(archive_path: Path, compact_path: Path, year: int, quarter: int) -> None:
    before_size = compact_path.stat().st_size
    with ZipFile(archive_path) as archive:
        funds = read_columns(archive, "FUND_REPORTED_INFO.TSV", FUND_COLUMNS)
        submissions = read_columns(
            archive, "SUBMISSION.TSV", ("ACCESSION_NUMBER", "REPORT_ENDING_PERIOD", "FILING_DATE")
        )
        registrants = read_columns(
            archive, "REGISTRANT.TSV", ("ACCESSION_NUMBER", "INVESTMENT_COMPANY_TYPE")
        )

    staging = compact_path.with_name(f"{compact_path.name}.{uuid4().hex}.tmp")
    with duckdb.connect() as connection:
        connection.register("funds", funds)
        connection.register("submissions", submissions)
        connection.register("registrants", registrants)
        connection.read_parquet(compact_path.as_posix()).create_view("existing")
        connection.execute("""
            CREATE TEMP TABLE incoming AS
            SELECT DISTINCT funds.*, registrants.INVESTMENT_COMPANY_TYPE,
                strptime(submissions.REPORT_ENDING_PERIOD, '%d-%b-%Y')::DATE AS REPORT_ENDING_PERIOD,
                strptime(submissions.FILING_DATE, '%d-%b-%Y')::DATE AS FILING_DATE,
                ?::SMALLINT AS SOURCE_YEAR,
                ?::TINYINT AS SOURCE_QUARTER
            FROM funds
            LEFT JOIN submissions USING (ACCESSION_NUMBER)
            LEFT JOIN registrants USING (ACCESSION_NUMBER)
        """, [year, quarter])
        missing, = connection.sql("""
            SELECT count(*) FROM funds ANTI JOIN submissions USING (ACCESSION_NUMBER)
        """).fetchall()[0]
        repeated_accessions, = connection.sql("""
            SELECT count(*) FROM (
                SELECT ACCESSION_NUMBER FROM submissions GROUP BY ACCESSION_NUMBER HAVING count(*) > 1
                UNION ALL
                SELECT ACCESSION_NUMBER FROM registrants GROUP BY ACCESSION_NUMBER HAVING count(*) > 1
            )
        """).fetchall()[0]
        if missing or repeated_accessions or not len(funds):
            raise ValueError(f"Invalid input: {missing} unmatched fund rows, "
                             f"{repeated_accessions} repeated metadata accessions, {len(funds)} fund rows.")

        connection.execute("""
            CREATE TEMP TABLE new_rows AS
            SELECT * FROM incoming
            EXCEPT
            SELECT * FROM existing
        """)
        added = len(connection.table("new_rows"))
        if not added:
            print("All archive rows are already present. Compact Parquet left unchanged.")
            return

        if disk_usage(compact_path.parent).free < before_size * 2 + archive_path.stat().st_size:
            raise OSError("Insufficient disk space for the compact staging file.")
        connection.sql("SELECT * FROM existing UNION ALL SELECT * FROM new_rows").write_parquet(
            staging.as_posix(), compression="zstd"
        )
        connection.read_parquet(staging.as_posix()).create_view("staged")
        prior_missing, incoming_missing, row_count = connection.sql("""
            SELECT (SELECT count(*) FROM (FROM existing EXCEPT ALL FROM staged)),
                (SELECT count(*) FROM (FROM incoming EXCEPT ALL FROM staged)),
                (SELECT count(*) FROM staged)
        """).fetchall()[0]
        if prior_missing or incoming_missing or row_count != len(connection.table("existing")) + added:
            raise ValueError(f"Validation failed. Original Parquet retained; inspect {staging}.")

    staging.replace(compact_path)
    print(f"Appended {added:,} rows for {year} Q{quarter}.")
    print(f"ZIP: {archive_path} ({archive_path.stat().st_size:,} bytes)")
    print(f"Compact Parquet: {before_size:,} -> {compact_path.stat().st_size:,} bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int)
    parser.add_argument("quarter", type=int, choices=range(1, 5))
    archive_source = parser.add_mutually_exclusive_group()
    archive_source.add_argument("--archive", type=Path, help="Use a local quarterly ZIP.")
    archive_source.add_argument("--url", help="Use an archive URL if its ZIP is not already local.")
    args = parser.parse_args()
    try:
        if args.url:
            archive_path = download_archive(args.url)
        else:
            archive_path = args.archive or find_archive(args.year, args.quarter)
        append_archive(archive_path, COMPACT_PATH, args.year, args.quarter)
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
