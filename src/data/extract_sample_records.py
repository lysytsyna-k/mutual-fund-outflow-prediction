"""Extract reproducible SEC N-PORT samples. Use --report for the report CSV."""

from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data" / "raw" / "sec_nport_hf"
OUTPUT_PATH = ROOT / "proposal" / "sample_records.csv"
REPORT_OUTPUT_PATH = ROOT / "results" / "data_summary" / "sample_records.csv"

# The Parquet tables have no ETF flag, so use known mutual-fund series IDs
# rather than inferring fund type from names alone.
MUTUAL_FUND_SERIES = (
    ("S000091566", "Vulcan Value Partners Small Cap Fund"),
    ("S000002146", "T. Rowe Price New Jersey Tax-Free Bond Fund"),
    ("S000011762", "Payden Emerging Markets Bond Fund"),
    ("S000046723", "DFA Municipal Real Return Portfolio"),
    ("S000007100", "Fidelity Overseas Fund"),
)

QUARTERLY_FLOW_MONTHS = {
    "quarterly_sales": (
        "SALES_FLOW_MON1",
        "SALES_FLOW_MON2",
        "SALES_FLOW_MON3",
    ),
    "quarterly_redemptions": (
        "REDEMPTION_FLOW_MON1",
        "REDEMPTION_FLOW_MON2",
        "REDEMPTION_FLOW_MON3",
    ),
    "quarterly_reinvestments": (
        "REINVESTMENT_FLOW_MON1",
        "REINVESTMENT_FLOW_MON2",
        "REINVESTMENT_FLOW_MON3",
    ),
}

CSV_COLUMNS = (
    "series_name",
    "report_date",
    "net_assets",
    "quarterly_sales",
    "quarterly_redemptions",
    "quarterly_reinvestments",
)


def _read_table(table: str, columns: list[str]) -> pd.DataFrame:
    files = sorted((DATA_ROOT / table).glob("year=*/quarter=*/data.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet partitions found for {table} in {DATA_ROOT}")
    return pd.concat(
        [pd.read_parquet(path, columns=columns) for path in files],
        ignore_index=True,
    )


def select_records() -> pd.DataFrame:
    monthly_flow_columns = [
        column
        for month_columns in QUARTERLY_FLOW_MONTHS.values()
        for column in month_columns
    ]
    info = _read_table(
        "FUND_REPORTED_INFO",
        [
            "ACCESSION_NUMBER",
            "SERIES_NAME",
            "SERIES_ID",
            "NET_ASSETS",
            *monthly_flow_columns,
        ],
    )
    submissions = _read_table(
        "SUBMISSION",
        ["ACCESSION_NUMBER", "REPORT_DATE"],
    )
    records = info.merge(
        submissions,
        on="ACCESSION_NUMBER",
        how="inner",
        validate="one_to_one",
    )
    records["REPORT_DATE"] = pd.to_datetime(records["REPORT_DATE"])
    records = records.loc[
        records["SERIES_ID"].isin(series_id for series_id, _ in MUTUAL_FUND_SERIES)
        & records["REPORT_DATE"].notna()
        & records["NET_ASSETS"].notna()
        & records[monthly_flow_columns].notna().all(axis=1)
    ].copy()

    latest = (
        records.sort_values(
            ["REPORT_DATE", "ACCESSION_NUMBER"],
            kind="mergesort",
        )
        .drop_duplicates("SERIES_ID", keep="last")
        .set_index("SERIES_ID")
    )
    missing_series = [
        series_id
        for series_id, _ in MUTUAL_FUND_SERIES
        if series_id not in latest.index
    ]
    if missing_series:
        raise ValueError(f"No complete N-PORT records found for series: {missing_series}")

    selected = latest.loc[[series_id for series_id, _ in MUTUAL_FUND_SERIES]].copy()
    for series_id, expected_name in MUTUAL_FUND_SERIES:
        actual_name = selected.at[series_id, "SERIES_NAME"]
        if actual_name != expected_name:
            raise ValueError(
                f"SEC series {series_id} is {actual_name!r}, expected {expected_name!r}"
            )
        if re.search(r"\bETF\b", actual_name, flags=re.IGNORECASE):
            raise ValueError(f"ETF series is not allowed in the sample: {actual_name}")

    for output_column, monthly_columns in QUARTERLY_FLOW_MONTHS.items():
        selected[output_column] = selected[list(monthly_columns)].apply(
            lambda row: sum(row, Decimal("0")),
            axis=1,
        )

    selected = selected.reset_index()
    return selected.loc[
        :,
        [
            "SERIES_NAME",
            "REPORT_DATE",
            "NET_ASSETS",
            "quarterly_sales",
            "quarterly_redemptions",
            "quarterly_reinvestments",
        ],
    ].rename(
        columns={
            "SERIES_NAME": "series_name",
            "REPORT_DATE": "report_date",
            "NET_ASSETS": "net_assets",
        }
    )


def _csv_value(value: object, *, date: bool = False) -> str:
    if date:
        return pd.Timestamp(value).date().isoformat()
    if pd.isna(value):
        raise ValueError("Selected source record contains a missing value")
    if isinstance(value, Decimal):
        return format(value, "f")
    return str(value)


def export_and_verify(records: pd.DataFrame, output_path: Path = OUTPUT_PATH) -> None:
    output = records.copy()
    output["report_date"] = output["report_date"].map(
        lambda value: _csv_value(value, date=True)
    )
    for column in CSV_COLUMNS[2:]:
        output[column] = output[column].map(_csv_value)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, columns=CSV_COLUMNS)

    exported = pd.read_csv(output_path, dtype=str, keep_default_na=False)
    if tuple(exported.columns) != CSV_COLUMNS or len(exported) != len(records):
        raise ValueError("Generated CSV does not have the expected six columns and five rows")

    for expected, actual in zip(records.itertuples(index=False, name=None), exported.itertuples(index=False, name=None)):
        expected_values = (
            _csv_value(expected[0]),
            _csv_value(expected[1], date=True),
            *(_csv_value(value) for value in expected[2:]),
        )
        if tuple(actual) != expected_values:
            raise ValueError(f"CSV values do not match the source Parquet record: {actual}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Write only the report sample CSV.")
    output_path = REPORT_OUTPUT_PATH if parser.parse_args().report else OUTPUT_PATH
    records = select_records()
    export_and_verify(records, output_path)
    print(f"Wrote and verified {len(records)} records to {output_path}")


if __name__ == "__main__":
    main()
