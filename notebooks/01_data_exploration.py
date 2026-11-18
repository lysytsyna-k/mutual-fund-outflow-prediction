import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import pandas as pd

    return mo, pd


@app.cell
def _(mo):
    mo.md("""
    # SEC N-PORT data exploration
    """)
    return


@app.cell
def _():
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data" / "raw" / "sec_nport_hf"
    table_names = ("FUND_REPORTED_INFO", "SUBMISSION")
    partitions = {table: {} for table in table_names}
    for table in table_names:
        for path in sorted((data_dir / table).glob("year=*/quarter=*/*.parquet")):
            if path.is_file():
                year = int(path.parent.parent.name.removeprefix("year="))
                quarter = int(path.parent.name.removeprefix("quarter="))
                partitions[table].setdefault((year, quarter), []).append(path)
    return partitions, table_names


@app.cell
def _(mo, partitions, pd, table_names):
    available_periods = sorted(set().union(*partitions.values()))
    coverage = pd.DataFrame([{"Year": year, "Quarter": quarter, **{table: len(partitions[table].get((year, quarter), [])) for table in table_names},} for year, quarter in available_periods], columns=["Year", "Quarter", *table_names],)
    mo.vstack([mo.md("## Local Parquet files by year and quarter"), mo.ui.table(coverage, page_size=12, selection=None),])
    return


@app.cell
def _(mo, partitions, pd):
    shared_periods = partitions["FUND_REPORTED_INFO"].keys() & partitions["SUBMISSION"].keys()
    if not shared_periods:
        raise ValueError("No local year-quarter partition is available in both tables.")
    sample_period = max(shared_periods)

    def preview_partition(table):
        year, quarter = sample_period
        partition_dir = partitions[table][sample_period][0].parent
        sample = pd.read_parquet(partition_dir)
        schema = sample.dtypes.astype(str).rename_axis("Column").reset_index(name="Data type")
        return mo.vstack([mo.md(f"## {table} · {year} Q{quarter}\n\n" 
                                f"**Shape** — {sample.shape[0]:,} rows * {sample.shape[1]} columns"), 
                          mo.md("### Columns and data types"), 
                          mo.ui.table(schema, page_size=12, selection=None), 
                          mo.md("### First five rows"), mo.ui.table(sample.head(5), selection=None),])

    mo.md("The previews use the latest quarter available in both tables.")
    return (preview_partition,)


@app.cell
def _(preview_partition):
    preview_partition("FUND_REPORTED_INFO")
    return


@app.cell
def _(preview_partition):
    preview_partition("SUBMISSION")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Dataset size and identifiers
    """)
    return


@app.cell
def _(partitions, pd, table_names):
    record_counts = []
    identifiers = {}
    for table_name in table_names:
        columns = ["ACCESSION_NUMBER"]
        if table_name == "FUND_REPORTED_INFO":
            columns.append("SERIES_ID")

        batches = []
        for (source_year, source_quarter), files in partitions[table_name].items():
            if 2023 <= source_year <= 2025:
                partition_batches = [pd.read_parquet(file, columns=columns) for file in files]
                batches.extend(partition_batches)
                record_counts.append((source_year, source_quarter, table_name, sum(map(len, partition_batches))))
        identifiers[table_name] = (pd.concat(batches, ignore_index=True) if batches else pd.DataFrame(columns=columns))

    quarterly_records = pd.DataFrame(record_counts, columns=["Year", "Quarter", "Table", "Records"]).pivot(index=["Year", "Quarter"], columns="Table", values="Records")
    quarterly_records = (quarterly_records.reindex(columns=table_names).fillna(0).astype(int).sort_index().reset_index())
    return identifiers, quarterly_records


@app.cell
def _(mo, quarterly_records):
    mo.vstack([mo.md("### Records by source quarter"), mo.ui.table(quarterly_records, page_size=12, selection=None),])
    return


@app.cell
def _(identifiers, mo, pd):
    identifier_summary = []
    for _table_name, rows in identifiers.items():
        accessions = rows["ACCESSION_NUMBER"]
        identifier_summary.append(
            {"Table": _table_name,
            "Total records": len(rows),
            "Unique accessions": accessions.nunique(),
            "Missing accessions": accessions.isna().sum(),
            "Duplicate accession rows": accessions.dropna().duplicated().sum(),
            "Unique series IDs": rows["SERIES_ID"].nunique() if "SERIES_ID" in rows else "N/A",})

    mo.vstack([mo.md("""### Identifier summary"""), mo.ui.table(pd.DataFrame(identifier_summary), selection=None),])
    return


@app.cell
def _(identifiers, mo, pd):
    fund_accessions = set(identifiers["FUND_REPORTED_INFO"]["ACCESSION_NUMBER"].dropna())
    submission_accessions = set(identifiers["SUBMISSION"]["ACCESSION_NUMBER"].dropna())
    accession_overlap = pd.DataFrame([("In both tables", len(fund_accessions & submission_accessions)), 
                                      ("Only in FUND_REPORTED_INFO", len(fund_accessions - submission_accessions)), 
                                      ("Only in SUBMISSION", len(submission_accessions - fund_accessions)),], 
                                     columns=["Filing coverage", "Distinct accessions"],)

    mo.vstack([mo.md("""### Accession overlap"""), mo.ui.table(accession_overlap, selection=None),])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Missing values and numeric conversion
    """)
    return


@app.cell
def _(partitions, pd):
    flow_fields = [f"{field}_MON{month}" for field in ("SALES_FLOW", "REDEMPTION_FLOW", "REINVESTMENT_FLOW") for month in range(1, 4)]

    def read_eda_columns(table, columns):
        files = [file for (year, _quarter), paths in partitions[table].items() if 2023 <= year <= 2025 for file in paths]
        return pd.concat([pd.read_parquet(file, columns=columns) for file in files], ignore_index=True,) if files else pd.DataFrame(columns=columns)

    fund_eda = read_eda_columns("FUND_REPORTED_INFO", ["ACCESSION_NUMBER", "SERIES_ID", "NET_ASSETS", *flow_fields])
    submission_eda = read_eda_columns("SUBMISSION", ["ACCESSION_NUMBER", "REPORT_DATE", "FILING_DATE"])
    parsed_dates = submission_eda[["REPORT_DATE", "FILING_DATE"]].apply(pd.to_datetime, format="%Y-%m-%d", errors="coerce")
    return flow_fields, fund_eda, parsed_dates, submission_eda


@app.cell
def _(fund_eda, parsed_dates, submission_eda):
    accession_dates = submission_eda[["ACCESSION_NUMBER"]].join(parsed_dates)
    fund_reports = fund_eda[["ACCESSION_NUMBER", "SERIES_ID"]].merge(accession_dates.loc[accession_dates["ACCESSION_NUMBER"].notna(),["ACCESSION_NUMBER", "REPORT_DATE"]], on="ACCESSION_NUMBER", how="left", indicator=True, validate="many_to_one",)
    fund_reports["Reporting quarter"] = fund_reports["REPORT_DATE"].dt.to_period("Q")
    return (fund_reports,)


@app.cell
def _(flow_fields, fund_eda, fund_reports, mo, pd):
    raw_amounts = fund_eda[["NET_ASSETS", *flow_fields]]
    numeric_amounts = raw_amounts.apply(pd.to_numeric, errors="coerce")
    finite_amounts = numeric_amounts.notna() & ~numeric_amounts.isin([float("inf"), float("-inf")])
    missing_amounts = raw_amounts.isna()
    amount_summary = pd.DataFrame({"Missing": missing_amounts.sum(), "Missing (%)": (missing_amounts.mean() * 100).round(3), "Conversion failures": (raw_amounts.notna() & numeric_amounts.isna()).sum(), "Non-finite values": numeric_amounts.isin([float("inf"), float("-inf")]).sum(),}).rename_axis("Field").reset_index()

    all_flows = finite_amounts[flow_fields].all(axis=1)
    positive_assets = finite_amounts["NET_ASSETS"] & numeric_amounts["NET_ASSETS"].gt(0)
    report_keys = fund_reports[["SERIES_ID", "Reporting quarter"]]
    asset_keys = pd.MultiIndex.from_frame(report_keys.loc[positive_assets].dropna())
    prior_keys = pd.MultiIndex.from_arrays([report_keys["SERIES_ID"], report_keys["Reporting quarter"] - 1])
    has_prior_assets = prior_keys.isin(asset_keys)
    readiness = pd.DataFrame([("All fund records", len(fund_eda)), ("All nine monthly flows finite", all_flows.sum()), ("All ten fields finite on the same record", finite_amounts.all(axis=1).sum()), ("Finite flows and positive assets in the prior reporting quarter", (all_flows & has_prior_assets).sum()),], columns=["Check", "Records"],)

    mo.vstack([mo.md("""### Missing values and numeric conversion"""), mo.ui.table(amount_summary, page_size=10, selection=None), mo.ui.table(readiness, selection=None),])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Historical coverage
    """)
    return


@app.cell
def _(fund_reports, mo, pd):
    report_quarters = fund_reports["Reporting quarter"]
    series_ids = fund_reports["SERIES_ID"]
    available_observations = report_quarters.groupby(series_ids).nunique()
    distribution = (available_observations.value_counts().sort_index().rename_axis("Distinct reporting quarters").reset_index(name="Series"))

    def has_four_consecutive(quarters):
        quarter_numbers = sorted({quarter.ordinal for quarter in quarters.dropna()})
        return any(last - first == 3 for first, last in zip(quarter_numbers, quarter_numbers[3:]))

    histories = report_quarters.groupby(series_ids).agg(has_four_consecutive)
    history_summary = pd.DataFrame(
        [("Distinct non-null series IDs", len(available_observations)),
         ("Series with at least four consecutive quarters", histories.sum()),
         ("Fund records missing a series ID", series_ids.isna().sum()),
         ("Fund records without a matched accession", fund_reports["_merge"].eq("left_only").sum()),
         ("Fund records matched but missing a usable report date",
          (fund_reports["_merge"].eq("both") & report_quarters.isna()).sum()),], columns=["Check", "Count"],)
    mo.vstack([mo.md("""### Historical coverage"""), mo.ui.table(history_summary, selection=None), mo.ui.table(distribution, page_size=20, selection=None),])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Filing delays
    """)
    return


@app.cell
def _(mo, parsed_dates, pd, submission_eda):
    date_fields = submission_eda[["REPORT_DATE", "FILING_DATE"]]
    date_summary = pd.DataFrame({"Missing": date_fields.isna().sum(), "Invalid non-null": (date_fields.notna() & parsed_dates.isna()).sum(),}).rename_axis("Date field").reset_index()
    filing_delay_days = (parsed_dates["FILING_DATE"] - parsed_dates["REPORT_DATE"]).dt.days
    delay_summary = pd.DataFrame([
        ("Submission records", len(submission_eda)),
        ("Delays with two valid dates", filing_delay_days.notna().sum()),
        ("Records without a calculable delay", filing_delay_days.isna().sum()),
        ("Negative delays", filing_delay_days.lt(0).sum()),
        ("Median delay (days)", filing_delay_days.median()),
        ("90th percentile delay (days)", filing_delay_days.quantile(0.9)),], columns=["Check", "Value"],)
    mo.vstack([mo.md("""### Filing delays"""), mo.ui.table(date_summary, selection=None), mo.ui.table(delay_summary, selection=None),])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Filing dates and data leakage

    We can see that reports are filed way later after the period they describe. This could introduce data leakage.

    **Our solution:** We'll compare `REPORT_DATE` and `FILING_DATE` to measure reporting delays. When building the model, we'll only use information that was publicly available at the prediction date, which will make our evaluation more realistic.
    """)
    return


if __name__ == "__main__":
    app.run()
