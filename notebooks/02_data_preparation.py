"""
1. Joins the local fund and submission filings, then examines how repeated 
filings change when grouped by calendar quarter or exact report date.

2. Compares net assets and all nine monthly flow fields for filings with the
same series ID and exact report date.
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md("""# SEC N-PORT data preparation""")
    return (mo,)


@app.cell
def _():
    from pathlib import Path

    import duckdb

    data_dir = Path(__file__).resolve().parents[1] / "data" / "raw" / "sec_nport_hf"
    source_connection = duckdb.connect(":memory:")
    for _variable, _table in (("fund_files", "FUND_REPORTED_INFO"), ("submission_files", "SUBMISSION"),):
        _files = sorted(
            file.as_posix()
            for year in range(2023, 2026)
            for file in (data_dir / _table).glob(f"year={year}/quarter=*/*.parquet")
            if file.is_file())
        if not _files:
            raise FileNotFoundError(f"No local Parquet files found for {_table} in {data_dir}")
        source_connection.execute(f"SET VARIABLE {_variable} = ?", [_files])
        source_connection.execute(f"""
            CREATE TEMP VIEW {_table} AS
            SELECT * FROM read_parquet(getvariable('{_variable}'), hive_partitioning = false)
        """)
    return (source_connection,)


@app.cell
def _(mo, source_connection):
    source_connection.execute("""
        CREATE OR REPLACE TEMP TABLE joined_filings AS
        SELECT
            fund.SERIES_ID,
            fund.SERIES_NAME,
            fund.ACCESSION_NUMBER,
            fund.NET_ASSETS,
            fund.SALES_FLOW_MON1,
            fund.SALES_FLOW_MON2,
            fund.SALES_FLOW_MON3,
            fund.REDEMPTION_FLOW_MON1,
            fund.REDEMPTION_FLOW_MON2,
            fund.REDEMPTION_FLOW_MON3,
            fund.REINVESTMENT_FLOW_MON1,
            fund.REINVESTMENT_FLOW_MON2,
            fund.REINVESTMENT_FLOW_MON3,
            submission.REPORT_DATE,
            submission.FILING_DATE,
            submission.SUB_TYPE,
            submission.IS_LAST_FILING,
            year(try_cast(submission.REPORT_DATE AS DATE)) AS reporting_year,
            quarter(try_cast(submission.REPORT_DATE AS DATE)) AS reporting_quarter
        FROM FUND_REPORTED_INFO AS fund
        LEFT JOIN SUBMISSION AS submission USING (ACCESSION_NUMBER);
    """)
    joined_connection = source_connection
    joined_preview = joined_connection.sql("""
        SELECT *
        FROM joined_filings
        ORDER BY ACCESSION_NUMBER
        LIMIT 5
    """).df()

    mo.vstack([mo.md("""## Joined filings"""), mo.ui.table(joined_preview, selection=None),])
    return (joined_connection,)


@app.cell
def _(joined_connection, mo):
    joined_connection.execute("""
        CREATE OR REPLACE TEMP VIEW filing_keys AS
        SELECT *, try_cast(REPORT_DATE AS DATE) AS exact_date,
            coalesce(ends_with(SUB_TYPE, '/A'), false) AS is_amended  -- /A is an amendment
        FROM joined_filings
        WHERE SERIES_ID IS NOT NULL AND reporting_year IS NOT NULL;

        CREATE OR REPLACE TEMP VIEW repeated_quarters AS
        SELECT SERIES_ID, reporting_year, reporting_quarter,
            count(*) AS filing_rows,
            count(DISTINCT exact_date) AS report_dates,
            count(DISTINCT FILING_DATE) AS filing_dates,
            count(DISTINCT ACCESSION_NUMBER) AS accessions,
            count(*) FILTER (WHERE is_amended) AS amendments
        FROM filing_keys
        GROUP BY SERIES_ID, reporting_year, reporting_quarter
        HAVING count(*) > 1;
    """)
    quarter_connection = joined_connection
    quarter_summary = quarter_connection.sql("""
        SELECT
            count(*) AS "Repeated series-quarters",
            count(*) FILTER (WHERE amendments > 0) AS "With amendments",
            count(*) FILTER (WHERE amendments = 0) AS "Without amendments",
            count(*) FILTER (WHERE report_dates > 1) AS "Multiple report dates",
            count(*) FILTER (WHERE report_dates = 1) AS "One report date"
        FROM repeated_quarters
    """).df()

    mo.vstack([mo.md("""## Repeated series-quarters"""), mo.ui.table(quarter_summary, selection=None),])
    return quarter_connection, quarter_summary


@app.cell
def _(mo, quarter_connection):
    quarter_connection.execute("""
        CREATE OR REPLACE TEMP VIEW repeated_dates AS
        SELECT SERIES_ID, exact_date,
            count(*) AS filing_rows,
            count(*) FILTER (WHERE is_amended) AS amendments
        FROM filing_keys
        GROUP BY SERIES_ID, exact_date
        HAVING count(*) > 1;
    """)
    date_connection = quarter_connection
    exact_summary = date_connection.sql("""
        SELECT
            count(*) AS "Repeated series-dates",
            count(*) FILTER (
                WHERE amendments BETWEEN 1 AND filing_rows - 1
            ) AS "Original-type and amended",
            count(*) FILTER (WHERE amendments = filing_rows) AS "Amended only",
            count(*) FILTER (WHERE amendments = 0) AS "Without amendments"
        FROM repeated_dates
    """).df()

    mo.vstack([mo.md("""
        ## Repeated exact report dates

        **Amended only** means every filing in the group is an amendment within
        our downloaded 2023-2025 selection. An original filing could exist outside
        this selection.
        """),mo.ui.table(exact_summary, selection=None),])
    return date_connection, exact_summary


@app.cell
def _(date_connection, mo):
    unamended_summary = date_connection.sql("""
        SELECT
            count(*) FILTER (WHERE report_dates > 1) AS "Multiple report dates",
            count(*) FILTER (
                WHERE report_dates = 1 AND filing_dates > 1
            ) AS "Same report date, multiple filing dates",
            count(*) FILTER (
                WHERE report_dates = 1 AND filing_dates = 1
            ) AS "Same report date, one filing date",
            count(*) FILTER (
                WHERE report_dates = 1 AND filing_dates = 0
            ) AS "Same report date, no filing date",
            count(*) FILTER (WHERE accessions < filing_rows) AS "Repeated accession"
        FROM repeated_quarters
        WHERE amendments = 0
    """).df()

    filing_examples = date_connection.sql("""
        WITH classified AS (
            SELECT *, CASE
                WHEN amendments > 0 AND report_dates = 1 AND amendments < filing_rows
                    THEN '1. Same report date, original-type and amended'
                WHEN amendments = filing_rows AND report_dates = 1
                    THEN '2. Same report date, amendments only'
                WHEN amendments = 0 AND report_dates > 1
                    THEN '3. No amendment, multiple report dates'
                WHEN amendments = 0 AND filing_dates > 1
                    THEN '4. No amendment, multiple filing dates'
                WHEN amendments = 0 AND filing_dates = 1
                    THEN '5. No amendment, same report and filing dates'
            END AS example
            FROM repeated_quarters
        ), selected AS (
            SELECT * FROM classified WHERE example IS NOT NULL
            QUALIFY row_number() OVER (
                PARTITION BY example
                ORDER BY filing_rows, SERIES_ID,
                    reporting_year, reporting_quarter
            ) = 1
        )
        SELECT example, f.SERIES_ID, f.SERIES_NAME, f.reporting_year, f.reporting_quarter,
            f.exact_date, f.FILING_DATE, f.ACCESSION_NUMBER, f.SUB_TYPE, f.IS_LAST_FILING
        FROM selected
        JOIN filing_keys AS f USING (SERIES_ID, reporting_year, reporting_quarter)
        ORDER BY example, f.exact_date, f.FILING_DATE, f.ACCESSION_NUMBER
    """).df()
    quarter_examples = date_connection.sql("""
        WITH example_groups AS (
            SELECT *
            FROM repeated_quarters
            QUALIFY row_number() OVER (
                PARTITION BY amendments > 0
                ORDER BY filing_rows DESC, SERIES_ID, reporting_year, reporting_quarter
            ) <= 2
        )
        SELECT
            groups.amendments > 0 AS group_has_amendment,
            filings.SERIES_ID,
            filings.SERIES_NAME,
            filings.reporting_year AS year,
            filings.reporting_quarter AS quarter,
            filings.REPORT_DATE,
            filings.FILING_DATE,
            filings.ACCESSION_NUMBER,
            filings.SUB_TYPE,
            filings.IS_LAST_FILING
        FROM example_groups AS groups
        JOIN joined_filings AS filings USING (SERIES_ID, reporting_year, reporting_quarter)
        ORDER BY group_has_amendment DESC, filings.SERIES_ID, year, quarter,
            filings.FILING_DATE, filings.ACCESSION_NUMBER
    """).df()

    mo.vstack([mo.md("""## Original and amended filings"""),
                mo.ui.table(unamended_summary, selection=None),
                mo.ui.tabs({
                    "Representative filing patterns": mo.ui.table(filing_examples, selection=None),
                    "Largest repeated quarters": mo.ui.table(quarter_examples, selection=None),}),])
    return (unamended_summary,)


@app.cell(hide_code=True)
def _(exact_summary, mo, quarter_summary, unamended_summary):
    mo.md(f"""
    ## Findings
    {quarter_summary.at[0, "Multiple report dates"]:,} of
    {quarter_summary.at[0, "Repeated series-quarters"]:,} repeated quarters contain
    multiple report dates. Grouping on the exact date reveals
    {exact_summary.at[0, "Repeated series-dates"]:,} repeated series-date groups.
    Among repeated quarters without amendments,
    {unamended_summary.at[0, "Same report date, one filing date"]:,} have a single
    report date and filing date.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""## Financial differences between repeated filings""")
    return


@app.cell
def _(date_connection, mo):
    date_connection.execute("""
        CREATE OR REPLACE TEMP VIEW repeated_financial_values AS
        SELECT *
        FROM (
            SELECT f.SERIES_ID, f.exact_date, f.ACCESSION_NUMBER, f.FILING_DATE,
                f.SUB_TYPE, f.NET_ASSETS,
                f.SALES_FLOW_MON1, f.SALES_FLOW_MON2, f.SALES_FLOW_MON3,
                f.REDEMPTION_FLOW_MON1, f.REDEMPTION_FLOW_MON2, f.REDEMPTION_FLOW_MON3,
                f.REINVESTMENT_FLOW_MON1, f.REINVESTMENT_FLOW_MON2, f.REINVESTMENT_FLOW_MON3
            FROM filing_keys AS f
            JOIN repeated_dates USING (SERIES_ID, exact_date)
        )
        UNPIVOT INCLUDE NULLS (
            amount FOR financial_field IN (
                NET_ASSETS,
                SALES_FLOW_MON1, SALES_FLOW_MON2, SALES_FLOW_MON3,
                REDEMPTION_FLOW_MON1, REDEMPTION_FLOW_MON2, REDEMPTION_FLOW_MON3,
                REINVESTMENT_FLOW_MON1, REINVESTMENT_FLOW_MON2, REINVESTMENT_FLOW_MON3
            )
        );

        CREATE OR REPLACE TEMP VIEW differing_financial_fields AS
        SELECT SERIES_ID, exact_date, financial_field,
            count(amount) BETWEEN 1 AND count(*) - 1 AS mixed_missing,
            count(DISTINCT amount) > 1 AS different_reported_amounts
        FROM repeated_financial_values
        GROUP BY SERIES_ID, exact_date, financial_field
        HAVING mixed_missing OR different_reported_amounts;
    """)

    financial_summary = date_connection.sql("""
        WITH differences AS (
            SELECT SERIES_ID, exact_date, bool_or(mixed_missing) AS mixed_missing,
                bool_or(different_reported_amounts) AS different_reported_amounts
            FROM differing_financial_fields
            GROUP BY SERIES_ID, exact_date
        )
        SELECT
            CASE WHEN grouping(amendments > 0) = 1 THEN 'All groups'
                WHEN amendments > 0 THEN 'With amendments'
                ELSE 'Original-type only' END AS "Filing group",
            count(*) AS "Groups",
            count(*) FILTER (WHERE differences.exact_date IS NULL) AS "Financially identical",
            count(*) FILTER (WHERE differences.exact_date IS NOT NULL) AS "Different",
            count(*) FILTER (WHERE mixed_missing) AS "Missing vs. reported",
            count(*) FILTER (WHERE different_reported_amounts) AS "Different reported amounts"
        FROM repeated_dates
        LEFT JOIN differences USING (SERIES_ID, exact_date)
        GROUP BY GROUPING SETS ((amendments > 0), ())
        ORDER BY grouping(amendments > 0) DESC, (amendments > 0) DESC
    """).df()

    financial_examples = date_connection.sql("""
        WITH example_groups AS (
            SELECT r.SERIES_ID, r.exact_date, r.amendments > 0 AS has_amendment
            FROM repeated_dates AS r
            JOIN differing_financial_fields USING (SERIES_ID, exact_date)
            GROUP BY r.SERIES_ID, r.exact_date, r.amendments, r.filing_rows
            QUALIFY row_number() OVER (
                PARTITION BY r.amendments > 0
                ORDER BY r.filing_rows, count(*), r.SERIES_ID, r.exact_date
            ) <= 2
        )
        SELECT
            CASE WHEN g.has_amendment THEN 'With amendments'
                ELSE 'Original-type only' END AS "Filing group",
            f.SERIES_ID,
            f.exact_date AS REPORT_DATE,
            f.financial_field AS "Differing field",
            f.ACCESSION_NUMBER,
            f.FILING_DATE,
            f.SUB_TYPE,
            coalesce(cast(f.amount AS VARCHAR), 'Missing') AS "Reported value"
        FROM example_groups AS g
        JOIN differing_financial_fields USING (SERIES_ID, exact_date)
        JOIN repeated_financial_values AS f USING (SERIES_ID, exact_date, financial_field)
        ORDER BY g.has_amendment DESC, f.SERIES_ID, f.exact_date, f.financial_field,
            f.FILING_DATE, f.ACCESSION_NUMBER
    """).df()

    mo.vstack([mo.ui.table(financial_summary, selection=None), mo.ui.table(financial_examples, page_size=12, selection=None),])
    return financial_examples, financial_summary


@app.cell(hide_code=True)
def _(financial_summary, mo):
    _totals = financial_summary.set_index("Filing group").loc["All groups"]
    mo.md(f"""
        **Interpretation.** Of {_totals["Groups"]:,} repeated series-date groups,
        {_totals["Financially identical"]:,} agree across all ten financial fields and
        {_totals["Different"]:,} differ.
        Among the differing groups,
        {_totals["Missing vs. reported"]:,} have missing-versus-reported values,
        and {_totals["Different reported amounts"]:,} have different reported amounts.
    """)
    return


if __name__ == "__main__":
    app.run()
