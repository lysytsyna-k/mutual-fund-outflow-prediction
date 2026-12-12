"""
1. Joins the local fund and submission filings, then examines how repeated 
filings change when grouped by calendar quarter or exact report date.

2. Compares net assets and all nine monthly flow fields for filings with the
same series ID and exact report date.

3. Selects the latest usable filing date for each series ID and exact report date,
then resolves ties by comparing financial values and accession order.

4. Classifies the selected filings using the available N-CEN fund classification data.

5. Finalizes the modeling cohort.
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md("""# SEC N-PORT data preparation""")
    return (mo,)


@app.function
def open_nport_source():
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
    return source_connection


@app.cell
def _(open_nport_source):
    from pathlib import Path

    source_connection = open_nport_source()
    return Path, source_connection


@app.function
def join_nport_filings(source_connection):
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


@app.cell
def _(join_nport_filings, mo, source_connection):
    join_nport_filings(source_connection)
    joined_connection = source_connection
    joined_preview = joined_connection.sql("""
        SELECT *
        FROM joined_filings
        ORDER BY ACCESSION_NUMBER
        LIMIT 5
    """).df()

    mo.vstack([mo.md("""## Joined filings"""), mo.ui.table(joined_preview, selection=None),])
    return (joined_connection,)


@app.function
def create_filing_keys(joined_connection):
    joined_connection.execute("""
        CREATE OR REPLACE TEMP VIEW filing_keys AS
        SELECT *, try_cast(REPORT_DATE AS DATE) AS exact_date,
            coalesce(ends_with(SUB_TYPE, '/A'), false) AS is_amended  -- /A is an amendment
        FROM joined_filings
        WHERE SERIES_ID IS NOT NULL AND reporting_year IS NOT NULL;
    """)


@app.cell
def _(create_filing_keys, joined_connection, mo):
    create_filing_keys(joined_connection)
    joined_connection.execute("""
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
    mo.md("""
    ## Financial differences between repeated filings
    """)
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
    return (financial_summary,)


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


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Historical Filing Selection
    """)
    return


@app.function
def select_finalized_filings(date_connection):
    date_connection.execute("""
        -- Rank valid filing dates newest first within each series and report date
        CREATE OR REPLACE TEMP VIEW ranked_historical_filings AS
        SELECT filing.*,
            CASE WHEN isfinite(parsed_date) THEN parsed_date END AS usable_filing_date,
            rank() OVER (
                PARTITION BY SERIES_ID, exact_date
                ORDER BY usable_filing_date DESC NULLS LAST
            ) AS filing_date_rank
        FROM filing_keys AS filing
        CROSS JOIN LATERAL (SELECT try_cast(FILING_DATE AS DATE) AS parsed_date)
        WHERE nullif(trim(SERIES_ID), '') IS NOT NULL AND isfinite(exact_date);

        -- Classify each group using only the latest usable date's financial values
        CREATE OR REPLACE TEMP VIEW historical_filing_outcomes AS
        SELECT SERIES_ID, exact_date, count(*) AS filing_count,
            max(usable_filing_date) AS latest_filing_date,
            count(usable_filing_date) FILTER (WHERE filing_date_rank = 1) AS latest_filing_count,
            count(DISTINCT (
                NET_ASSETS,
                SALES_FLOW_MON1, SALES_FLOW_MON2, SALES_FLOW_MON3,
                REDEMPTION_FLOW_MON1, REDEMPTION_FLOW_MON2, REDEMPTION_FLOW_MON3,
                REINVESTMENT_FLOW_MON1, REINVESTMENT_FLOW_MON2, REINVESTMENT_FLOW_MON3
            )) FILTER (WHERE filing_date_rank = 1
                AND usable_filing_date IS NOT NULL) AS latest_financial_versions,
            CASE
                WHEN latest_filing_count = 0 THEN 'Unresolved: no usable filing date'
                WHEN filing_count = 1 THEN 'Selected: single filing'
                WHEN latest_filing_count = 1 THEN 'Selected: unique latest filing date'
                WHEN latest_financial_versions = 1 THEN 'Selected: identical-value tie'
                ELSE 'Unresolved: conflicting latest filings'
            END AS selection_outcome
        FROM ranked_historical_filings
        GROUP BY SERIES_ID, exact_date;

        -- Keep only resolved candidates
        CREATE OR REPLACE TEMP VIEW finalized_fund_filings AS
        SELECT filing.SERIES_ID, filing.SERIES_NAME, filing.ACCESSION_NUMBER,
            filing.exact_date AS REPORT_DATE, filing.FILING_DATE, filing.SUB_TYPE,
            filing.IS_LAST_FILING, filing.NET_ASSETS,
            filing.SALES_FLOW_MON1, filing.SALES_FLOW_MON2, filing.SALES_FLOW_MON3,
            filing.REDEMPTION_FLOW_MON1, filing.REDEMPTION_FLOW_MON2, filing.REDEMPTION_FLOW_MON3,
            filing.REINVESTMENT_FLOW_MON1, filing.REINVESTMENT_FLOW_MON2, filing.REINVESTMENT_FLOW_MON3,
            filing.reporting_year, filing.reporting_quarter, outcome.selection_outcome AS selection_reason
        FROM ranked_historical_filings AS filing
        JOIN historical_filing_outcomes AS outcome USING (SERIES_ID, exact_date)
        WHERE filing.filing_date_rank = 1 AND starts_with(outcome.selection_outcome, 'Selected:')
        QUALIFY row_number() OVER (
            PARTITION BY filing.SERIES_ID, filing.exact_date
            ORDER BY filing.ACCESSION_NUMBER ASC NULLS LAST
        ) = 1;
    """)


@app.cell
def _(date_connection, select_finalized_filings):
    select_finalized_filings(date_connection)
    historical_connection = date_connection
    return (historical_connection,)


@app.cell
def _(historical_connection, mo):
    selection_summary = historical_connection.sql("""
        WITH input AS (
            SELECT count(*) AS joined_rows,
                count(*) FILTER (WHERE nullif(trim(SERIES_ID), '') IS NULL) AS missing_id,
                count(*) FILTER (WHERE REPORT_DATE IS NULL) AS missing_report_date,
                count(*) FILTER (WHERE REPORT_DATE IS NOT NULL
                    AND NOT coalesce(isfinite(try_cast(REPORT_DATE AS DATE)), false))
                    AS invalid_report_date,
                count(*) FILTER (WHERE nullif(trim(SERIES_ID), '') IS NULL
                    OR NOT coalesce(isfinite(try_cast(REPORT_DATE AS DATE)), false))
                    AS ineligible_rows
            FROM joined_filings
        ), eligible AS (
            SELECT count(*) AS groups, count(*) FILTER (WHERE filing_count > 1) AS repeated,
                count(DISTINCT SERIES_ID) AS series,
                count(*) FILTER (WHERE starts_with(selection_outcome, 'Unresolved:')) AS unresolved
            FROM historical_filing_outcomes
        ), final AS (
            SELECT count(*) AS selected_rows, count(DISTINCT SERIES_ID) AS retained_series
            FROM finalized_fund_filings
        )
        SELECT metric AS "Metric", records AS "Count"
        FROM input, eligible, final,
            LATERAL (VALUES
                (1, 'Original joined records', joined_rows),
                (2, 'Records missing SERIES_ID', missing_id),
                (3, 'Records missing REPORT_DATE', missing_report_date),
                (4, 'Records with invalid non-null REPORT_DATE', invalid_report_date),
                (5, 'Ineligible records (either key issue)', ineligible_rows),
                (6, 'Eligible series-date groups', groups),
                (7, 'Eligible groups with multiple filings', repeated),
                (8, 'Eligible distinct series', series),
                (9, 'Unresolved groups', unresolved),
                (10, 'Final selected records', selected_rows),
                (11, 'Distinct series retained', retained_series)
            ) AS metrics(position, metric, records)
        ORDER BY position
    """).df()

    selection_counts = historical_connection.sql("""
        WITH counts AS (
            SELECT selection_outcome, count(*) AS groups
            FROM historical_filing_outcomes
            GROUP BY selection_outcome
        )
        SELECT outcomes.selection_outcome AS "Outcome",
            coalesce(counts.groups, 0) AS "Groups"
        FROM (VALUES
            (1, 'Selected: single filing'),
            (2, 'Selected: unique latest filing date'),
            (3, 'Selected: identical-value tie'),
            (4, 'Unresolved: conflicting latest filings'),
            (5, 'Unresolved: no usable filing date')
        ) AS outcomes(position, selection_outcome)
        LEFT JOIN counts USING (selection_outcome)
        ORDER BY outcomes.position
    """).df()

    selection_validation = historical_connection.sql("""
        WITH eligible AS (
            SELECT DISTINCT SERIES_ID, exact_date
            FROM joined_filings
            CROSS JOIN LATERAL (SELECT try_cast(REPORT_DATE AS DATE) AS exact_date)
            WHERE nullif(trim(SERIES_ID), '') IS NOT NULL AND isfinite(exact_date)
        ), selected AS (
            SELECT SERIES_ID, REPORT_DATE AS exact_date, count(*) AS records
            FROM finalized_fund_filings
            GROUP BY SERIES_ID, REPORT_DATE
        )
        SELECT
            count(*) FILTER (WHERE coalesce(records, 0) > 1) AS repeated_final_keys,
            count(*) FILTER (
                WHERE eligible.exact_date IS NULL OR selection_outcome IS NULL
                    OR NOT coalesce(
                        (starts_with(selection_outcome, 'Selected:') AND coalesce(records, 0) = 1)
                        OR (starts_with(selection_outcome, 'Unresolved:') AND records IS NULL),
                        false
                    )
            ) AS accounting_errors
        FROM eligible
        FULL JOIN historical_filing_outcomes USING (SERIES_ID, exact_date)
        FULL JOIN selected USING (SERIES_ID, exact_date)
    """).fetchall()
    if selection_validation != [(0, 0)]:
        raise ValueError(f"Historical filing selection failed validation: {selection_validation}")

    mo.vstack([mo.md("### Before and after"), mo.ui.table(selection_summary, page_size=15, selection=None), mo.md("### Selection outcomes"), mo.ui.table(selection_counts, selection=None),])
    return (selection_summary,)


@app.cell
def _(historical_connection, mo):
    selection_examples = historical_connection.sql("""
        WITH examples AS (
            SELECT *
            FROM historical_filing_outcomes
            WHERE starts_with(selection_outcome, 'Selected:')
            QUALIFY row_number() OVER (
                PARTITION BY selection_outcome
                ORDER BY SERIES_ID, exact_date
            ) <= 2
        )
        SELECT e.selection_outcome AS "Outcome", f.SERIES_ID, f.REPORT_DATE,
            e.filing_count AS "Filings in group",
            e.latest_filing_count AS "Filings on latest date",
            f.ACCESSION_NUMBER, f.FILING_DATE, f.SUB_TYPE
        FROM examples AS e
        JOIN finalized_fund_filings AS f
            ON e.SERIES_ID = f.SERIES_ID AND e.exact_date = f.REPORT_DATE
        ORDER BY e.selection_outcome, f.SERIES_ID, f.REPORT_DATE
    """).df()
    unresolved_cases = historical_connection.sql("""
        SELECT o.SERIES_ID, o.exact_date AS REPORT_DATE,
            o.selection_outcome AS "Reason", o.filing_count AS "Filings in group",
            o.latest_filing_date AS "Latest usable filing date",
            f.FILING_DATE, f.ACCESSION_NUMBER, f.SUB_TYPE
        FROM historical_filing_outcomes AS o
        JOIN ranked_historical_filings AS f USING (SERIES_ID, exact_date)
        WHERE starts_with(o.selection_outcome, 'Unresolved:') AND f.filing_date_rank = 1
        ORDER BY o.selection_outcome, o.SERIES_ID, o.exact_date, f.ACCESSION_NUMBER
    """).df()

    mo.vstack([mo.md("### Examples of selected filings"), mo.ui.table(selection_examples, selection=None), mo.md("### Unresolved cases"), mo.md("No unresolved groups.") if unresolved_cases.empty else mo.ui.table(unresolved_cases, selection=None),])
    return


@app.cell(hide_code=True)
def _(mo, selection_summary):
    _counts = selection_summary.set_index("Metric")["Count"]
    _eligible = _counts["Eligible series-date groups"]
    _selected = _counts["Final selected records"]
    _retention = f" ({_selected / _eligible:.2%})" if _eligible else ""
    mo.md(f"""
    The selection retains {_selected:,} of {_eligible:,} eligible series-date
    groups{_retention}, spanning {_counts["Distinct series retained"]:,} series.

    `finalized_fund_filings` represents the latest versions available in this
    extract and can support historical outcome construction. Historical
    predictors must use only filings publicly available by each prediction
    date. 
    """)
    return


@app.cell
def _(mo, source_connection):
    etf_column_check = source_connection.sql("""
        SELECT requested.column_name AS "Column",
            available.name IS NOT NULL AS "Exists"
        FROM (VALUES ('IS_ETF'), ('IS_ETMF')) AS requested(column_name)
        LEFT JOIN pragma_table_info('FUND_REPORTED_INFO') AS available
            ON upper(available.name) = requested.column_name
        ORDER BY requested.column_name
    """).df()
    mo.vstack([
        mo.md("### ETF and ETMF columns in FUND_REPORTED_INFO"),
        mo.ui.table(etf_column_check, selection=None),
    ])
    return (etf_column_check,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## N-CEN fund classification

    Form N-CEN is an SEC annual report with ETF, ETMF, and other fund-type
    indicators. We combine the available reports into one classification per
    SERIES_ID and join it to finalized N-PORT filings on SERIES_ID.
    Unmatched series are absent from the loaded N-CEN data.
    """)
    return


@app.function
def load_ncen_filings(historical_connection):
    from pathlib import Path

    ncen_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "ncen_fund_classification.parquet"
    historical_connection.read_parquet(ncen_path.as_posix()).create_view("ncen_fund_filings", replace=True)


@app.cell
def _(historical_connection, load_ncen_filings, mo):
    load_ncen_filings(historical_connection)
    source_quarters = historical_connection.sql("""
        SELECT SOURCE_YEAR AS "Source year", SOURCE_QUARTER AS "Source quarter",
            count(*) AS "N-CEN fund rows"
        FROM ncen_fund_filings
        GROUP BY SOURCE_YEAR, SOURCE_QUARTER
        ORDER BY SOURCE_YEAR, SOURCE_QUARTER
    """).df()
    ncen_connection = historical_connection
    mo.vstack([mo.md("### Source quarters in the Parquet"), mo.ui.table(source_quarters, selection=None),])
    return (ncen_connection,)


@app.function
def classify_nport_filings(ncen_connection):
    ncen_connection.execute("""
        CREATE OR REPLACE TEMP VIEW ncen_filing_types AS
        SELECT upper(trim(f.SERIES_ID)) AS SERIES_ID, f.ACCESSION_NUMBER,
            f.REPORT_ENDING_PERIOD AS report_period, f.FILING_DATE AS ncen_filing_date,
            f.SOURCE_YEAR, f.SOURCE_QUARTER, f.INVESTMENT_COMPANY_TYPE, f.IS_ETF, f.IS_ETMF,
            CASE
                WHEN f.IS_ETF = 'Y' AND f.IS_ETMF = 'Y' THEN 'Conflicting flags'
                WHEN f.IS_ETF = 'Y' THEN 'Confirmed ETF'
                WHEN f.IS_ETMF = 'Y' THEN 'Confirmed ETMF'
                WHEN 'Y' IN (f.IS_INTERVAL, f.IS_MONEY_MARKET)
                    OR f.INVESTMENT_COMPANY_TYPE IN ('N-1', 'N-2', 'N-3', 'N-4', 'N-5', 'N-6', 'S-6')
                    THEN 'Other identified fund type'
                WHEN f.INVESTMENT_COMPANY_TYPE = 'N-1A'
                    AND ('Y' IN (f.IS_FUND_TYPE_NA, f.IS_INDEX, f.IS_FUND_OF_FUND,
                        f.IS_MASTER_FEEDER, f.IS_TARGET_DATE, f.IS_UNDERLYING_FUND)
                        OR (f.IS_ETF = 'N' AND f.IS_ETMF = 'N'))
                    THEN 'Potential traditional mutual fund'
                ELSE 'Unknown'
            END AS filing_classification
        FROM ncen_fund_filings AS f
        WHERE nullif(trim(f.SERIES_ID), '') IS NOT NULL;

        CREATE OR REPLACE TEMP VIEW ncen_series_classification AS
        SELECT SERIES_ID,
            count(DISTINCT report_period) AS distinct_report_periods,
            count(DISTINCT filing_classification) FILTER (
                WHERE filing_classification NOT IN ('Unknown', 'Conflicting flags')
            ) AS identified_classifications,
            bool_or(filing_classification = 'Conflicting flags')
                OR identified_classifications > 1 AS has_conflict,
            CASE WHEN NOT has_conflict AND identified_classifications = 1
                THEN min(filing_classification) FILTER (
                    WHERE filing_classification NOT IN ('Unknown', 'Conflicting flags')
                )
                ELSE 'Unknown or conflicting'
            END AS fund_classification
        FROM ncen_filing_types
        GROUP BY SERIES_ID;

        CREATE OR REPLACE TEMP VIEW classified_fund_filings AS
        SELECT nport.*, ncen.SERIES_ID IS NOT NULL AS ncen_matched,
            coalesce(ncen.fund_classification, 'Unknown or conflicting') AS fund_classification,
            coalesce(ncen.has_conflict, false) AS ncen_classification_conflict
        FROM finalized_fund_filings AS nport
        LEFT JOIN ncen_series_classification AS ncen
            ON upper(trim(nport.SERIES_ID)) = ncen.SERIES_ID;
    """)


@app.cell
def _(classify_nport_filings, mo, ncen_connection):
    classify_nport_filings(ncen_connection)
    classification_connection = ncen_connection
    mo.md("""
    ### Classification rules

    ETF and ETMF flags take priority. Other identified types include money
    market and interval funds and specified non-N-1A registration types.
    Potential traditional mutual funds require N-1A registration plus a
    qualifying series-level indicator or explicit negative ETF and ETMF flags.

    Conflicting flags or different identified types across reports leave a
    series unresolved. An unknown report adds no conflicting evidence.

    [SEC N-CEN data dictionary](https://www.sec.gov/files/ncen_readme.pdf)
    """)
    return (classification_connection,)


@app.cell
def _(classification_connection, mo):
    ncen_match_summary = classification_connection.sql("""
        SELECT count(DISTINCT SERIES_ID) FILTER (WHERE ncen_matched) AS "N-PORT series matched",
            count(DISTINCT SERIES_ID) FILTER (WHERE NOT ncen_matched) AS "N-PORT series unmatched",
            (SELECT count(*) FROM ncen_series_classification
                WHERE distinct_report_periods > 1) AS "N-CEN series with multiple report periods",
            (SELECT count(*) FROM ncen_series_classification
                WHERE identified_classifications > 1) AS "N-CEN series with contradictory reports",
            count(DISTINCT SERIES_ID) FILTER (WHERE ncen_classification_conflict)
                AS "Matched N-PORT series with conflicts"
        FROM classified_fund_filings
    """).df()
    ncen_classification_summary = classification_connection.sql("""
        WITH counts AS (
            SELECT fund_classification, count(DISTINCT SERIES_ID) AS series_count,
                count(*) AS record_count
            FROM classified_fund_filings
            GROUP BY fund_classification
        )
        SELECT choices.fund_classification AS "Classification",
            coalesce(series_count, 0) AS "Series",
            coalesce(record_count, 0) AS "Finalized records"
        FROM (VALUES
            (1, 'Confirmed ETF'), (2, 'Confirmed ETMF'), (3, 'Other identified fund type'),
            (4, 'Potential traditional mutual fund'), (5, 'Unknown or conflicting')
        ) AS choices(position, fund_classification)
        LEFT JOIN counts USING (fund_classification)
        ORDER BY position
    """).df()
    ncen_conflict_details = classification_connection.sql("""
        SELECT DISTINCT r.SERIES_ID, r.report_period, r.ncen_filing_date,
            r.ACCESSION_NUMBER, r.IS_ETF, r.IS_ETMF, r.filing_classification
        FROM ncen_filing_types AS r
        JOIN ncen_series_classification AS c USING (SERIES_ID)
        WHERE c.has_conflict
        ORDER BY r.SERIES_ID, r.report_period, r.ncen_filing_date, r.ACCESSION_NUMBER
    """).df()
    _original, _classified, _unique = classification_connection.sql("""
        SELECT (SELECT count(*) FROM finalized_fund_filings), count(*),
            count(DISTINCT (SERIES_ID, REPORT_DATE))
        FROM classified_fund_filings
    """).fetchall()[0]
    if not _original == _classified == _unique:
        raise ValueError("N-CEN classification changed the number or uniqueness of N-PORT filings.")

    mo.vstack([
        mo.md("### N-PORT match and classification counts"),
        mo.ui.table(ncen_match_summary, selection=None),
        mo.ui.table(ncen_classification_summary, selection=None),
        mo.md("No classification conflicts in the loaded N-CEN reports.")
        if ncen_conflict_details.empty
        else mo.vstack([
            mo.md("### N-CEN reports with conflicting evidence"),
            mo.ui.table(ncen_conflict_details, page_size=10, selection=None),
        ]),
    ])
    return ncen_match_summary, ncen_classification_summary, ncen_conflict_details


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Candidate mutual fund filings

    The existing N-CEN rule considers the ETF and ETMF flags, other identified
    fund types, and N-1A registration. Potential traditional mutual funds require
    N-1A registration plus a qualifying series-level indicator or explicit negative
    ETF and ETMF flags. Blank ETF flags alone do not establish eligibility.

    The candidate view keeps all finalized reporting dates for eligible series.
    Confirmed ETFs, ETMFs, and other identified fund types are outside the target
    cohort. Unknown or conflicting classifications lack sufficient evidence for
    inclusion. Potential classifications still carry uncertainty.

    The N-CEN classifications come from 2025 filings and are applied retrospectively
    to the 2023-2025 N-PORT histories for cohort selection. Historical predictors
    require information that was available at each prediction date.
    """)
    return


@app.function
def select_candidate_filings(classification_connection):
    classification_connection.execute("""
        CREATE OR REPLACE TEMP VIEW candidate_mutual_fund_filings AS
        SELECT * EXCLUDE (ncen_matched, fund_classification, ncen_classification_conflict)
        FROM classified_fund_filings
        WHERE fund_classification = 'Potential traditional mutual fund'
    """)


@app.cell
def _(classification_connection, mo, select_candidate_filings):
    select_candidate_filings(classification_connection)
    candidate_summary = classification_connection.sql("""
        SELECT count(DISTINCT SERIES_ID) AS "Candidate series",
            count(*) AS "Candidate historical records",
            round(100.0 * count(*) /
                nullif((SELECT count(*) FROM finalized_fund_filings), 0), 2)
                AS "Finalized records retained (%)",
            count(*) - count(DISTINCT (SERIES_ID, REPORT_DATE)) AS "Duplicate series-date keys"
        FROM candidate_mutual_fund_filings
    """).df()
    excluded_classifications = classification_connection.sql("""
        SELECT fund_classification AS "Classification",
            count(*) AS "Excluded records"
        FROM classified_fund_filings
        WHERE fund_classification <> 'Potential traditional mutual fund'
        GROUP BY fund_classification
        ORDER BY "Excluded records" DESC, "Classification"
    """).df()

    mo.vstack([
        mo.ui.table(candidate_summary, selection=None),
        mo.md("### Records outside the candidate view"),
        mo.ui.table(excluded_classifications, selection=None),
])
    candidate_connection = classification_connection
    return candidate_connection, candidate_summary, excluded_classifications


@app.cell
def _(Path, candidate_connection, mo):
    from tempfile import TemporaryDirectory

    export_path = (Path(__file__).resolve().parents[1] / "data" / "processed" / "candidate_mutual_fund_filings.parquet")
    export_path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=export_path.parent) as _temp_dir:
        _temp_path = Path(_temp_dir) / export_path.name
        candidate_connection.execute(
            "COPY (SELECT * FROM candidate_mutual_fund_filings) TO ? (FORMAT PARQUET)",
            [str(_temp_path)],)
        _source_records, _exported_records, _keys_match = candidate_connection.execute(
            """
            WITH source_keys AS (
                SELECT SERIES_ID, REPORT_DATE FROM candidate_mutual_fund_filings
            ), exported_keys AS (
                SELECT SERIES_ID, REPORT_DATE FROM read_parquet(?)
            )
            SELECT (SELECT count(*) FROM source_keys),
                (SELECT count(*) FROM exported_keys),
                NOT EXISTS (SELECT * FROM source_keys EXCEPT SELECT * FROM exported_keys)
                AND NOT EXISTS (SELECT * FROM exported_keys EXCEPT SELECT * FROM source_keys)
            """,
            [str(_temp_path)],).fetchone()
        if _source_records != _exported_records or not _keys_match:
            raise ValueError("Candidate Parquet export differs in record count or series-date keys.")
        _temp_path.replace(export_path)

    mo.md(f"Exported **{_exported_records:,}** records and verified all distinct series-date keys.")
    return


@app.function
def export_dataset_summary():
    """Summarize the existing inputs and saved modeling data for the report."""
    import csv
    from importlib import import_module
    from pathlib import Path

    from src.models.preprocessing import DATASET_PATH, PREDICTOR_COLUMNS

    features = import_module("notebooks.03_feature_engineering")
    output = Path(__file__).resolve().parents[1] / "results" / "data_summary" / "dataset_summary.csv"
    with open_nport_source() as connection:
        fund_partitions, submission_partitions = (
            {Path(path).parent.relative_to(Path(path).parents[2])
             for (path,) in connection.sql(f"SELECT unnest(getvariable('{variable}'))").fetchall()}
            for variable in ("fund_files", "submission_files")
        )
        raw_count = connection.table("FUND_REPORTED_INFO").count("*").fetchall()[0][0]
        submission_count = connection.table("SUBMISSION").count("*").fetchall()[0][0]
        if raw_count != submission_count or fund_partitions != submission_partitions:
            raise ValueError("The N-PORT tables have different row counts or partition coverage.")

        join_nport_filings(connection)
        create_filing_keys(connection)
        select_finalized_filings(connection)
        load_ncen_filings(connection)
        classify_nport_filings(connection)
        select_candidate_filings(connection)

        ncen_records = connection.table("ncen_fund_filings").count("*").fetchall()[0][0]
        ncen_series = connection.table("ncen_series_classification").count("*").fetchall()[0][0]
        finalized = connection.table("finalized_fund_filings").count("*").fetchall()[0][0]
        eligible_records, eligible_series = connection.table("candidate_mutual_fund_filings").aggregate(
            "count(*), count(DISTINCT SERIES_ID)"
        ).fetchall()[0]

        quarterly_outflows = features.build_quarterly_outflows(connection)
        next_outcomes = features.build_next_quarter_outcomes(connection, quarterly_outflows)
        eligible_outcomes = features.filter_eligible_outcomes(next_outcomes)
        outcome_count = eligible_outcomes.count("*").fetchall()[0][0]
        split_candidates = features.build_split_candidates(connection, eligible_outcomes)
        splits = features.summarize_split_candidates(split_candidates).set_index("Split")
        retained_by_split = splits["Final retained observations"].to_dict()
        excluded_by_split = splits["Excluded by cutoff"]
        if outcome_count != sum(retained_by_split.values()) + excluded_by_split.sum():
            raise ValueError("Eligible outcomes do not reconcile with the split-boundary counts.")

        saved_dataset = connection.read_parquet(DATASET_PATH.as_posix())
        saved_counts = dict(saved_dataset.aggregate("split, count(*)", group_expr="split").fetchall())
        with output.with_name("dataset_splits.csv").open(encoding="utf-8", newline="") as stream:
            report_counts = {row["split"]: int(row["observations"]) for row in csv.DictReader(stream)}
        if retained_by_split != saved_counts or retained_by_split != report_counts:
            raise ValueError("Reconstructed split counts differ from the saved Parquet or split CSV.")

        predictors = ", ".join(f'"{column}"' for column in PREDICTOR_COLUMNS)
        any_missing = " OR ".join(f'"{column}" IS NULL' for column in PREDICTOR_COLUMNS)
        per_feature_missing = ", ".join(f'count(*) - count("{column}")' for column in PREDICTOR_COLUMNS)
        dataset = saved_dataset.project(f"SERIES_ID, {predictors}")
        observations, final_series, missing_rows, *missing_counts = dataset.aggregate(
            f"count(*), count(DISTINCT SERIES_ID), count(*) FILTER (WHERE {any_missing}), "
            f"{per_feature_missing}"
        ).fetchall()[0]

    summary = {
        "raw_record_count": raw_count,
        "partition_count": len(fund_partitions),
        "ncen_record_count": ncen_records,
        "ncen_series_count": ncen_series,
        "finalized_record_count": finalized,
        "eligible_record_count": eligible_records,
        "eligible_series_count": eligible_series,
        "eligible_outcome_count": outcome_count,
        "training_boundary_excluded": excluded_by_split.at["Train"],
        "validation_boundary_excluded": excluded_by_split.at["Validation"],
        "feature_count": len(PREDICTOR_COLUMNS),
        "missing_observation_percentage": f"{100 * missing_rows / observations:.2f}",
        "maximum_feature_missingness": f"{100 * max(missing_counts) / observations:.2f}",
        "final_series_count": final_series,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("statistic", "value"))
        writer.writerows(summary.items())
    return output


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--export-dataset-summary"]:
        print(f"Wrote {export_dataset_summary()}")
    else:
        app.run()
