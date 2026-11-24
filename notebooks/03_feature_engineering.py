"""
This notebook uses the candidate mutual fund filings from Notebook 02.
It calculates investor outflows from each fund series' reporting history.
Prediction targets and historical features are planned for later steps.
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell(hide_code=True)
def _():
    import marimo as mo
    mo.md("""# Feature engineering""")
    return (mo,)


@app.cell
def _():
    from pathlib import Path
    import duckdb

    candidate_path = (Path(__file__).resolve().parents[1] / "data" / "processed" / "candidate_mutual_fund_filings.parquet")
    connection = duckdb.connect(":memory:")
    candidate_filings = connection.read_parquet(str(candidate_path))
    return candidate_filings, connection


@app.cell
def _(candidate_filings, mo):
    filing_summary = candidate_filings.aggregate("""
        count(DISTINCT SERIES_ID) AS "Fund series",
        count(*) AS "Records",
        min(CAST(REPORT_DATE AS DATE)) AS "First report date",
        max(CAST(REPORT_DATE AS DATE)) AS "Last report date"
    """).df()
    mo.ui.table(filing_summary, selection=None)
    return (filing_summary,)


@app.cell
def _(candidate_filings, mo):
    negative_flow_summary = candidate_filings.aggregate("""
        count(*) FILTER (WHERE least(REDEMPTION_FLOW_MON1, REDEMPTION_FLOW_MON2,
            REDEMPTION_FLOW_MON3) < 0) AS "Records with negative redemptions",
        count(*) FILTER (WHERE least(SALES_FLOW_MON1, SALES_FLOW_MON2,
            SALES_FLOW_MON3) < 0) AS "Records with negative sales",
        count(*) FILTER (WHERE least(REINVESTMENT_FLOW_MON1, REINVESTMENT_FLOW_MON2,
            REINVESTMENT_FLOW_MON3) < 0) AS "Records with negative reinvestments"
    """).df()
    mo.vstack([mo.md("### Records with at least one negative monthly flow"), mo.ui.table(negative_flow_summary, selection=None),])
    return (negative_flow_summary,)


@app.cell
def _(candidate_filings, connection):
    candidate_filings.create_view("candidate_mutual_fund_filings", replace=True)
    connection.execute("""
        CREATE OR REPLACE TEMP VIEW fund_quarterly_outflows AS
        WITH quarterly_flows AS (
            SELECT *,
                SALES_FLOW_MON1 + SALES_FLOW_MON2 + SALES_FLOW_MON3 AS quarterly_sales,
                abs(REDEMPTION_FLOW_MON1) + abs(REDEMPTION_FLOW_MON2) + abs(REDEMPTION_FLOW_MON3)
                    AS quarterly_redemptions,
                REINVESTMENT_FLOW_MON1 + REINVESTMENT_FLOW_MON2 + REINVESTMENT_FLOW_MON3
                    AS quarterly_reinvestments,
                lag(NET_ASSETS) OVER series_history AS previous_net_assets,
                date_diff('day', lag(REPORT_DATE) OVER series_history, REPORT_DATE)
                    AS days_since_previous_report
            FROM candidate_mutual_fund_filings
            WINDOW series_history AS (PARTITION BY SERIES_ID ORDER BY REPORT_DATE)
        ), net_flows AS (
            SELECT *, quarterly_redemptions - quarterly_sales - quarterly_reinvestments
                AS net_outflow
            FROM quarterly_flows
        )
        SELECT *,
            CASE WHEN previous_net_assets > 0 THEN net_outflow / previous_net_assets END
                AS net_outflow_rate
        FROM net_flows
    """)
    fund_quarterly_outflows = connection.table("fund_quarterly_outflows")
    return (fund_quarterly_outflows,)


@app.cell
def _(fund_quarterly_outflows, mo):
    outflow_summary = fund_quarterly_outflows.aggregate("""
        count(*) AS "Records",
        count(net_outflow_rate) AS "Valid rates",
        count(*) FILTER (WHERE net_outflow_rate IS NULL) AS "Missing rates",
        count(*) FILTER (WHERE net_outflow IS NULL) AS "Missing net outflows",
        count(*) FILTER (WHERE previous_net_assets IS NULL) AS "Missing previous assets",
        count(*) FILTER (WHERE previous_net_assets <= 0) AS "Nonpositive previous assets"
    """).df()
    gap_summary = fund_quarterly_outflows.aggregate("""
        count(*) FILTER (WHERE days_since_previous_report IS NULL) AS "No preceding report",
        min(days_since_previous_report) AS "Shortest gap (days)",
        median(days_since_previous_report) AS "Median gap (days)",
        max(days_since_previous_report) AS "Longest gap (days)"
    """).df()
    mo.vstack([mo.md("### Quarterly outflow coverage"), mo.ui.table(outflow_summary, selection=None),
               mo.md("### Reporting gaps"), mo.ui.table(gap_summary, selection=None),])
    return gap_summary, outflow_summary


@app.cell
def _(connection, fund_quarterly_outflows):
    next_quarter_outflows = connection.sql("""
        WITH next_reports AS (
            SELECT *,
                lead(REPORT_DATE) OVER series_history AS next_report_date,
                lead(net_outflow_rate) OVER series_history AS next_net_outflow_rate
            FROM fund_quarterly_outflows
            WINDOW series_history AS (PARTITION BY SERIES_ID ORDER BY REPORT_DATE)
        ), report_gaps AS (
            SELECT *, date_diff('day', REPORT_DATE, next_report_date) AS days_until_next_report
            FROM next_reports
        )
        SELECT *,
            coalesce(days_until_next_report BETWEEN 60 AND 120, false)
                AS has_consecutive_next_quarter,
            FILING_DATE >= next_report_date AS filing_on_or_after_next_report
        FROM report_gaps
    """)
    next_quarter_outflows.create_view("fund_next_quarter_outflows", replace=True)
    return (next_quarter_outflows,)


@app.cell
def _(mo, next_quarter_outflows):
    next_quarter_summary = next_quarter_outflows.aggregate("""
        count(*) AS "Records",
        count(*) FILTER (WHERE next_report_date IS NULL) AS "No next report",
        count(*) FILTER (WHERE next_report_date IS NOT NULL AND NOT has_consecutive_next_quarter)
            AS "Next report outside 60–120 days",
        count(*) FILTER (WHERE has_consecutive_next_quarter AND next_net_outflow_rate IS NULL)
            AS "Consecutive next report with missing rate",
        count(*) FILTER (WHERE filing_on_or_after_next_report) AS "Filed on or after next report",
        count(*) FILTER (WHERE has_consecutive_next_quarter AND next_net_outflow_rate IS NOT NULL
            AND FILING_DATE < next_report_date) AS "Eligible outcomes"
    """).df()
    mo.vstack([
        mo.md("""
        ### Next-quarter outcomes
        Eligibility requires a next report 60 to 120 days later, an available next outflow rate,
        and a current filing date before the next report date."""),
        mo.ui.table(next_quarter_summary, selection=None),])
    return (next_quarter_summary,)


if __name__ == "__main__":
    app.run()
