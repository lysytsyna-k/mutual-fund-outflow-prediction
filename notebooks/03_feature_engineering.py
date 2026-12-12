"""
This notebook uses the candidate mutual fund filings from Notebook 02.
1. Calculates investor outflows from each fund series' reporting history.
2. Identifies the next-quarter outflow for each filing and flags eligible outcomes.
3. Proposes chronological splits for training, validation, and testing.
4. Defines a binary target for large next-quarter outflows based on the 90th percentile of the training split.
5. Constructs candidate predictors from available N-PORT financial variables, covering fund characteristics,
investor flows, historical trends, and volatility. Excludes identifiers and information unavailable at prediction time.

To export only the report's split summary from the saved modeling dataset:
python notebooks/03_feature_engineering.py --export-split-summary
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
    return Path, candidate_filings, connection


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


@app.function
def build_quarterly_outflows(connection):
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
    return connection.table("fund_quarterly_outflows")


@app.cell
def _(build_quarterly_outflows, candidate_filings, connection):
    candidate_filings.create_view("candidate_mutual_fund_filings", replace=True)
    fund_quarterly_outflows = build_quarterly_outflows(connection)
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


@app.function
def build_next_quarter_outcomes(connection, fund_quarterly_outflows):
    next_quarter_outflows = connection.sql("""
        WITH next_reports AS (
            SELECT *,
                lead(REPORT_DATE) OVER series_history AS next_report_date,
                lead(FILING_DATE) OVER series_history AS next_filing_date,
                lead(net_outflow_rate) OVER series_history AS next_net_outflow_rate,
                max(FILING_DATE) FILTER (WHERE ends_with(SUB_TYPE, '/A'))
                    OVER (series_history ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
                    AS latest_prior_amended_filing_date
            FROM fund_quarterly_outflows
            WINDOW series_history AS (PARTITION BY SERIES_ID ORDER BY REPORT_DATE)
        ), report_gaps AS (
            SELECT *, date_diff('day', REPORT_DATE, next_report_date) AS days_until_next_report
            FROM next_reports
        )
        SELECT *,
            coalesce(days_until_next_report BETWEEN 60 AND 120, false)
                AS has_consecutive_next_quarter,
            FILING_DATE >= next_report_date AS filing_on_or_after_next_report,
            has_consecutive_next_quarter AND next_net_outflow_rate IS NOT NULL
                AND FILING_DATE < next_report_date AS is_eligible_outcome
        FROM report_gaps
    """)
    next_quarter_outflows.create_view("fund_next_quarter_outflows", replace=True)
    return next_quarter_outflows


@app.cell
def _(build_next_quarter_outcomes, connection, fund_quarterly_outflows):
    next_quarter_outflows = build_next_quarter_outcomes(connection, fund_quarterly_outflows)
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
        count(*) FILTER (WHERE is_eligible_outcome) AS "Eligible outcomes"
    """).df()
    mo.vstack([
        mo.md("""
        ### Next-quarter outcomes
        Eligibility requires a next report 60 to 120 days later, an available next outflow rate,
        and a current filing date before the next report date."""),
        mo.ui.table(next_quarter_summary, selection=None),])
    return (next_quarter_summary,)


@app.function
def filter_eligible_outcomes(next_quarter_outflows):
    return next_quarter_outflows.filter("is_eligible_outcome")


@app.cell
def _(filter_eligible_outcomes, mo, next_quarter_outflows):
    eligible_outcomes = filter_eligible_outcomes(next_quarter_outflows)
    eligible_outcomes_by_year = (
        eligible_outcomes.aggregate("""
            year(FILING_DATE) AS "Prediction year",
            year(next_report_date) AS "Next-report year",
            count(*) AS "Eligible outcomes"
        """).order('"Prediction year", "Next-report year"').df())
    mo.vstack([mo.md("### Eligible outcomes by prediction year and next-report year"),
               mo.ui.table(eligible_outcomes_by_year, selection=None),])
    return (eligible_outcomes,)


@app.function
def build_split_candidates(connection, eligible_outcomes):
    eligible_outcomes.create_view("eligible_next_quarter_outcomes", replace=True)
    split_candidates = connection.sql("""
        WITH periods AS (
            SELECT * FROM (VALUES
                ('Train', DATE '2023-01-01', DATE '2025-01-01'),
                ('Validation', DATE '2025-01-01', DATE '2025-07-01'),
                ('Test', DATE '2025-07-01', DATE '2026-01-01')
            ) AS periods(split, period_start, period_end)
        )
        SELECT outcomes.*, FILING_DATE AS prediction_date,
            split, period_start, period_end,
            split <> 'Test' AND (next_filing_date IS NULL OR next_filing_date >= period_end)
                AS excluded_by_cutoff,
            coalesce(latest_prior_amended_filing_date > FILING_DATE, false)
                AS has_later_historical_amendment
        FROM eligible_next_quarter_outcomes AS outcomes
        JOIN periods ON FILING_DATE >= period_start AND FILING_DATE < period_end
    """)
    return split_candidates


@app.function
def summarize_split_candidates(split_candidates):
    return (
        split_candidates.aggregate("""
            split AS "Split",
            concat(period_start, ' to ', period_end - 1) AS "Prediction date range",
            count(*) AS "Original eligible observations",
            count(*) FILTER (WHERE excluded_by_cutoff) AS "Excluded by cutoff",
            count(*) FILTER (WHERE NOT excluded_by_cutoff) AS "Final retained observations"
        """, group_expr="split, period_start, period_end")
        .order('"Prediction date range"')
        .df()
    )


@app.cell
def _(build_split_candidates, connection, eligible_outcomes, mo, summarize_split_candidates):
    split_candidates = build_split_candidates(connection, eligible_outcomes)
    chronological_outcomes = split_candidates.filter("NOT excluded_by_cutoff")
    split_summary = summarize_split_candidates(split_candidates)
    retained_counts = split_summary["Final retained observations"]
    retained_percentages = 100 * retained_counts / retained_counts.sum()
    split_summary["Percentage of total retained"] = retained_percentages.round(1)
    train_pct, validation_pct, test_pct = retained_percentages
    mo.vstack([mo.md(f"""### Chronological splits
    The split is {train_pct:.1f}/{validation_pct:.1f}/{test_pct:.1f}.
    """), mo.ui.table(split_summary, selection=None),])
    return chronological_outcomes, split_summary


@app.cell
def _(chronological_outcomes, connection, mo):
    training_outflow_threshold = (chronological_outcomes.filter("split = 'Train'")
                                  .aggregate("quantile_cont(next_net_outflow_rate, 0.90)")
                                  .fetchall()[0][0])
    chronological_outcomes.create_view("retained_next_quarter_outcomes", replace=True)
    labeled_outcomes = connection.sql("""
        SELECT *,
            CASE WHEN next_net_outflow_rate >= ? THEN 1 ELSE 0 END
                AS large_outflow_next_quarter
        FROM retained_next_quarter_outcomes
    """, params=[training_outflow_threshold])

    target_summary = (
        labeled_outcomes.aggregate("""
            split AS "Split",
            count(*) AS "Observations",
            count(*) FILTER (WHERE large_outflow_next_quarter = 1) AS "Positive examples",
            count(*) FILTER (WHERE large_outflow_next_quarter = 0) AS "Negative examples",
            round(100 * avg(large_outflow_next_quarter), 2) AS "Positive examples (%)"
        """, group_expr="split")
        .order("CASE split WHEN 'Train' THEN 1 WHEN 'Validation' THEN 2 ELSE 3 END")
        .df()
    )
    mo.vstack([mo.md(f"""### Large next-quarter outflow target
    The retained training rows give a 90th-percentile outflow rate of
    **{training_outflow_threshold:.2%}**. In every split, an outcome at or above
    that threshold receives a label of 1. All other outcomes receive 0."""),
    mo.ui.table(target_summary, selection=None),])
    return labeled_outcomes, target_summary, training_outflow_threshold


@app.cell
def _(connection, fund_quarterly_outflows):
    predictor_history = connection.sql("""
        WITH reports AS (
            SELECT *, row_number() OVER series_history AS report_number,
                lag(FILING_DATE) OVER series_history AS previous_filing_date,
                lead(days_since_previous_report) OVER series_history AS gap_to_following_report
            FROM fund_quarterly_outflows
            WINDOW series_history AS (PARTITION BY SERIES_ID ORDER BY REPORT_DATE)
        ), history AS (
            SELECT current.SERIES_ID, current.REPORT_DATE,
                current.report_number - past.report_number AS quarters_back,
                past.FILING_DATE <= current.FILING_DATE AS filing_available,
                past.days_since_previous_report BETWEEN 60 AND 120
                    AND past.previous_filing_date <= current.FILING_DATE
                    AND past.previous_net_assets > 0 AS can_normalize,
                past.gap_to_following_report, past.previous_net_assets,
                past.NET_ASSETS, past.net_outflow, past.net_outflow_rate,
                past.quarterly_sales, past.quarterly_redemptions, past.quarterly_reinvestments
            FROM reports AS current
            JOIN reports AS past ON current.SERIES_ID = past.SERIES_ID
                AND past.report_number <= current.report_number
        ), available_history AS (
            SELECT *,
                CASE
                    WHEN quarters_back > 0 AND gap_to_following_report NOT BETWEEN 60 AND 120
                        THEN 'gap'
                    WHEN filing_available IS DISTINCT FROM true OR net_outflow IS NULL
                        THEN 'unknown'
                    WHEN net_outflow <= 0 THEN 'nonpositive'
                END AS streak_stop,
                CASE WHEN filing_available AND can_normalize THEN net_outflow_rate END AS outflow_rate,
                CASE WHEN filing_available AND can_normalize THEN quarterly_sales / previous_net_assets END
                    AS sales_rate,
                CASE WHEN filing_available AND can_normalize THEN quarterly_redemptions / previous_net_assets END
                    AS redemption_rate,
                CASE WHEN filing_available AND can_normalize THEN quarterly_reinvestments / previous_net_assets END
                    AS reinvestment_rate
            FROM history
        ), history_summary AS (
            SELECT SERIES_ID, REPORT_DATE,
                count(*) FILTER (WHERE filing_available) AS available_report_count,
                bool_or(NOT coalesce(filing_available, false)) AS has_unavailable_history,
                CASE WHEN arg_min(streak_stop, quarters_back) IS DISTINCT FROM 'unknown' THEN
                    coalesce(min(quarters_back) FILTER (WHERE streak_stop IS NOT NULL), count(*))
                END AS observed_outflow_streak,
                max(CASE WHEN can_normalize AND NET_ASSETS >= 0
                    THEN NET_ASSETS / previous_net_assets - 1 END)
                    FILTER (WHERE quarters_back = 0) AS asset_growth_rate,
                max(outflow_rate) FILTER (WHERE quarters_back = 0) AS current_outflow_rate,
                max(outflow_rate) FILTER (WHERE quarters_back = 1
                    AND gap_to_following_report BETWEEN 60 AND 120) AS prior_outflow_rate,
                max(outflow_rate) FILTER (WHERE quarters_back = 2) AS two_quarters_back_outflow_rate,
                max(sales_rate) FILTER (WHERE quarters_back = 0) AS current_sales_rate,
                max(sales_rate) FILTER (WHERE quarters_back = 1
                    AND gap_to_following_report BETWEEN 60 AND 120) AS prior_sales_rate,
                max(redemption_rate) FILTER (WHERE quarters_back = 0) AS current_redemption_rate,
                max(redemption_rate) FILTER (WHERE quarters_back = 1
                    AND gap_to_following_report BETWEEN 60 AND 120) AS prior_redemption_rate,
                max(reinvestment_rate) FILTER (WHERE quarters_back = 0) AS current_reinvestment_rate
            FROM available_history
            GROUP BY SERIES_ID, REPORT_DATE
        )
        SELECT SERIES_ID, REPORT_DATE, has_unavailable_history, available_report_count,
            observed_outflow_streak, asset_growth_rate,
            current_sales_rate, current_redemption_rate, current_reinvestment_rate,
            current_outflow_rate, prior_outflow_rate,
            (current_outflow_rate + prior_outflow_rate) / 2 AS mean_outflow_rate_2q,
            (current_outflow_rate + prior_outflow_rate + two_quarters_back_outflow_rate) / 3
                AS mean_outflow_rate_3q,
            CASE WHEN current_outflow_rate IS NOT NULL AND prior_outflow_rate IS NOT NULL
                AND two_quarters_back_outflow_rate IS NOT NULL THEN
                list_stddev_samp([current_outflow_rate, prior_outflow_rate, two_quarters_back_outflow_rate])
            END AS outflow_rate_volatility_3q,
            current_outflow_rate - prior_outflow_rate AS outflow_rate_change,
            current_sales_rate - prior_sales_rate AS sales_rate_change,
            current_redemption_rate - prior_redemption_rate AS redemption_rate_change
        FROM history_summary
    """)
    return (predictor_history,)


@app.cell
def _(connection, labeled_outcomes, predictor_history):
    predictor_history.create_view("fund_predictor_history", replace=True)
    labeled_outcomes.create_view("labeled_next_quarter_outcomes", replace=True)
    candidate_features = connection.sql("""
        SELECT outcomes.*, CASE WHEN NET_ASSETS > 0 THEN ln(NET_ASSETS) END AS log_net_assets,
            history.* EXCLUDE (SERIES_ID, REPORT_DATE)
        FROM labeled_next_quarter_outcomes AS outcomes
        LEFT JOIN fund_predictor_history AS history USING (SERIES_ID, REPORT_DATE)
    """)
    candidate_features.create_view("fund_outflow_candidate_features", replace=True)
    return (candidate_features,)


@app.cell
def _(candidate_features, connection, mo):
    feature_groups = {"Fund size": ["NET_ASSETS", "log_net_assets", "asset_growth_rate"],
                      "Investor activity": ["quarterly_sales", "quarterly_redemptions", "quarterly_reinvestments",
                                            "current_sales_rate", "current_redemption_rate", "current_reinvestment_rate",],
                      "Recent outflows": ["net_outflow", "current_outflow_rate", "prior_outflow_rate"],
                      "Historical behavior and volatility": ["mean_outflow_rate_2q", "mean_outflow_rate_3q", "outflow_rate_volatility_3q",],
                      "Trends": ["outflow_rate_change", "redemption_rate_change", "sales_rate_change"],
                      "Persistence": ["observed_outflow_streak"],
                      "Seasonality and history": ["reporting_quarter", "available_report_count"],}
    _features = [feature for features in feature_groups.values() for feature in features]
    _missing_rates = candidate_features.aggregate(", ".join(f"round(100.0 * (count(*) - count({feature})) / count(*), 2)"
                                                            for feature in _features)).fetchall()[0]
    _missing_by_feature = dict(zip(_features, _missing_rates))
    feature_summary = [{"Financial meaning": group, "Feature": feature, "Missing (%)": _missing_by_feature[feature]}
                       for group, features in feature_groups.items() for feature in features]
    _differences = connection.sql("""
        WITH original AS (
            SELECT SERIES_ID, REPORT_DATE, split, large_outflow_next_quarter
            FROM labeled_next_quarter_outcomes), with_features AS (
            SELECT SERIES_ID, REPORT_DATE, split, large_outflow_next_quarter
            FROM fund_outflow_candidate_features)
        (SELECT * FROM original EXCEPT ALL SELECT * FROM with_features)
        UNION ALL
        (SELECT * FROM with_features EXCEPT ALL SELECT * FROM original)
    """).limit(1).fetchall()
    if _differences:
        raise ValueError("Candidate features changed observations, split assignments, or target labels.")

    mo.vstack([mo.md(f"""### Candidate predictors"""), mo.ui.table(feature_summary, selection=None),])
    return feature_groups, feature_summary


@app.cell
def _(Path, connection, feature_groups, mo):
    from tempfile import TemporaryDirectory

    modeling_dataset_path = (Path(__file__).resolve().parents[1] / "data" / "processed" / "modeling_dataset.parquet")
    modeling_dataset_path.parent.mkdir(parents=True, exist_ok=True)
    _feature_names = {name for names in feature_groups.values() for name in names}
    _source = connection.table("fund_outflow_candidate_features")
    _expected_counts = dict(_source.aggregate(
        "split, count(*)", group_expr="split"
    ).order("CASE split WHEN 'Train' THEN 1 WHEN 'Validation' THEN 2 ELSE 3 END, split").fetchall())

    with TemporaryDirectory(dir=modeling_dataset_path.parent) as _temporary_directory:
        _temporary_path = Path(_temporary_directory) / modeling_dataset_path.name
        connection.execute("COPY (SELECT * FROM fund_outflow_candidate_features) TO ? (FORMAT PARQUET)",
                           [str(_temporary_path)],)
        _export = connection.read_parquet(str(_temporary_path))
        _missing_features = _feature_names.difference(_export.columns)
        if _missing_features:
            raise ValueError(f"Modeling dataset export is missing candidate features: {sorted(_missing_features)}")
        if _export.columns != _source.columns or _export.types != _source.types:
            raise ValueError("Modeling dataset export does not match the source schema.")

        _split_counts = dict(_export.aggregate("split, count(*)", group_expr="split").fetchall())
        _row_count, _unique_keys = _export.aggregate("count(*), count(DISTINCT (SERIES_ID, REPORT_DATE))").fetchall()[0]
        if _split_counts != _expected_counts or _row_count != sum(_expected_counts.values()):
            raise ValueError(f"Unexpected modeling dataset split counts: {_split_counts}")
        if _row_count != _unique_keys:
            raise ValueError("Modeling dataset export contains duplicate series and report dates.")

        _differences = connection.execute("""
            WITH exported AS (SELECT * FROM read_parquet(?))
            (SELECT * FROM fund_outflow_candidate_features EXCEPT ALL SELECT * FROM exported)
            UNION ALL
            (SELECT * FROM exported EXCEPT ALL SELECT * FROM fund_outflow_candidate_features)
            LIMIT 1
        """, [str(_temporary_path)]).fetchall()
        if _differences:
            raise ValueError("Modeling dataset export differs from the source view.")
        _temporary_path.replace(modeling_dataset_path)

    return (modeling_dataset_path,)


@app.function
def export_dataset_splits():
    """Export split summaries and the training target threshold from the saved dataset."""
    from pathlib import Path

    import duckdb
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    dataset = root / "data" / "processed" / "modeling_dataset.parquet"
    output = root / "results" / "data_summary" / "dataset_splits.csv"
    target = "large_outflow_next_quarter"
    records = pd.read_parquet(dataset, columns=["split", "FILING_DATE", target])
    summary = records.groupby("split").agg(
        filing_start=("FILING_DATE", "min"), filing_end=("FILING_DATE", "max"),
        observations=(target, "size"), positive_count=(target, "sum"),
    ).loc[["Train", "Validation", "Test"]]
    with duckdb.connect(":memory:") as connection:
        threshold = (connection.read_parquet(str(dataset)).filter("split = 'Train'")
                     .aggregate("quantile_cont(next_net_outflow_rate, 0.90)").fetchall()[0][0])
    summary.loc["Train", "training_outflow_threshold"] = threshold
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, lineterminator="\n")
    return output


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--export-split-summary"]:
        print(f"Wrote {export_dataset_splits()}")
    else:
        app.run()
