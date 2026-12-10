// CS6220 Data Mining — final project report
// Compile from the repository root:
// typst compile reports/mutual_fund_outflow_report.typ

#import "@preview/charged-ieee:0.1.4": ieee

#import "@preview/cetz:0.5.2"
#import "@preview/cetz-plot:0.1.4": plot, chart

#let report-palette = (
  blue: rgb("#0072B2"),
  red: rgb("#D55E00"),
  teal: rgb("#009E73"),
  gold: rgb("#E69F00"),
  slate-gray: rgb("#64748B"),
  light-gray: rgb("#B8BEC6"),
  purple: rgb("#8B5AA5"),
)

#let model-colors = (
  logistic-regression: report-palette.blue,
  decision-tree: report-palette.red,
  random-forest: report-palette.teal,
  historical-outflow: report-palette.slate-gray,
  dummy: report-palette.light-gray,
)

#set page(numbering: "1")

#show: ieee.with(
  title: [Predicting Mutual Fund Investor Outflows Using Data Mining],
  authors: (
    (
      name: "Kateryna Lysytsyna and Maximillian Kildon",
      department: [CS6220 Data Mining, Northeastern University],
    ),
  ),
  bibliography: none,
)

#set document(author: (
  "Kateryna Lysytsyna",
  "Maximillian Kildon",
))

= Team Members and Github Link

The team members are Kateryna Lysytsyna and Maximillian Kildon.

GitHub Repository:
#link("https://github.com/lysytsyna-k/mutual-fund-outflow-prediction")
[mutual-fund-outflow-prediction]

= Project Overview

Mutual funds pool investors' money and invest it in portfolios
of financial assets. Investors can buy or redeem fund shares,
producing inflows and outflows that fund managers must manage.
These amounts can be substantial. U.S. equity mutual funds
experienced approximately \$655 billion in net outflows during
2024, according to the Investment Company Institute @ici2025.
Although redemptions are a routine part of fund operations,
unusually large outflows can create liquidity pressure and force
changes in a fund's portfolio. Coval and Stafford @coval2007
showed that funds experiencing extreme capital flows may adjust
their holdings in ways that create price pressure. More recently,
Fausch et al. @fausch2025 investigated machine learning methods
for predicting future mutual fund flows. Our project addresses
a different task: determining whether historical mutual fund
characteristics and investor flows reported in publicly available
SEC filings can help predict unusually large net outflows in a
subsequent quarter.

#{
  let data = csv("../results/analysis/final_evaluation_metrics.csv")
  let header = data.first()
  let col(name) = header.position(field => field == name)
  let rf-test-ap = float(data.slice(1).find(row =>
    row.at(col("model")) == "random_forest" and row.at(col("split")) == "test"
  ).at(col("Average Precision")))
  let historical-test-ap = float(data.slice(1).find(row =>
    row.at(col("model")) == "historical_outflow" and row.at(col("split")) == "test"
  ).at(col("Average Precision")))
  let rf-relative-improvement = (rf-test-ap - historical-test-ap) / historical-test-ap * 100

  let variance-data = csv("../results/analysis/bias_variance_summary.csv")
  let variance-header = variance-data.first()
  let variance-col(name) = variance-header.position(field => field == name)
  let variance-rows = variance-data.slice(1)
  let decision-tree-variance = float(variance-rows.find(row =>
    row.at(variance-col("model")) == "decision_tree"
  ).at(variance-col("prediction_variance")))
  let random-forest-variance = float(variance-rows.find(row =>
    row.at(variance-col("model")) == "random_forest"
  ).at(variance-col("prediction_variance")))
  let rf-variance-reduction = (decision-tree-variance - random-forest-variance) / decision-tree-variance * 100

  let format-decimals(value, digits) = {
    let parts = str(calc.round(value, digits: digits)).split(".")
    let fraction = parts.at(1, default: "")
    parts.first() + "." + fraction + "0" * (digits - fraction.len())
  }

  [
    We trained three models: Logistic Regression, Decision Tree, and Random Forest, and compared their performance against two baselines. Random Forest achieved the highest average precision on both the validation and test sets. Its average precision on the test set was #format-decimals(rf-test-ap, 3), which was #calc.round(rf-relative-improvement, digits: 0)% higher than that of the historical outflow baseline. However, all three trained models missed more than half of the actual large-outflow events on the test set at their selected classification thresholds.
  ]

  parbreak()

  [
    We also examined how model complexity affects performance and which features are most useful for prediction. Increasing tree depth beyond the selected values in both tree-based models improved training performance but did not improve mean cross-validation average precision. Random Forest also had #format-decimals(rf-variance-reduction, 1)% lower prediction variance than Decision Tree in our bootstrap analysis. Among the most important predictors were recent redemptions and past outflow rates.
  ]
}

= Input Data

#let input-stats = csv("dataset_summary.csv").slice(1).to-dict()
#let input-splits = csv("dataset_splits.csv", row-type: dictionary)
#let input-observations = input-splits.map(row => int(row.observations)).sum()
#let input-outcomes = int(input-stats.at("eligible_outcome_count"))
#let input-boundary-exclusions = input-outcomes - input-observations
#let input-count(count) = {
  let digits = str(count)
  range(digits.len()).map(index => {
    if index > 0 and calc.rem(digits.len() - index, 3) == 0 { "," }
    digits.at(index)
  }).join()
}

== Data Sources

We use publicly available Form N-PORT data published by the U.S. Securities and Exchange Commission (SEC) @sec_nport, downloaded in Parquet format from a community-maintained Hugging Face mirror @hf_nport. N-PORT contains reports for registered investment funds, including mutual funds and exchange-traded funds (ETFs).
We use two N-PORT tables:

- `FUND_REPORTED_INFO`: financial values such as net assets, sales, redemptions, and reinvestments, as well as fund identifiers.
- `SUBMISSION`: filing metadata, including accession numbers, report dates, filing dates, and submission types.

We join these tables using `ACCESSION_NUMBER`, which identifies an SEC submission. The downloaded data covers 2023–2025 and contains #input-count(input-stats.at("raw_record_count")) records in each table across #input-count(input-stats.at("partition_count")) quarterly partitions.
We also use SEC Form N-CEN filings @sec_ncen from 2025 to identify traditional mutual funds. The extracted classification dataset contains #input-count(input-stats.at("ncen_record_count")) records covering #input-count(input-stats.at("ncen_series_count")) distinct fund series. We link this information to N-PORT using `SERIES_ID`.
@tab:sample-records shows examples of N-PORT records before filtering and feature engineering.

== Data Preparation

We identify individual funds using `SERIES_ID` and group filings by fund and report date. When multiple filings exist for the same report date, we retain the latest usable filing, including amendments. After resolving repeated filings and removing records with invalid identifiers or report dates, #input-count(input-stats.at("finalized_record_count")) observations remain.
We use N-CEN classifications to exclude ETFs, exchange-traded managed funds, other ineligible fund types, and funds with unknown or conflicting classifications. This reduces the dataset to #input-count(input-stats.at("eligible_record_count")) observations across #input-count(input-stats.at("eligible_series_count")) fund series.

Quarterly sales, redemptions, and reinvestments are calculated by summing the three reported monthly values. Monthly redemptions are converted to absolute values before aggregation. Quarterly net outflow is calculated as redemptions minus sales and reinvestments.
To construct the next-quarter outcome, we require the subsequent report to be between 60 and 120 days after the current report, with an available outflow rate. The current filing must also precede the subsequent report date. Historical predictors are restricted to financial information filed on or before the current filing date, including the information used to calculate their denominators.

== Feature Engineering and Modeling Dataset

We construct #input-count(input-stats.at("feature_count")) predictors describing fund characteristics and historical investor behavior. These include fund size and asset growth, quarterly investor activity, current and prior outflow rates, rolling averages, outflow volatility, changes in flow rates, consecutive periods of net outflow, reporting quarter, and available reporting history.
Some features require several consecutive reports and are therefore unavailable for observations with insufficient history. Overall, #(input-stats.at("missing_observation_percentage"))% of observations have at least one missing predictor. The three-quarter rolling mean and volatility features have the highest proportion of missing values, both at #(input-stats.at("maximum_feature_missingness"))%. Observations with missing values are retained and handled during model preprocessing.

Of the #input-count(input-stats.at("eligible_record_count")) potential traditional mutual fund observations, #input-count(input-outcomes) satisfy the next-quarter outcome eligibility requirements. Observations are excluded if a subsequent report is missing, the reporting interval falls outside 60–120 days, the subsequent outflow rate cannot be calculated, or the current filing date is not earlier than the subsequent report date. An additional #input-count(input-boundary-exclusions) observations are removed to ensure outcome availability at the training and validation split boundaries. The final modeling dataset contains #input-count(input-observations) observations across #input-count(input-stats.at("final_series_count")) unique funds (@fig:dataset-construction).

One limitation is that fund eligibility is determined retrospectively using 2025 N-CEN filings. Additionally, selecting the latest filing version can make some historical values unavailable at earlier prediction dates, even when an original filing was available at that time.

#figure(
  cetz.canvas(length: 27pt, {
    import cetz.draw: *

    let stages = (
      ([Original N-PORT records], int(input-stats.at("raw_record_count"))),
      ([Finalized filings], int(input-stats.at("finalized_record_count"))),
      ([Potential traditional mutual fund records], int(input-stats.at("eligible_record_count"))),
      ([Observations with eligible outcomes], input-outcomes),
      ([Final modeling dataset], input-observations),
    )
    let steps = ([Filing selection], [Fund-type filtering], [Outcome eligibility], [Split-boundary restrictions])
    let branch-labels = (Train: [Training], Validation: [Validation], Test: [Test])
    let axis = 0
    let half-height = .33
    let spacing = 1.26
    let edge = .55pt + report-palette.slate-gray.darken(15%)
    let arrow(start, end) = line(start, end, stroke: edge, mark: (end: ">", scale: .65))
    let stage-box(x, y, half-width, label, count, fill) = {
      rect((x - half-width, y - half-height), (x + half-width, y + half-height),
        fill: fill, stroke: edge)
      content((x, y), align(center, text(size: 7.8pt)[#label #linebreak() #strong(input-count(count))]))
    }

    for (index, (label, count)) in stages.enumerate() {
      let y = -index * spacing
      stage-box(axis, y, 2.8, label, count, rgb("#EFF5FB"))
      if index < steps.len() {
        let removed = count - stages.at(index + 1).last()
        arrow((axis, y - half-height), (axis, y - spacing + half-height))
        content((.35, y - spacing / 2), text(size: 7pt)[
          #(steps.at(index)) #linebreak()
          #input-count(removed) removed
        ], anchor: "west")
      }
    }

    let last-bottom = -(stages.len() - 1) * spacing - half-height
    let junction = last-bottom - .25
    let branch-y = junction - .57
    line((axis, last-bottom), (axis, junction), stroke: edge)
    line((-3, junction), (3, junction), stroke: edge)
    for (index, row) in input-splits.enumerate() {
      let x = (index - 1) * 3
      arrow((x, junction), (x, branch-y + half-height))
      stage-box(x, branch-y, 1.25, branch-labels.at(row.split), int(row.observations), white)
    }
  }),
  kind: image,
  caption: [Dataset construction. Observation counts at each stage of data preparation and chronological splitting.],
) <fig:dataset-construction>

#let sample-records = csv("sample_records.csv").slice(1)

#let format-money(value) = {
  let amount = float(value)
  let magnitude = if amount < 0 { -amount } else { amount }
  if amount == 0 {
    [\$0.00M]
  } else {
    let scale = if magnitude >= 1e9 { 1e9 } else { 1e6 }
    let suffix = if magnitude >= 1e9 { "B" } else { "M" }
    [\$#calc.round(amount / scale, digits: 2)#suffix]
  }
}

#figure(
  table(
    columns: (3.4fr, 1.2fr, 1.1fr, 1.25fr, 1.45fr, 1.75fr),
    align: (left, center, right, right, right, right),
    inset: (x: 3pt, y: 3pt),
    stroke: none,
    table.hline(),
    table.header(
      text(size: 8.5pt, hyphenate: false)[*Fund / series name*],
      text(size: 8.5pt, hyphenate: false)[*Report date*],
      text(size: 8.5pt, hyphenate: false)[*Net assets*],
      text(size: 8.5pt, hyphenate: false)[*Sales*],
      text(size: 8.5pt, hyphenate: false)[*Redemptions*],
      text(size: 8.5pt, hyphenate: false)[*Reinvestments*],
    ),
    table.hline(stroke: 0.5pt),
    ..sample-records.map(row => (
      text(size: 8.5pt, hyphenate: false)[#row.at(0)],
      text(size: 8.5pt)[#row.at(1)],
      text(size: 8.5pt)[#format-money(row.at(2))],
      text(size: 8.5pt)[#format-money(row.at(3))],
      text(size: 8.5pt)[#format-money(row.at(4))],
      text(size: 8.5pt)[#format-money(row.at(5))],
    )).flatten(),
    table.hline(),
  ),
  caption: [
    Sample N-PORT records before filtering. Monetary values are shown in millions or billions of U.S. dollars.
  ],
  placement: auto,
  scope: "parent",
) <tab:sample-records>

= Problem

The task is binary classification: for each eligible fund, we use historical
information available at the prediction date to estimate whether the next
reporting quarter will have an unusually large net investor outflow.

Let $R_(i,t)$ be total redemptions, $S_(i,t)$ sales,
$I_(i,t)$ reinvestments, and $A_(i,t-1)$ the fund's net assets
in the preceding reporting period, where $i$ identifies a
fund, and $t$ is the current reporting period. We calculate:

$
  "Net outflow rate"_(i,t) =
  (R_(i,t) - S_(i,t) - I_(i,t)) / A_(i,t-1)
$

#let training-threshold = csv("dataset_splits.csv", row-type: dictionary).find(
  row => row.split == "Train",
).training_outflow_threshold

The subsequent quarter's outcome is labeled positive if its net outflow rate is
at or above the 90th percentile calculated from the training period only. This
corresponds to a net outflow rate threshold of approximately
#calc.round(100 * float(training-threshold), digits: 2)%. All other eligible
outcomes are labeled negative. Normalizing by net assets allows us to compare
outflows across funds of different sizes.

= Evidence of Success

== Experimental Design

#{
  // Regenerate split counts and retained ranges with:
  // python notebooks/03_feature_engineering.py --export-split-summary
  let labels = (Train: [Training], Validation: [Validation], Test: [Test])
  let splits = input-splits.map(row => (
    name: labels.at(row.split),
    first: row.filing_start,
    last: row.filing_end,
    observations: int(row.observations),
    positives: int(row.positive_count),
  ))
  let prevalence(split) = int(calc.round(split.positives / split.observations * 1000))
  let format-prevalence(tenths, unit: true) = {
    let whole = calc.floor(tenths / 10)
    [#whole.#(tenths - whole * 10)#(if unit { "%" })]
  }
  let prevalences = splits.map(prevalence)
  let total = (
    name: [Total],
    first: splits.map(split => split.first).sorted().first(),
    last: splits.map(split => split.last).sorted().last(),
    observations: input-observations,
    positives: splits.map(split => split.positives).sum(),
  )
  let format-range(first, last) = {
    let parse-date(value) = {
      let (year, month, day) = value.split("-").map(int)
      datetime(year: year, month: month, day: day)
    }
    let start = parse-date(first)
    let end = parse-date(last)
    let start-format = if start.year() == end.year() { "[month repr:short]" }
      else { "[month repr:short] [year]" }
    box[#(start.display(start-format)) – #(end.display("[month repr:short] [year]"))]
  }
  let format-row(split, tenths) = (
    split.name, format-range(split.first, split.last),
    [#input-count(split.observations)], format-prevalence(tenths, unit: false),
  )
  let folds = csv("/results/tuning/logistic_regression_cv.csv", row-type: dictionary).map(
    row => row.fold,
  ).dedup().sorted()
  let cardinal(count) = ("one", "two", "three", "four").at(count - 1, default: str(count))
  let quarter-name(fold) = {
    let (year, quarter) = fold.split("Q")
    let ordinal = ("first", "second", "third", "fourth").at(int(quarter) - 1)
    [#ordinal quarter of #year]
  }

  [
    We split the dataset chronologically using filing dates rather than report dates, since filing dates indicate when financial information becomes available. The training period covers 2023–2024, validation covers January–June 2025, and testing covers July–December 2025. To prevent future outcomes from entering earlier datasets, we require subsequent filings to be available before the end of the respective training and validation periods. The resulting datasets contain #input-count(splits.at(0).observations), #input-count(splits.at(1).observations), and #input-count(splits.at(2).observations) observations, respectively, with positive class prevalence ranging from #format-prevalence(calc.min(..prevalences)) to #format-prevalence(calc.max(..prevalences)) (@tab:dataset-splits).

    #figure(
      {
        set par(justify: false)
        table(
          columns: (auto, 1fr, auto, auto),
          align: (left, left, right, right),
          inset: (x: 7pt, y: 3pt),
          stroke: none,
          table.hline(),
          table.header([*Dataset*], [*Filing date range*], [*Count*], [*Positive (%)*]),
          table.hline(stroke: .5pt),
          ..splits.zip(prevalences).map(((split, tenths)) => format-row(split, tenths)).flatten(),
          ..format-row(total, prevalence(total)).map(strong),
          table.hline(),
        )
      },
      kind: table,
      numbering: "I",
      caption: [Chronological dataset splits and positive class prevalence.],
    ) <tab:dataset-splits>

    For hyperparameter tuning, we use #cardinal(folds.len()) chronological cross-validation folds within the training dataset, with held-out reporting quarters from the #quarter-name(folds.first()) through the #quarter-name(folds.last()). Each fold uses an expanding training window containing observations from earlier reporting quarters. Both the current and subsequent filings of training observations must precede the earliest filing date in the held-out quarter. The outflow threshold defining the positive class is recalculated using only the training portion of each fold.

    Hyperparameter tuning and classification threshold selection use only the training dataset. The validation dataset is used to evaluate the selected models and conduct additional model diagnostics, while the test dataset is reserved for final evaluation. Since the same fund may appear in multiple periods, our evaluation measures performance on future observations rather than entirely unseen funds.
  ]
}

== Hyperparameter Tuning

We tune Logistic Regression, Decision Tree, and Random Forest
using four chronological cross-validation folds within the
training period. We evaluate 32, 40, and 36 hyperparameter
configurations, respectively, and select the configuration
with the highest mean average precision across the folds.

For Random Forest, we use a two-stage search to reduce
computational cost. We first evaluate 30 randomly selected
configurations using 100 trees. The three best-performing
configurations are then evaluated using 200 and 300 trees,
allowing us to investigate whether increasing the number
of trees improves predictive performance.

Random Forest achieved the highest mean average precision
across the configurations evaluated. Even its lowest-scoring
configuration (0.3153) outperformed the best configurations
of Decision Tree (0.2814) and Logistic Regression (0.2568).
Random Forest also exhibited less variation across the tested
configurations. For Logistic Regression, configurations using
ratio clipping consistently outperformed those without it,
highlighting the importance of preprocessing. Increasing the
number of trees from 100 to 300 improved the best Random
Forest configuration's mean AP from 0.3321 to 0.3331,
indicating diminishing returns from additional trees over
the tested range.

// Calculate mean CV average precision per configuration.
#let mean-cv-ap(path, params) = {
  let data = csv(path)
  let header = data.first()
  let rows = data.slice(1)

  let indices = params.map(p => header.position(c => c == p))
  let ap-index = header.position(c => c == "average_precision")
  let configs = rows.map(r => indices.map(i => r.at(i))).dedup()

  configs.map(config => {
    let matching = rows.filter(r =>
      indices.map(i => r.at(i)) == config
    )
    let scores = matching.map(r => float(r.at(ap-index)))
    scores.sum() / scores.len()
  })
}

// Load and aggregate tuning results.
#let lr-ap = mean-cv-ap(
  "/results/tuning/logistic_regression_cv.csv",
  ("regularization", "c", "clip_ratios", "class_weight"),
)

#let dt-ap = mean-cv-ap(
  "/results/tuning/decision_tree_cv.csv",
  ("max_depth", "min_samples_leaf", "class_weight"),
)

#let rf-ap = mean-cv-ap(
  "/results/tuning/random_forest_cv.csv",
  ("n_estimators", "max_depth", "min_samples_leaf",
   "max_features", "class_weight"),
)

// Calculate quantiles using linear interpolation.
#let quantile(values, q) = {
  let sorted = values.sorted()
  let index = (sorted.len() - 1) * q
  let lower = int(calc.floor(index))
  let upper = int(calc.ceil(index))
  let weight = index - lower

  sorted.at(lower) * (1 - weight) + sorted.at(upper) * weight
}

// Calculate five-number summaries.
#let box-stats(values) = (
  minimum: calc.min(..values),
  q1: quantile(values, 0.25),
  median: quantile(values, 0.5),
  q3: quantile(values, 0.75),
  maximum: calc.max(..values),
)

#let lr-box = box-stats(lr-ap)
#let dt-box = box-stats(dt-ap)
#let rf-box = box-stats(rf-ap)

// Generate box plot figure.
#figure(
  cetz.canvas({
    import cetz.draw: *

    let boxes = (lr-box, dt-box, rf-box)
    let labels = (
      [Logistic\ Regression],
      [Decision\ Tree],
      [Random\ Forest],
    )
    let y(v) = (v - 0.20) / 0.15 * 4
    let box-color = rgb("#6488b8")

    // Gridlines and axes.
    for tick in (0.20, 0.25, 0.30, 0.35) {
      line((0, y(tick)), (5.4, y(tick)),
        stroke: 0.3pt + luma(210))

      content((-0.15, y(tick)),
        text(size: 8pt, str(tick)), anchor: "east")
    }

    line((0, 4), (0, 0), (5.4, 0), stroke: 0.6pt)

    // Box plots.
    for (i, b) in boxes.enumerate() {
      let x = 0.9 + i * 1.8

      line((x, y(b.minimum)), (x, y(b.maximum)))

      for v in (b.minimum, b.maximum) {
        line((x - 0.2, y(v)), (x + 0.2, y(v)))
      }

      rect((x - 0.4, y(b.q1)), (x + 0.4, y(b.q3)),
        fill: box-color.lighten(65%),
        stroke: 0.7pt + box-color)

      line((x - 0.4, y(b.median)),
        (x + 0.4, y(b.median)))

      content((x, -0.2),
        text(size: 8pt, labels.at(i)), anchor: "north")
    }

    content((-0.95, 2),
        text(size: 8pt, [Mean Average Precision]),
  angle: 90deg)
  }),
  caption: [
    Mean cross-validation AP across tested hyperparameter
    configurations. Boxes show interquartile ranges,
    center lines show medians, and whiskers show minima
    and maxima.
  ],
) <fig-tuning>

== Predictive Performance

#let models = (
  ("Dummy", "baselines/dummy_classifier"),
  ("Historical", "baselines/historical_outflow"),
  ("Logistic Reg.", "validation/logistic_regression"),
  ("Decision Tree", "validation/decision_tree"),
  ("Random Forest", "validation/random_forest"),
)

#let rows = models.map(((name, path)) => {
  let scores = csv("/results/" + path + "_validation.csv").at(1)
  (name,) + scores.map(v => str(calc.round(float(v), digits: 3)))
}).flatten()

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto, auto),
    align: (left, center, center, center, center, center),
    inset: 3pt,
    stroke: none,
    table.hline(),
    table.header([*Model*], [*AP*], [*ROC-AUC*], [*Prec.*], [*Recall*], [*F1*]),
    table.hline(),
    ..rows,
    table.hline(),
  ),
  caption: [Model performance on the validation set.],
) <tab-performance>

As shown in @tab-performance, all three trained models
outperformed both baselines across all reported metrics.
Random Forest achieved the highest average precision
(0.342), representing a 61.6% improvement over the
historical outflow baseline. This suggests that incorporating
additional fund characteristics and historical investor
behavior provides predictive value beyond current outflow
rates alone.

Random Forest also achieved the highest recall (43.6%)
while maintaining approximately the same precision as
Decision Tree. However, even the best-performing model
failed to identify more than half of the large-outflow
cases at its selected classification threshold, highlighting
the difficulty of predicting extreme investor withdrawals.

= Evidence of Meaningfulness

== Feature Importance

We use permutation feature importance to examine the
predictors contributing to Random Forest's performance.
Importance is measured as the mean decrease in average
precision across ten random permutations of each feature
on the validation set.

// Load and select the ten most important features.
#let rf-fi = csv("/results/feature_importance/random_forest_feature_importance.csv")
#let rf-fi = rf-fi.slice(1).sorted(key: r => float(r.at(1))).rev().slice(0, 10)

#figure(
  cetz.canvas({
    import cetz.draw: *

    let scale = 60
    let bar-color = rgb("#6488b8")

    // Gridlines and tick labels.
    for tick in (0, 0.02, 0.04, 0.06) {
      let x = tick * scale
      line((x, 0), (x, 5), stroke: 0.3pt + luma(210))
      content((x, -0.15), text(size: 7pt, str(tick)), anchor: "north")
    }

    // Horizontal bars.
    for (i, r) in rf-fi.enumerate() {
      let y = 4.75 - i * 0.5
      let label = r.at(0).replace("_", " ")
      let value = float(r.at(1))

      rect((0, y - 0.16), (value * scale, y + 0.16),
        fill: bar-color, stroke: none)

      content((-0.1, y), text(size: 7pt, label), anchor: "east")
    }

    // Axes and axis title.
    line((0, 5), (0, 0), (4, 0), stroke: 0.6pt)
    content((2, -0.65), text(size: 8pt, [Mean Decrease in AP]))
  }),
  caption: [Ten most important Random Forest predictors
    based on permutation feature importance.],
) <fig-importance>

As shown in @fig-importance, current redemption rate and
current outflow rate are the two most important predictors,
with permutation of either feature reducing average
precision by approximately 0.062. Decision Tree identifies
the same two leading predictors, suggesting that recent
investor behavior is particularly informative when
predicting future outflows. Asset growth, prior outflow
rates, and fund size also contribute to predictive
performance. However, correlations between predictors
may influence their individual importance scores.

== Error Analysis

To better understand the additional predictive value of
Random Forest, we compare its predictions with those of
the historical outflow baseline. Random Forest correctly
identifies 138 large-outflow events missed by the baseline,
while the baseline identifies only 30 events missed by
Random Forest.

#figure(
  table(
    columns: (1fr, auto, auto),
    align: (left, center, center),
    inset: 4pt,
    stroke: none,
    table.hline(),
    table.header(
      [*Median Feature Value*],
      [*RF Only*],
      [*Neither*],
    ),
    table.hline(),
    [Observations], [138], [457],
    [Current outflow rate], [-0.14%], [-1.57%],
    [Current redemption rate], [22.57%], [6.48%],
    [Prior outflow rate], [8.00%], [1.78%],
    [Outflow volatility (3Q)], [11.70%], [3.78%],
    table.hline(),
  ),
  caption: [Characteristics of actual large-outflow events
    missed by the historical baseline, grouped by whether
    Random Forest correctly identified them.],
) <tab-error-comparison>

As shown in @tab-error-comparison, large-outflow events
identified only by Random Forest are associated with
substantially higher current redemption rates, prior
outflow rates, and historical outflow volatility than
events missed by both models. Despite experiencing
median current net inflows, these observations exhibit
other indicators of outflow risk. This suggests that
Random Forest can identify risks that are not apparent
from current net outflow rates alone.

== Individual Record Analysis

To illustrate the error analysis findings, we examine
three actual large-outflow events: observation A, correctly
identified only by Random Forest; observation B, correctly
identified only by the historical baseline; and observation
C, missed by both models. Within each group, we select the
observation closest to the group's median feature values
using standardized Euclidean distance.

#figure(
  table(
    columns: (1fr, auto, auto, auto),
    align: (left, center, center, center),
    inset: 3pt,
    stroke: none,
    table.hline(),
    table.header([*Feature*], [*A*], [*B*], [*C*]),
    table.hline(),
    [Current outflow], [1.73%], [8.25%], [-1.77%],
    [Current redemption], [8.26%], [15.23%], [5.31%],
    [Prior outflow], [7.74%], [0.05%], [2.24%],
    [Outflow volatility], [11.70%], [5.25%], [3.21%],
    table.hline(),
    [*Actual next-quarter outflow*], [8.58%], [8.62%], [7.71%],
    table.hline(),
    [Baseline prediction], [No], [Yes], [No],
    [RF prediction], [Yes], [No], [No],
    table.hline(),
  ),
  caption: [Comparison of three selected large-outflow
    events from the validation set.],
) <tab-individual-records>

As shown in @tab-individual-records, Random Forest
correctly identifies observation A despite its relatively
low current outflow rate. Its substantial prior outflows
and historical outflow volatility illustrate the potential
value of incorporating historical features. However,
observation B demonstrates that Random Forest does not
always improve upon the historical baseline. Neither
model anticipates the large outflow in observation C,
which exhibits relatively limited indications of outflow
risk.

= Conclusions

This project demonstrates the potential of machine learning
to predict unusually large mutual fund outflows using
publicly available SEC filings. All three trained models
outperformed the historical outflow baseline on the
validation set, with Random Forest achieving the strongest
predictive performance. Our analysis suggests that
incorporating redemption activity and historical outflow
characteristics can help identify risks that are not
apparent from current net outflow rates alone. However,
predicting sudden changes in investor behavior remains
challenging. Future work could incorporate fund performance
and broader market conditions as additional predictors
and evaluate model performance over a longer historical
period encompassing different market environments.


= AI Disclosure

*Codex* was used to assist with:
- Grammar and clarity of the written text
- Typst formatting
- Data retrieval.

// TODO: Update this disclosure to accurately reflect all AI assistance used for the final report and project, including ChatGPT.

= References

#bibliography("refs.bib", style: "ieee")

#set page(columns: 1)

= Figures — Draft

#context counter(figure.where(kind: "draft-figure")).update(counter(figure.where(kind: image)).get().first())
#set figure(kind: "draft-figure", supplement: [*Figure*], numbering: number => strong(str(number)))

#let tuning-fields = (
  logistic_regression: ("regularization", "c", "clip_ratios", "class_weight"),
  decision_tree: ("max_depth", "min_samples_leaf", "class_weight"),
  random_forest: ("n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight"),
)

#let tuning-results(model) = {
  let data = csv("/results/tuning/" + model + "_cv.csv")
  let header = data.first()
  let columns = tuning-fields.at(model).map(field => header.position(value => value == field))
  let ap-column = header.position(value => value == "average_precision")
  let rows = data.slice(1)
  let configuration(row) = columns.map(index => row.at(index))
  let configs = rows.map(configuration).dedup()
  configs.map(config => {
    let scores = rows.filter(row => configuration(row) == config)
      .map(row => float(row.at(ap-column)))
    (config: config, ap: scores.sum() / scores.len())
  }).sorted(key: row => row.ap).rev()
}

#figure(
  {
    let lr = tuning-results("logistic_regression")
    let dt = tuning-results("decision_tree")
    let rf = tuning-results("random_forest")
    let lr-best = lr.first()
    let dt-best = dt.first()
    let rf-best = rf.first()
    let lr-l2 = lr.filter(row => row.config.at(0) == "L2" and row.config.at(3) == "balanced")
    let dt-unweighted = dt.filter(row => row.config.at(2) == "None")
    let promoted = rf.filter(row => int(row.config.first()) > 100).map(row => row.config.slice(1)).dedup()
    let rf-promoted = rf.filter(row => row.config.slice(1) in promoted)

    let leaf-styles = (
      (report-palette.slate-gray, "dashed", "o"),
      (report-palette.teal, "dotted", "square"),
      (model-colors.decision-tree, "solid", "triangle"),
      (report-palette.purple, "dash-dotted", 5),
    )
    let selected(point) = plot.add((point,), style: (stroke: none), mark: "diamond",
      mark-size: .25, mark-style: (fill: report-palette.gold, stroke: .45pt + white))
    let panel(title, x-label, ticks, x-range, rows, layers, log-scale: false, y-format: "float") = {
      set text(size: 7pt)
      let ap = rows.map(row => row.ap)
      let span = calc.max(..ap) - calc.min(..ap)
      let padding = span * .09
      let unit = calc.pow(10, calc.floor(calc.log(span / 4)))
      let tick-step = (1, 2, 2.5, 5, 10).find(step => step * unit >= span / 4) * unit
      align(center)[
        #text(size: 8pt, weight: "bold", title)
        #v(2pt)
        #cetz.canvas(length: 8mm, {
          plot.plot(
            size: (4.9, 3.35),
            axis-style: "scientific-auto",
            x-label: x-label, y-label: [Mean CV AP],
            x-mode: if log-scale { "log" } else { "lin" },
            x-min: x-range.first(), x-max: x-range.last(),
            x-tick-step: none,
            x-ticks: ticks.map(value => (value, [#value])),
            y-min: calc.min(..ap) - padding, y-max: calc.max(..ap) + padding,
            y-tick-step: tick-step, y-grid: true, y-decimals: 3, y-format: y-format,
            legend: "south",
            legend-style: (orientation: ltr, stroke: none, fill: none,
              padding: 0, spacing: .12, item: (spacing: .14, preview: (width: .35, height: .25, margin: .07))),
            layers,
          )
        })
      ]
    }

    let c-values = lr-l2.map(row => float(row.config.at(1))).dedup().sorted()
    let lr-layers = (
      ("False", report-palette.slate-gray, "dashed", "square", [Clipping off]),
      ("True", model-colors.logistic-regression, "solid", "o", [Clipping on]),
    ).map(((setting, color, dash, mark, label)) => {
        let coordinates = lr-l2.filter(row => row.config.at(2) == setting)
          .map(row => (float(row.config.at(1)), row.ap)).sorted(key: point => point.first())
        plot.add(coordinates, style: (stroke: (paint: color, thickness: 1.05pt, dash: dash)),
          mark: mark, mark-size: .14, mark-style: (stroke: none, fill: color), label: label)
      }).flatten() + selected((float(lr-best.config.at(1)), lr-best.ap))

    let depths = dt-unweighted.map(row => int(row.config.first())).dedup().sorted()
    let leaves = dt-unweighted.map(row => int(row.config.at(1))).dedup().sorted()
    let dt-layers = plot.add-legend([Minimum leaf size], preview: () => ()) + leaves.enumerate().map(((index, leaf)) => {
      let coordinates = dt-unweighted.filter(row => int(row.config.at(1)) == leaf)
        .map(row => (int(row.config.first()), row.ap)).sorted(key: point => point.first())
      let (color, dash, mark) = leaf-styles.at(index)
      plot.add(coordinates, style: (stroke: (paint: color, thickness: 1.05pt, dash: dash)),
        mark: mark, mark-size: .14, mark-style: (stroke: none, fill: color),
        label: [#leaf])
    }).flatten() + selected((int(dt-best.config.first()), dt-best.ap))

    let tree-counts = rf-promoted.map(row => int(row.config.first())).dedup().sorted()
    let rf-styles = (
      (report-palette.blue, "solid", "o"),
      (report-palette.red, "dashed", "square"),
      (report-palette.teal, "dotted", "triangle"),
    )
    let rf-layers = plot.add-legend([Depth / max_features], preview: () => ())
    rf-layers += promoted.enumerate().map(((index, structure)) => {
      let coordinates = rf-promoted.filter(row => row.config.slice(1) == structure)
        .map(row => (int(row.config.first()), row.ap)).sorted(key: point => point.first())
      let (color, dash, mark) = rf-styles.at(index)
      plot.add(coordinates, style: (stroke: (paint: color, thickness: 1.05pt, dash: dash)),
        mark: mark, mark-size: .14, mark-style: (stroke: none, fill: color),
        label: [#(structure.first()) / #(structure.at(2))])
    }).flatten() + selected((int(rf-best.config.first()), rf-best.ap))
    let three-decimals(value) = {
      let parts = str(calc.round(value, digits: 3)).split(".")
      let fraction = parts.at(1, default: "")
      [#(parts.first() + "." + fraction + "0" * (3 - fraction.len()))]
    }

    [#metadata(int(rf-best.config.first())) <draft-rf-selected-trees>]
    grid(
      columns: (1fr, 1fr, 1fr),
      column-gutter: 4pt,
      align: top,
      panel([(a) Logistic Regression], [Regularization parameter $C$], c-values,
        (c-values.first() / 1.4, c-values.last() * 1.4), lr-l2, lr-layers, log-scale: true),
      panel([(b) Decision Tree], [Maximum depth], depths,
        (depths.first() - .7, depths.last() + .7), dt-unweighted, dt-layers),
      panel([(c) Random Forest], [Number of trees], tree-counts,
        (tree-counts.first() - 12, tree-counts.last() + 12), rf-promoted, rf-layers, y-format: three-decimals),
    )
  },
  caption: [
    *Hyperparameter tuning results.* Mean average precision across four
    chronological cross-validation folds. Clipping improves Logistic Regression
    performance and reduces sensitivity to regularization strength. Decision
    Tree benefits from moderate depth, while the selected Random Forest
    configuration shows diminishing improvements as the number of trees
    increases. Gold diamonds indicate the selected configurations.
  ],
) <fig:draft-tuning-panels>

#figure(
  {
    let data = csv("/results/tuning/random_forest_tree_count_stability.csv")
    let header = data.first()
    let col(name) = header.position(field => field == name)
    let changes = data.slice(1).filter(row => row.at(col("previous_n_estimators")) != "").map(row => (
      fold: row.at(col("fold")),
      seed: int(row.at(col("seed"))),
      transition: (int(row.at(col("previous_n_estimators"))), int(row.at(col("n_estimators")))),
      mean-change: float(row.at(col("mean_abs_probability_change"))),
      p95-change: float(row.at(col("p95_abs_probability_change"))),
    ))
    let transitions = changes.map(row => row.transition).dedup().sorted(key: pair => pair.first())
    let folds = changes.map(row => row.fold).dedup().sorted()
    let seeds = changes.map(row => row.seed).dedup().sorted()
    let seed-styles = (
      (report-palette.blue, "o", "●"),
      (report-palette.red, "square", "■"),
      (report-palette.teal, "triangle", "▲"),
    )

    let stability-panel(title, y-label, field, tolerance, intervals) = {
      set text(size: 7pt)
      let maximum = calc.max(tolerance, ..changes.map(row => row.at(field)))
      let y-ticks = range(intervals + 1).map(index => {
        let value = index * tolerance / intervals
        let digits = str(int(calc.round(1000 * value)))
        (value, [0.#("0" * (3 - digits.len()) + digits)])
      })
      let x-ticks = transitions.enumerate().map(((index, (before, after))) => (index, [#before–#after]))
      align(center)[
        #text(size: 8pt, weight: "bold", title)
        #v(2pt)
        #cetz.canvas(length: 8mm, {
          plot.plot(
            size: (8.1, 3.1),
            axis-style: "scientific-auto",
            x-label: [Tree-count transition], y-label: box(width: 84pt, align(center, y-label)),
            x-min: -.45, x-max: transitions.len() - .55,
            x-tick-step: none, x-ticks: x-ticks,
            y-min: 0, y-max: maximum * 1.10,
            y-tick-step: none, y-ticks: y-ticks, y-grid: true,
            legend: none,
            {
              plot.add(((-.45, tolerance), (transitions.len() - .55, tolerance)),
                style: (stroke: (paint: report-palette.slate-gray, thickness: .85pt, dash: "dashed")))
              for (index, seed) in seeds.enumerate() {
                let (color, mark, _) = seed-styles.at(index)
                let points = changes.filter(row => row.seed == seed).map(row => {
                  let transition = transitions.position(pair => pair == row.transition)
                  let fold = folds.position(name => name == row.fold)
                  // Separate seed groups and offset folds slightly to reveal close points.
                  (transition + (index - (seeds.len() - 1) / 2) * .22
                    + (fold - (folds.len() - 1) / 2) * .042, row.at(field))
                })
                plot.add(points, style: (stroke: none), mark: mark, mark-size: .17,
                  mark-style: (fill: color, stroke: .3pt + white))
              }
            },
          )
        })
      ]
    }

    grid(
      columns: (1fr, 1fr),
      column-gutter: 12pt,
      align: top,
      stability-panel([(a) Mean absolute change], [Mean absolute \ probability change], "mean-change", .005, 5),
      stability-panel([(b) 95th percentile absolute change], [95th percentile \ absolute probability change],
        "p95-change", .020, 4),
    )
    v(3pt)
    align(center, grid(
      columns: (auto, auto, auto),
      column-gutter: 14pt,
      ..seeds.enumerate().map(((index, seed)) => {
        let (color, _, symbol) = seed-styles.at(index)
        text(size: 7pt)[#text(fill: color, symbol) Seed #seed]
      }),
    ))
  },
  caption: [
    *Random Forest prediction stability.* Changes in predicted probabilities
    as the number of trees increases. Each point represents one cross-validation
    fold and random seed. Both probability-change measures remain below the
    predefined tolerances, shown as dashed lines, for the final two transitions,
    supporting the selection of #context { query(<draft-rf-selected-trees>).first().value } trees.
  ],
) <fig:draft-rf-stability>

#figure(
  {
    let data = csv("/results/analysis/final_evaluation_metrics.csv")
    let header = data.first()
    let col(name) = header.position(field => field == name)
    let splits = (("validation", [Validation], rgb("#80B9D9")), ("test", [Test], report-palette.blue))
    let methods = (
      ("random_forest", [Random Forest]),
      ("decision_tree", [Decision Tree]),
      ("logistic_regression", [Logistic Regression]),
      ("historical_outflow", [Historical Outflow]),
      ("dummy_classifier", [Dummy]),
    )
    let scores = methods.map(((model, label)) => (
      label: label,
      ap: splits.map(((split, _, _)) => float(data.slice(1).find(row =>
        row.at(col("model")) == model and row.at(col("split")) == split
      ).at(col("Average Precision")))),
    ))
    let tick-step = .05
    let tick-count = calc.ceil(calc.max(.40, ..scores.map(row => row.ap).flatten()) / tick-step)
    let ap-scale = 13.5 / (tick-count * tick-step)
    let chart-top = scores.len() * .77
    let format-ap(value, digits) = {
      let parts = str(calc.round(value, digits: digits)).split(".")
      let fraction = parts.at(1, default: "")
      parts.first() + "." + fraction + "0" * (digits - fraction.len())
    }

    align(center, stack(
      dir: ttb,
      spacing: 3pt,
      cetz.canvas(length: 8mm, {
        import cetz.draw: *
        for tick in range(tick-count + 1) {
          let value = tick * tick-step
          let x = value * ap-scale
          line((x, 0), (x, chart-top), stroke: .45pt + report-palette.light-gray)
          line((x, 0), (x, -.10), stroke: .55pt + black)
          content((x, -.18), text(size: 7pt, format-ap(value, 2)), anchor: "north")
        }
        for (index, row) in scores.enumerate() {
          let center = chart-top - (index + .5) * .77
          content((-.23, center), text(size: 8pt, row.label), anchor: "east")
          for (split-index, (_, _, color)) in splits.enumerate() {
            let ap = row.ap.at(split-index)
            let y = center + (.5 - split-index) * .29
            rect((0, y - .135), (ap * ap-scale, y + .135),
              fill: color, stroke: none)
            content((ap * ap-scale + .13, y), text(size: 7pt, format-ap(ap, 3)), anchor: "west")
          }
        }
        line((0, chart-top), (0, 0), (tick-count * tick-step * ap-scale, 0), stroke: .6pt + black)
        content((tick-count * tick-step * ap-scale / 2, -.62),
          text(size: 8pt, [Average precision (AP)]), anchor: "north")
      }),
      grid(
        columns: (auto, auto),
        column-gutter: 14pt,
        ..splits.map(((_, label, color)) =>
          text(size: 7pt)[#text(fill: color, "■") #label]),
      ),
    ))
  },
  caption: [
    *Model performance on validation and test sets.* Random Forest achieves the
    highest average precision on both datasets, while Logistic Regression
    performs below the historical outflow baseline on the test set. Lighter
    bars represent validation performance, and darker bars represent test
    performance.
  ],
) <fig:draft-validation-test-ap>

#figure(
  {
    let data = csv("/results/analysis/model_fit_diagnostics.csv")
    let header = data.first()
    let col(name) = header.position(field => field == name)
    let cv = data.slice(1).filter(row => row.at(col("evaluation")) == "chronological_cv")
    let series = (
      ("train_ap", [Training AP], report-palette.blue, "solid", "o", "●"),
      ("held_out_ap", [CV AP], report-palette.red, "dashed", "square", "■"),
    )
    let panels = (
      ("logistic_regression", [(a) Logistic Regression], [Regularization parameter $C$], true),
      ("decision_tree", [(b) Decision Tree], [Maximum depth], false),
      ("random_forest", [(c) Random Forest], [Maximum depth], false),
    ).map(((model, title, x-label, log-scale)) => {
      let rows = cv.filter(row => row.at(col("model")) == model)
      let values = rows.map(row => float(row.at(col("complexity_value")))).dedup().sorted()
      let points = values.map(value => {
        let matching = rows.filter(row => float(row.at(col("complexity_value"))) == value)
        let means = series.map(item => {
          let scores = matching.map(row => float(row.at(col(item.first()))))
          scores.sum() / scores.len()
        })
        (x: value, means: means, selected: matching.any(row => row.at(col("is_selected")) == "True"))
      })
      (title: title, x-label: x-label, log-scale: log-scale, values: values, points: points)
    })

    let ap = panels.map(panel => panel.points.map(point => point.means).flatten()).flatten()
    let tick-step = .05
    let y-min = calc.floor(calc.min(..ap) / tick-step) * tick-step
    let y-max = calc.ceil(calc.max(..ap) / tick-step) * tick-step

    let complexity-panel(panel) = {
      set text(size: 7pt)
      let (first, last) = (panel.values.first(), panel.values.last())
      let padding = (last - first) * .08
      let x-range = if panel.log-scale { (first / 1.4, last * 1.4) } else { (first - padding, last + padding) }
      let selected-points = panel.points.filter(point => point.selected)
        .map(point => (point.x, point.means.last()))
      align(center)[
        #text(size: 8pt, weight: "bold", panel.title)
        #v(2pt)
        #cetz.canvas(length: 8mm, {
          plot.plot(
            size: (4.9, 3.35),
            axis-style: "scientific-auto",
            x-label: panel.x-label, y-label: [Mean AP],
            x-mode: if panel.log-scale { "log" } else { "lin" },
            x-min: x-range.first(), x-max: x-range.last(),
            x-tick-step: none, x-ticks: panel.values.map(value => (value, [#value])),
            y-min: y-min, y-max: y-max, y-tick-step: tick-step, y-grid: true,
            legend: none,
            {
              for (index, (_, _, color, dash, mark, _)) in series.enumerate() {
                let coords = panel.points.map(point => (point.x, point.means.at(index)))
                plot.add(coords, style: (stroke: (paint: color, thickness: 1.05pt, dash: dash)),
                  mark: mark, mark-size: .14, mark-style: (stroke: none, fill: color))
              }
              plot.add(selected-points, style: (stroke: none), mark: "diamond", mark-size: .25,
                mark-style: (fill: report-palette.gold, stroke: .45pt + white))
            },
          )
        })
      ]
    }

    grid(
      columns: (1fr, 1fr, 1fr),
      column-gutter: 4pt,
      align: top,
      ..panels.map(complexity-panel),
    )
    v(3pt)
    align(center, grid(
      columns: (auto, auto),
      column-gutter: 14pt,
      ..series.map(((_, label, color, _, _, symbol)) =>
        text(size: 7pt)[#text(fill: color, symbol) #label]),
    ))
  },
  caption: [
    *Model complexity and generalization.* Mean training and held-out average
    precision across four chronological cross-validation folds. Increasing tree
    depth beyond the selected configurations widens the generalization gap
    without improving mean held-out average precision, while Logistic Regression
    maintains a small gap across both tested regularization strengths. Gold
    diamonds indicate the selected configurations.
  ],
) <fig:draft-complexity-generalization>

#{
  let data = csv("/results/analysis/bias_variance_summary.csv")
  let header = data.first()
  let col(name) = header.position(field => field == name)
  let rows = data.slice(1)
  let repetitions = rows.map(row => int(row.at(col("n_repetitions")))).dedup()
  assert.eq(repetitions.len(), 1)
  let methods = (
    ("logistic_regression", [Logistic Regression]),
    ("decision_tree", [Decision Tree]),
    ("random_forest", [Random Forest]),
  )
  let values = methods.map(((model, label)) => {
    let row = rows.find(row => row.at(col("model")) == model)
    (model: model, label: label,
      bias: float(row.at(col("squared_bias_proxy"))),
      variance: float(row.at(col("prediction_variance"))))
  })
  let tree-variance = values.find(row => row.model == "decision_tree").variance
  let forest-variance = values.find(row => row.model == "random_forest").variance
  let variance-reduction = (tree-variance - forest-variance) / tree-variance * 100
  let bias-color = report-palette.blue
  let variance-color = report-palette.red
  let components = values.map(row => (row.bias, row.variance)).flatten()
  let first-exponent = calc.floor(calc.log(calc.min(..components), base: 10))
  let last-exponent = calc.ceil(calc.log(calc.max(..components), base: 10))
  let chart-width = 13.5
  let chart-top = values.len() * .76
  let x(value) = chart-width * (calc.log(value, base: 10) - first-exponent) / (last-exponent - first-exponent)
  let fixed-decimals(value, digits) = {
    let digits-text = str(int(calc.round(value * calc.pow(10, digits))))
    let padded = "0" * calc.max(0, digits + 1 - digits-text.len()) + digits-text
    let split-at = padded.len() - digits
    padded.slice(0, split-at) + "." + padded.slice(split-at)
  }

  [
    #figure(
      align(center, stack(
        dir: ttb,
        spacing: 3pt,
        cetz.canvas(length: 8mm, {
          import cetz.draw: *
          for exponent in range(first-exponent, last-exponent + 1) {
            let value = calc.pow(10, exponent)
            let position = x(value)
            let label = if exponent < 0 { fixed-decimals(value, -exponent) } else { str(int(value)) }
            line((position, 0), (position, chart-top), stroke: .45pt + report-palette.light-gray)
            line((position, 0), (position, -.10), stroke: .55pt + black)
            content((position, -.18), text(size: 7pt, label), anchor: "north")
          }
          for (index, row) in values.enumerate() {
            let y = chart-top - (index + .5) * .76
            let bias-x = x(row.bias)
            let variance-x = x(row.variance)
            content((-.23, y), text(size: 8pt, row.label), anchor: "east")
            line((variance-x, y), (bias-x, y), stroke: .6pt + report-palette.slate-gray)
            circle((bias-x, y), radius: .10, fill: bias-color, stroke: none)
            rect((variance-x - .09, y - .09), (variance-x + .09, y + .09), fill: variance-color, stroke: none)
            content((bias-x, y + .16), text(size: 7pt, fixed-decimals(row.bias, 6)), anchor: "south")
            content((variance-x, y + .16), text(size: 7pt, fixed-decimals(row.variance, 6)), anchor: "south")
          }
          line((0, chart-top), (0, 0), (chart-width, 0), stroke: .6pt + black)
          content((chart-width / 2, -.62), text(size: 8pt, [Error component (log scale)]), anchor: "north")
        }),
        grid(
          columns: (auto, auto),
          column-gutter: 14pt,
          text(size: 7pt)[#text(fill: bias-color, "●") Squared bias proxy],
          text(size: 7pt)[#text(fill: variance-color, "■") Prediction variance],
        ),
      )),
      caption: [
        *Bias–variance analysis.* Squared bias proxy and prediction variance
        across fund-level bootstrap repetitions, displayed on a common logarithmic
        scale. Random Forest reduces prediction variance by
        #fixed-decimals(variance-reduction, 1)% compared with Decision Tree while
        maintaining a similar squared bias proxy. The squared bias proxy cannot
        distinguish true squared bias from irreducible outcome noise.
        #metadata(repetitions.first()) <draft-bootstrap-repetitions>
      ],
    ) <fig:draft-bias-variance>
  ]
}

#figure(
  {
    let methods = (
      ("logistic_regression", [(a) Logistic Regression], model-colors.logistic-regression),
      ("decision_tree", [(b) Decision Tree], model-colors.decision-tree),
      ("random_forest", [(c) Random Forest], model-colors.random-forest),
    )
    let feature-labels = (
      net_outflow: [Net outflow],
      quarterly_sales: [Quarterly sales],
      quarterly_redemptions: [Quarterly redemptions],
      quarterly_reinvestments: [Quarterly#linebreak()reinvestments],
      outflow_rate_volatility_3q: [3-quarter outflow#linebreak()rate volatility],
      current_outflow_rate: [Current outflow rate],
      current_redemption_rate: [Current#linebreak()redemption rate],
      NET_ASSETS: [Net assets],
      prior_outflow_rate: [Prior outflow rate],
      mean_outflow_rate_3q: [3-quarter mean#linebreak()outflow rate],
      asset_growth_rate: [Asset growth rate],
    )
    let panels = methods.map(((model, title, color)) => {
      let data = csv("/results/feature_importance/" + model + "_feature_importance.csv")
      let header = data.first()
      let col(name) = header.position(field => field == name)
      let features = data.slice(1).map(row => {
        let name = row.at(col("feature"))
        (
          label: feature-labels.at(name, default: [#(name.replace("_", " "))]),
          mean: float(row.at(col("importance_mean"))),
          sd: float(row.at(col("importance_std"))),
        )
      }).sorted(key: feature => -feature.mean).slice(0, 5)
      (title: title, color: color, features: features)
    })
    let features = panels.map(panel => panel.features).flatten()
    let tick-step = .02
    let first-tick = calc.floor(calc.min(0, ..features.map(feature => feature.mean - feature.sd)) / tick-step)
    let last-tick = calc.ceil(calc.max(..features.map(feature => feature.mean + feature.sd)) / tick-step)
    let x-min = first-tick * tick-step
    let x-max = last-tick * tick-step
    let chart-width = 3.8
    let x(value) = chart-width * (value - x-min) / (x-max - x-min)

    let importance-panel(panel) = align(center)[
      #text(size: 8pt, weight: "bold", panel.title)
      #v(2pt)
      #cetz.canvas(length: 8mm, {
        import cetz.draw: *
        let chart-top = panel.features.len() * .67
        for tick in range(first-tick, last-tick + 1) {
          let value = tick * tick-step
          let position = x(value)
          line((position, 0), (position, chart-top), stroke: .45pt + report-palette.light-gray)
          line((position, 0), (position, -.10), stroke: .55pt + black)
          content((position, -.18), text(size: 7pt, str(calc.round(value, digits: 2))), anchor: "north")
        }
        for (index, feature) in panel.features.enumerate() {
          let y = chart-top - (index + .5) * .67
          let low = x(feature.mean - feature.sd)
          let high = x(feature.mean + feature.sd)
          content((-.18, y), box(width: 67pt, align(right, {
            set par(justify: false)
            text(size: 7pt, feature.label)
          })), anchor: "east")
          rect((x(0), y - .20), (x(feature.mean), y + .20), fill: panel.color, stroke: none)
          line((low, y), (high, y), stroke: .7pt + black)
          for end in (low, high) {
            line((end, y - .09), (end, y + .09), stroke: .7pt + black)
          }
        }
        line((x(0), chart-top), (x(0), 0), stroke: .6pt + black)
        line((0, 0), (chart-width, 0), stroke: .6pt + black)
      })
    ]

    grid(
      columns: (1fr, 1fr, 1fr),
      column-gutter: 4pt,
      align: top,
      ..panels.map(importance-panel),
    )
    v(2pt)
    align(center, text(size: 8pt, [Mean decrease in AP]))
  },
  caption: [
    *Permutation feature importance.* Five most important predictors
    for each model based on the mean decrease in validation average precision.
    Recent outflow and redemption behavior are important across all three
    models. Error bars represent one standard deviation across permutation repetitions.
  ],
) <fig:draft-permutation-importance>

#figure(
  {
    let data = csv("/results/analysis/final_evaluation_metrics.csv")
    let header = data.first()
    let col(name) = header.position(field => field == name)
    let test = data.slice(1).filter(row => row.at(col("split")) == "test")
    let methods = (
      ("logistic_regression", [(a) Logistic Regression]),
      ("decision_tree", [(b) Decision Tree]),
      ("random_forest", [(c) Random Forest]),
    )
    let classes = ([Positive], [Negative])
    let cell-size = 1.55
    let shade(rate) = color.mix((white, (1 - rate) * 100%), (report-palette.blue, rate * 100%))
    let format-count(count) = {
      let digits = str(count)
      range(digits.len()).map(index => {
        if index > 0 and calc.rem(digits.len() - index, 3) == 0 { "," }
        digits.at(index)
      }).join()
    }

    let matrix-panel(model, title) = {
      let row = test.find(row => row.at(col("model")) == model)
      let counts = (("tp", "fn"), ("fp", "tn"))
        .map(fields => fields.map(field => int(row.at(col(field)))))
      align(center, stack(
        dir: ttb,
        spacing: 3pt,
        text(size: 8pt, weight: "bold", title),
        cetz.canvas(length: 8mm, {
          import cetz.draw: *
          let matrix-top = 2 * cell-size
          content((cell-size, matrix-top + .76), text(size: 7pt, [Predicted class]))
          content((-1.78, cell-size), text(size: 7pt, [Actual class]), angle: 90deg)
          for (index, label) in classes.enumerate() {
            content(((index + .5) * cell-size, matrix-top + .28), text(size: 7pt, label))
            content((-.13, (1.5 - index) * cell-size), text(size: 7pt, label), anchor: "east")
          }
          for (row-index, actual) in counts.enumerate() {
            for (column-index, count) in actual.enumerate() {
              let rate = count / actual.sum()
              let percentage = int(calc.round(rate * 1000))
              let whole = calc.floor(percentage / 10)
              let tenth = percentage - 10 * whole
              let x = column-index * cell-size
              let y = (1 - row-index) * cell-size
              let ink = if rate >= .78 { white } else { black }
              rect((x, y), (x + cell-size, y + cell-size), fill: shade(rate),
                stroke: .4pt + report-palette.light-gray)
              content((x + cell-size / 2, y + cell-size / 2), align(center)[
                #text(size: 9pt, fill: ink, weight: "bold", format-count(count))
                #linebreak()
                #text(size: 7pt, fill: ink)[#whole.#tenth%]
              ])
            }
          }
        }),
      ))
    }

    grid(
      columns: (1fr, 1fr, 1fr),
      column-gutter: 4pt,
      align: top,
      ..methods.map(((model, title)) => matrix-panel(model, title)),
    )
    v(1pt)
    align(center, cetz.canvas(length: 8mm, {
      import cetz.draw: *
      let width = 5.0
      let steps = 50
      for index in range(steps) {
        rect((index * width / steps, 0), ((index + 1) * width / steps, .20),
          fill: shade((index + .5) / steps), stroke: none)
      }
      rect((0, 0), (width, .20), fill: none, stroke: .45pt + report-palette.light-gray)
      content((0, -.12), text(size: 7pt, [0%]), anchor: "north")
      content((width, -.12), text(size: 7pt, [100%]), anchor: "north")
      content((width / 2, -.12), text(size: 7pt, [Percentage within actual class]), anchor: "north")
    }))
  },
  caption: [
    *Test set confusion matrices.* Observation counts and percentages
    normalized by actual class. Random Forest detects the largest proportion
    of positive cases among the three trained models, at the cost of a higher
    false positive rate.
  ],
) <fig:draft-test-confusion-matrices>

#pagebreak(weak: true)

= Tables — Draft

#figure(
  {
    let methods = (
      ("logistic_regression", [Logistic Regression]),
      ("decision_tree", [Decision Tree]),
      ("random_forest", [Random Forest]),
    )
    let labels = (
      regularization: [Penalty type],
      c: [$C$],
      clip_ratios: [Ratio clipping],
      class_weight: [Class weight],
      n_estimators: [Number of trees],
      max_depth: [Maximum depth],
      min_samples_leaf: [Minimum leaf size],
      max_features: [Maximum features],
    )
    let stability = csv("/results/tuning/random_forest_tree_count_stability.csv")
    let tree-column = stability.first().position(field => field == "n_estimators")
    let stability-max = calc.max(..stability.slice(1).map(row => int(row.at(tree-column))))
    let numeric-fields = ("c", "n_estimators", "max_depth", "min_samples_leaf")
    let display-value(field, value) = {
      if field == "c" { str(float(value)) }
      else if field == "clip_ratios" { if value == "True" { "On" } else { "Off" } }
      else if field == "max_depth" and value == "None" { "Unlimited" }
      else if field == "max_features" and value == "sqrt" { "Square root" }
      else if field == "class_weight" and value == "balanced" { "Balanced" }
      else { value }
    }
    let levels(configs, index, field) = {
      let values = configs.map(config => config.at(index)).dedup()
      if field in numeric-fields {
        let finite = values.filter(value => value != "None").sorted(key: float)
        finite + values.filter(value => value == "None")
      } else {
        values.sorted()
      }
    }

    table(
      columns: (auto, auto, auto, auto),
      align: left,
      inset: (x: 7pt, y: 2.5pt),
      stroke: none,
      table.hline(),
      table.header([*Model*], [*Hyperparameter*], [*Search space*], [*Selected value*]),
      table.hline(stroke: .5pt),
      ..methods.map(((model, title)) => {
        let fields = tuning-fields.at(model)
        let configs = tuning-results(model).map(row => row.config)
        let selected = configs.first()
        let forest = model == "random_forest"
        let candidates = configs
        let tree-counts = ()
        let promoted-count = 0
        if forest {
          tree-counts = levels(configs, 0, "n_estimators")
          candidates = configs.filter(config => config.first() == tree-counts.first())
          promoted-count = configs.filter(config => config.first() != tree-counts.first())
            .map(config => config.slice(1)).dedup().len()
        }
        let strategy = if forest {
          [Two-stage search#linebreak()#candidates.len() structures sampled#linebreak()
           #configs.len() evaluated total]
        } else {
          [Grid search#linebreak()#configs.len() configurations]
        }
        (
          table.cell(rowspan: fields.len(), align: left + horizon)[
            #strong(title)#linebreak()#text(size: 7.5pt, strategy)
          ],
          ..fields.enumerate().map(((index, field)) => {
            let search-space = if field == "n_estimators" {
              [Stage 1 — #tree-counts.first() trees#linebreak()
               Stage 2 — #tree-counts.slice(1).join(", ") trees (#promoted-count promoted)#linebreak()
               Stability check — up to #stability-max trees]
            } else {
              levels(candidates, index, field).map(value => display-value(field, value)).join(", ")
            }
            (labels.at(field), search-space, display-value(field, selected.at(index)))
          }).flatten(),
          table.hline(stroke: .5pt),
        )
      }).flatten(),
    )
  },
  kind: table,
  numbering: "I",
  caption: [
    *Hyperparameter search spaces and selected configurations.* Configurations
    were selected by maximizing mean average precision across chronological
    cross-validation folds.
  ],
) <tab:draft-hyperparameter-search>

#figure(
  {
    let data = csv("/results/analysis/final_evaluation_metrics.csv")
    let header = data.first()
    let col(name) = header.position(field => field == name)
    let rows = data.slice(1)
    let methods = (
      ("dummy_classifier", [Dummy]),
      ("historical_outflow", [Historical Outflow]),
      ("logistic_regression", [Logistic Regression]),
      ("decision_tree", [Decision Tree]),
      ("random_forest", [Random Forest]),
    )
    let splits = (("validation", [Validation]), ("test", [Test]))
    let metrics = (
      ("Average Precision", [Average precision]),
      ("ROC-AUC", [ROC-AUC]),
      ("Precision", [Precision]),
      ("Recall", [Recall]),
      ("F1", [F1-score]),
    )
    let results = methods.map(((model, model-label)) => (
      label: model-label,
      scores: splits.map(((split, _)) => {
        let row = rows.find(row => row.at(col("model")) == model and row.at(col("split")) == split)
        metrics.map(((field, _)) => float(row.at(col(field))))
      }),
    ))
    let best-by-split = splits.enumerate().map(((split-index, _)) =>
      metrics.enumerate().map(((metric-index, _)) =>
        calc.max(..results.map(result => result.scores.at(split-index).at(metric-index)))))
    let format-score(value) = {
      let parts = str(calc.round(value, digits: 4)).split(".")
      let fraction = parts.at(1, default: "")
      parts.first() + "." + fraction + "0" * (4 - fraction.len())
    }

    table(
      columns: (auto, auto, auto, auto, auto, auto, auto),
      align: (left, left, right, right, right, right, right),
      inset: (x: 7pt, y: 2.5pt),
      stroke: none,
      table.hline(),
      table.header([*Model*], [*Dataset*], ..metrics.map(((_, label)) => strong(label))),
      table.hline(stroke: .5pt),
      ..results.map(result => (
        table.cell(rowspan: splits.len(), align: left + horizon, result.label),
        ..splits.enumerate().map(((split-index, (_, label))) => (
          label,
          ..result.scores.at(split-index).enumerate().map(((metric-index, value)) => {
            let formatted = format-score(value)
            if value == best-by-split.at(split-index).at(metric-index) { strong(formatted) }
            else { formatted }
          }),
        )).flatten(),
      )).join((table.hline(stroke: .35pt + report-palette.light-gray),)),
      table.hline(),
    )
  },
  kind: table,
  numbering: "I",
  caption: [
    *Model performance on validation and test sets.* Random Forest achieves the
    highest average precision, ROC-AUC, and F1-score on both datasets.
    Bold values indicate the best
    performance for each metric within each dataset.
  ],
) <tab:draft-validation-test-metrics>

#let illustrative-rate(value) = {
  let parts = str(calc.round(100 * float(value), digits: 2)).split(".")
  let fraction = parts.at(1, default: "")
  parts.first() + "." + fraction + "0" * (2 - fraction.len()) + "%"
}

#figure(
  {
    let data = csv("/results/error_analysis/representative_validation_records.csv")
    let header = data.first()
    let col(name) = header.position(field => field == name)
    let records = data.slice(1).sorted(key: row => row.at(col("case_id")))
    let fields = (
      ("SERIES_ID", [Fund series identifier]),
      ("REPORT_DATE", [Report date]),
      ("current_outflow_rate", [Current outflow rate]),
      ("current_redemption_rate", [Current redemption rate]),
      ("prior_outflow_rate", [Prior outflow rate]),
      ("next_net_outflow_rate", [Actual next-quarter outflow rate]),
      ("logistic_regression_predicted_label", [Logistic Regression prediction]),
      ("decision_tree_predicted_label", [Decision Tree prediction]),
      ("random_forest_predicted_label", [Random Forest prediction]),
    )
    let display(field, row) = {
      let value = row.at(col(field))
      if field.ends-with("_rate") {
        illustrative-rate(value)
      } else if field.ends-with("_predicted_label") {
        if value == row.at(col("actual_label")) { sym.checkmark } else { sym.times }
      } else {
        value
      }
    }

    table(
      columns: (auto, auto, auto, auto, auto),
      align: (left, center, center, center, center),
      inset: (x: 7pt, y: 2.5pt),
      stroke: none,
      table.hline(),
      table.header([], ..records.map(row => strong[Case #row.at(col("case_id"))])),
      table.hline(stroke: .5pt),
      ..fields.map(((field, label)) => {
        let cells = (label, ..records.map(row => display(field, row)))
        if field == "next_net_outflow_rate" { cells.map(strong) } else { cells }
      }).flatten(),
      table.hline(),
    )
  },
  kind: table,
  numbering: "I",
  caption: [
    #let splits = csv("dataset_splits.csv")
    #let threshold-col = splits.first().position(field => field == "training_outflow_threshold")
    #let training = splits.slice(1).find(row => row.first() == "Train")
    *Illustrative validation records with elevated next-quarter outflow.*
    All four records have actual next-quarter outflow rates above the elevated outflow
    threshold of #illustrative-rate(training.at(threshold-col)).
    Checkmarks indicate that the model correctly predicted elevated outflow (true positive),
    while crosses indicate that the model failed to predict elevated outflow (false negative).
  ],
) <tab:draft-illustrative-validation-records>
