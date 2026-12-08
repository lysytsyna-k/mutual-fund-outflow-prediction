// CS6220 Data Mining — final project report
// Compile from the repository root:
// typst compile reports/mutual_fund_outflow_report.typ

#import "@preview/charged-ieee:0.1.4": ieee

#import "@preview/cetz:0.5.2"
#import "@preview/cetz-plot:0.1.4": plot, chart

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

Our results demonstrate that machine learning can improve
the prediction of unusually large mutual fund outflows
beyond simple historical prediction rules. Random Forest
achieved the strongest performance on the validation set,
with an average precision of 0.342, approximately 62%
higher than the historical outflow baseline. All three
trained models outperformed both baselines.

Further analysis revealed that recent redemption activity
and historical outflow behavior are particularly informative
predictors. Random Forest correctly identified 138
large-outflow events missed by the historical baseline,
demonstrating the potential value of incorporating
additional fund characteristics when assessing future
outflow risk.

= Input Data

== Data Sources

We use publicly available Form N-PORT data published by the
U.S. Securities and Exchange Commission (SEC) @sec_nport,
downloaded in Parquet format from a community-maintained
Hugging Face mirror @hf_nport. N-PORT contains reports for
registered investment funds, including mutual funds and
exchange-traded funds (ETFs); therefore, *not every downloaded
record is an eligible mutual fund*.

The initial analysis uses two tables:

- *FUND_REPORTED_INFO*: financial values such as net assets,
  total assets, sales, redemptions, and reinvestments.
- *SUBMISSION*: filing metadata, including accession number
  and filing/report dates.

We link these tables using `ACCESSION_NUMBER`, which identifies
an SEC submission.

Our preliminary download covers 2023-2025 and contains 156,083
records in each of the two tables across twelve quarterly source
partitions. The local Parquet view reports 49 columns for
`FUND_REPORTED_INFO` and 9 for `SUBMISSION`, including the two
source-partition fields `year` and `quarter`; the underlying SEC
tables have 47 and 7 columns respectively. The downloaded
`SUBMISSION` filing-date range is January 3, 2023 through
December 31, 2025. No repeated `ACCESSION_NUMBER` values were
found in this initial downloaded selection.

These numbers describe *filings before cleaning*, not distinct
funds or the final modeling sample.

== Modeling Dataset

We use `SERIES_ID` to identify individual funds and supplement
the N-PORT data with SEC Form N-CEN classification information
to identify traditional mutual funds. After reconciling repeated
and amended filings and filtering by fund type, the resulting
modeling dataset contains 68,485 observations across 7,968
distinct mutual funds.

Each observation contains 21 predictive features capturing
fund size, investor activity, current and historical outflow
rates, changes in investor behavior, outflow volatility,
seasonality, and reporting history. The binary target indicates
whether a fund experiences an unusually large net outflow in
the subsequent quarter.

// TODO: Include the total number of observations and
// distinct mutual funds in the final modeling dataset.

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
    These are actual SEC N-PORT mutual-fund records. Report dates are from the SUBMISSION table; sales, redemptions, and reinvestments are quarterly sums of the three reported monthly values. Monetary values are rounded to millions or billions for display.
  ],
  placement: auto,
  scope: "parent",
) <tab:sample-records>

= Problem

The task is *binary classification*: for each eligible fund,
use historical information available at a prediction date to
estimate whether a *subsequent quarter* will have an unusually
large *net investor outflow*.

Let $R_(i,t)$ be total redemptions, $S_(i,t)$ sales,
$I_(i,t)$ reinvestments, and $A_(i,t-1)$ the fund's net assets
in the preceding reporting period, where $i$ identifies a
fund, and $t$ is the current reporting quarter. We calculate:

$
  "Net outflow rate"_(i,t) =
  (R_(i,t) - S_(i,t) - I_(i,t)) / A_(i,t-1)
$

The subsequent quarter's outcome is labeled *large outflow*
if its net outflow rate is at or above the 90th percentile
calculated *only from the training period*. This corresponds
to a net outflow rate threshold of approximately 6.59%.
All other eligible outcomes are labeled as negative.
Scaling by assets allows withdrawals to be compared across
funds of different sizes.

= Evidence of Success

== Evaluation Design

We split observations chronologically into training, validation,
and test periods. The training set contains 53,060 observations,
the validation set contains 7,767 observations, and the test
set contains 7,658 observations. Training data defines
preprocessing parameters and the large-outflow threshold.
Hyperparameter selection and model-score cutoffs are determined
using chronological cross-validation within the training data.

We report average precision (AP), ROC-AUC, precision, recall,
and F1-score. Large-outflow cases account for 10.0%, 11.1%,
and 10.1% of the training, validation, and test sets,
respectively. Given this class imbalance, we use average
precision as our primary evaluation metric because it summarizes
the precision-recall tradeoff across classification thresholds.
Precision, recall, and F1-score provide additional insight
into performance at the selected classification thresholds.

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
