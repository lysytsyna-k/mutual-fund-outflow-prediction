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
      location: [
        #let repository = "https://github.com/lysytsyna-k/mutual-fund-outflow-prediction"
        #let results = repository + "/tree/main/results"
        #link(repository)[*GitHub Repository* · #repository] \
        #link(results)[*Supporting Results* · #results]
      ],
    ),
  ),
  bibliography: none,
)

#set text(size: 11pt)
#set par(spacing: 0.45em)
#set figure(gap: 5pt)
#show figure: set block(spacing: 10pt)
#show figure: set place(clearance: 10pt)
#show <tab:draft-hyperparameter-search>: set place(clearance: 20pt)
#show heading.where(level: 1): it => {
  show smallcaps: set text(weight: "bold")
  it
}

#set document(author: (
  "Kateryna Lysytsyna",
  "Maximillian Kildon",
))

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
    We trained three models: Logistic Regression, Decision Tree, and Random Forest, and compared their performance against two baselines. Random Forest achieved the highest _average precision_ (AP) on both the validation and test sets. Its test AP was #format-decimals(rf-test-ap, 3), a #calc.round(rf-relative-improvement, digits: 0)% improvement over the historical outflow baseline. However, all three trained models missed more than half of the actual large-outflow events on the test set at their selected classification thresholds.
  ]

  parbreak()

  [
    We also examined how model complexity affects performance and which features are most useful for prediction. Increasing tree depth beyond the selected values in both tree-based models improved training performance but did not improve mean cross-validation (CV) average precision. Random Forest also had #format-decimals(rf-variance-reduction, 1)% lower prediction variance than Decision Tree in our bootstrap analysis. Among the most important predictors were recent redemptions and past outflow rates.
  ]
}

= Input Data

#let input-stats = csv("/results/data_summary/dataset_summary.csv").slice(1).to-dict()
#let input-splits = csv("/results/data_summary/dataset_splits.csv", row-type: dictionary)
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

#let sample-records = csv("/results/data_summary/sample_records.csv").slice(1)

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
    *Sample N-PORT records before filtering.* Monetary values are shown in millions or billions of U.S. dollars.
  ],
  placement: bottom,
  scope: "parent",
) <tab:sample-records>

== Data Preparation

We identify individual funds using `SERIES_ID` and group filings by fund and report date. When multiple filings exist for the same report date, we retain the latest usable filing, including amendments. After resolving repeated filings and removing records with invalid identifiers or report dates, #input-count(input-stats.at("finalized_record_count")) observations remain.
We use N-CEN classifications to exclude ETFs, exchange-traded managed funds, other ineligible fund types, and funds with unknown or conflicting classifications. This reduces the dataset to #input-count(input-stats.at("eligible_record_count")) observations across #input-count(input-stats.at("eligible_series_count")) fund series.

Quarterly sales, redemptions, and reinvestments are calculated by summing the three reported monthly values. Monthly redemptions are converted to absolute values before aggregation. Quarterly net outflow is calculated as redemptions minus sales and reinvestments.
To construct the next-quarter outcome, we require the subsequent report to be between 60 and 120 days after the current report, with an available outflow rate. The current filing must also precede the subsequent report date. We define the _prediction date_ as the filing date of the current report. Historical predictors are restricted to financial information _filed on or before the current filing date_, including the information used to calculate their denominators.

== Feature Engineering and Modeling Dataset

We construct #input-count(input-stats.at("feature_count")) predictors describing fund characteristics and historical investor behavior. These include fund size and asset growth, quarterly investor activity, current and prior outflow rates, rolling averages, outflow volatility, changes in flow rates, consecutive periods of net outflow, reporting quarter, and available reporting history.
Some features require several consecutive reports and are therefore unavailable for observations with insufficient history. Overall, #(input-stats.at("missing_observation_percentage"))% of observations have at least one missing predictor. The three-quarter rolling mean and volatility features have the highest proportion of missing values, both at #(input-stats.at("maximum_feature_missingness"))%. Observations with missing values are retained and handled during model preprocessing.

Of the #input-count(input-stats.at("eligible_record_count")) potential traditional mutual fund observations, #input-count(input-outcomes) satisfy the next-quarter outcome eligibility requirements. An additional #input-count(input-boundary-exclusions) observations are removed to ensure outcome availability at the training and validation split boundaries. The final modeling dataset contains #input-count(input-observations) observations across #input-count(input-stats.at("final_series_count")) unique funds (@fig:dataset-construction).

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
  caption: [*Dataset construction.* Observation counts at each stage of data preparation and chronological splitting.],
) <fig:dataset-construction>

= Problem

The task is _binary classification_: for each eligible fund, we use current and historical financial information filed by the prediction date to estimate whether the next reporting quarter will have an unusually large net investor outflow.

Let $R_(i,t)$ be total redemptions, $S_(i,t)$ sales,
$I_(i,t)$ reinvestments, and $A_(i,t-1)$ the fund's net assets
in the preceding reporting period, where $i$ identifies a
fund, and $t$ is the current reporting period. We calculate:

$
  "Net outflow rate"_(i,t) =
  (R_(i,t) - S_(i,t) - I_(i,t)) / A_(i,t-1)
$

#let training-threshold = csv("/results/data_summary/dataset_splits.csv", row-type: dictionary).find(
  row => row.split == "Train",
).training_outflow_threshold

The subsequent quarter's outcome is labeled positive if its _net outflow rate_ is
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
      caption: [*Chronological dataset splits and positive class prevalence.*],
    ) <tab:dataset-splits>

    For hyperparameter tuning, we use #cardinal(folds.len()) _chronological cross-validation_ folds within the training dataset, with held-out reporting quarters from the #quarter-name(folds.first()) through the #quarter-name(folds.last()). Each fold uses an expanding training window containing observations from earlier reporting quarters. Both the current and subsequent filings of training observations must precede the earliest filing date in the held-out quarter. The outflow threshold defining the positive class is recalculated using only the training portion of each fold.

    Hyperparameter tuning and classification threshold selection use only the training dataset. The validation dataset is used to evaluate the selected models and conduct additional model diagnostics, while the test dataset is reserved for final evaluation. Since the same fund may appear in multiple periods, our evaluation measures performance on future observations rather than entirely unseen funds.
  ]
}

== Models and Preprocessing

We use two baselines to evaluate whether the trained models provide meaningful improvements. The dummy classifier predicts the majority class and assigns a constant probability based on the training class prevalence. The historical outflow baseline uses the current outflow rate as a prediction score, with missing values replaced by the training median. This baseline allows us to assess whether the trained models improve upon predictions based solely on recent outflow behavior. We train three classification models: Logistic Regression, Decision Tree, and Random Forest. Logistic Regression provides a linear reference model, while Decision Tree captures nonlinear relationships and interactions between predictors. Random Forest combines multiple decision trees to improve generalization and reduce prediction variance.

All three models use a shared preprocessing pipeline. Numerical predictors undergo median imputation and standardization, while reporting quarter is one-hot encoded. For Logistic Regression, we also evaluate optional _clipping of financial ratios_ at the 0.5th and 99.5th percentiles before imputation and standardization to reduce the influence of extreme values. All preprocessing parameters are estimated exclusively from the corresponding training data and then applied to held-out observations.

== Evaluation Metrics and Threshold Selection

#{
  let metrics = csv("/results/analysis/final_evaluation_metrics.csv", row-type: dictionary)
  let threshold(model) = float(metrics.find(
    row => row.model == model and row.split == "validation",
  ).threshold)
  let format-threshold(value, digits) = {
    let parts = str(calc.round(value, digits: digits)).split(".")
    let fraction = parts.at(1, default: "")
    parts.first() + "." + fraction + "0" * (digits - fraction.len())
  }

  [
    Given the class imbalance in our dataset, accuracy alone would provide a misleading measure of model performance. We use average precision as our primary metric because it focuses on identifying rare positive events while accounting for the trade-off between precision and recall across different classification thresholds. We also report the area under the receiver operating characteristic curve (ROC-AUC) to assess how well the models distinguish between positive and negative observations. Precision, recall, and F1-score measure classification performance at the selected thresholds.

    For each trained model, we select the _classification threshold_ that maximizes F1-score using pooled _out-of-fold predictions_. The resulting probability thresholds are #format-threshold(threshold("logistic_regression"), 4) for Logistic Regression, #format-threshold(threshold("decision_tree"), 4) for Decision Tree, and #format-threshold(threshold("random_forest"), 4) for Random Forest. For the historical outflow baseline, we maximize F1-score using training scores directly, resulting in an outflow rate threshold of #format-threshold(100 * threshold("historical_outflow"), 2)%. All selected thresholds remain fixed during validation and test evaluation.
  ]
}

== Hyperparameter Tuning and Convergence

#let tuning-fields = (
  logistic_regression: ("regularization", "c", "clip_ratios", "class_weight"),
  decision_tree: ("max_depth", "min_samples_leaf", "class_weight"),
  random_forest: ("n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight"),
)

#let tuning-data = tuning-fields.keys().map(model => (
  model, csv("/results/tuning/" + model + "_cv.csv", row-type: dictionary)
)).to-dict()

#let tuning-summaries = tuning-fields.pairs().map(((model, fields)) => {
  let rows = tuning-data.at(model)
  let configuration(row) = fields.map(field => row.at(field))
  let configs = rows.map(configuration).dedup()
  let ranked = configs.map(config => {
    let scores = rows.filter(row => configuration(row) == config).map(row => float(row.average_precision))
    (config: config, ap: scores.sum() / scores.len())
  }).sorted(key: row => row.ap).rev()
  (model, ranked)
}).to-dict()

#let tuning-lr = tuning-summaries.logistic_regression
#let tuning-dt = tuning-summaries.decision_tree
#let tuning-rf = tuning-summaries.random_forest
#let tuning-rf-best = tuning-rf.first()
#let tuning-tree-counts = tuning-rf.map(row => int(row.config.first())).dedup().sorted()
#let tuning-promoted = tuning-rf.filter(
  row => int(row.config.first()) > tuning-tree-counts.first()
).map(row => row.config.slice(1)).dedup()
#let tuning-stage-one = tuning-rf.filter(row => int(row.config.first()) == tuning-tree-counts.first())
#let tuning-forest-space-size = tuning-fields.random_forest.slice(1).enumerate().fold(
  1, (total, (index, _)) => total * tuning-stage-one.map(row => row.config.at(index + 1)).dedup().len(),
)
#let tuning-fit-count = tuning-data.values().map(rows => rows.len()).sum()
#let tuning-fold-count = tuning-data.logistic_regression.map(row => row.fold).dedup().len()
#let tuning-stability = csv("/results/tuning/random_forest_tree_count_stability.csv", row-type: dictionary)
#let model-fit-diagnostics = csv("/results/analysis/model_fit_diagnostics.csv", row-type: dictionary)
#let tuning-solver = model-fit-diagnostics.filter(
  row => row.model == "logistic_regression",
)

#let tuning-word(count) = (
  "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
).at(count - 1, default: str(count))
#let tuning-ap(value) = {
  let parts = str(calc.round(value, digits: 4)).split(".")
  let fraction = parts.at(1, default: "")
  parts.first() + "." + fraction + "0" * (4 - fraction.len())
}

We use grid search for Logistic Regression and Decision Tree and a two-stage search for Random Forest to reduce computational cost. We randomly sample #tuning-stage-one.len() of the #tuning-forest-space-size possible structural configurations and evaluate them with #tuning-tree-counts.first() trees, then evaluate the #tuning-word(tuning-promoted.len()) best configurations with #tuning-tree-counts.slice(1).map(str).join(" and ") trees (@tab:draft-hyperparameter-search). Across all three models, we evaluate #tuning-summaries.values().map(rows => rows.len()).sum() configurations over #tuning-word(tuning-fold-count) chronological folds, resulting in #tuning-fit-count model fits. For each model, we select the configuration with the highest mean cross-validation average precision.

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
      inset: (x: 5pt, y: 1.5pt),
      stroke: none,
      table.hline(),
      table.header([*Model*], [*Hyperparameter*], [*Search space*], [*Selected value*]),
      table.hline(stroke: .5pt),
      ..methods.map(((model, title)) => {
        let fields = tuning-fields.at(model)
        let configs = tuning-summaries.at(model).map(row => row.config)
        let selected = configs.first()
        let forest = model == "random_forest"
        let candidates = if forest { tuning-stage-one.map(row => row.config) } else { configs }
        let strategy = if forest {
          [Two-stage search#linebreak()#candidates.len() structures sampled#linebreak()
           #configs.len() evaluated total]
        } else {
          [Grid search (#configs.len() configurations)]
        }
        (
          table.cell(rowspan: fields.len(), align: left + horizon)[
            #strong(title)#linebreak()#text(size: 7.5pt, strategy)
          ],
          ..fields.enumerate().map(((index, field)) => {
            let search-space = if field == "n_estimators" {
              [Stage 1 — #tuning-tree-counts.first() trees#linebreak()
               Stage 2 — #tuning-tree-counts.slice(1).map(str).join(", ") trees (#tuning-promoted.len() promoted)]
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
  scope: "parent",
  placement: auto,
) <tab:draft-hyperparameter-search>

#{
  let lr-best = tuning-lr.first()
  let lr-unclipped = tuning-lr.find(row => row.config == (
    lr-best.config.at(0), lr-best.config.at(1), "False", lr-best.config.at(3),
  ))
  let dt-best = tuning-dt.first()
  let dt-matched = tuning-dt.filter(row =>
    row.config.at(0) == dt-best.config.at(0) and row.config.at(2) == dt-best.config.at(2)
  )
  let dt-smallest-leaf = dt-matched.sorted(key: row => int(row.config.at(1))).first()
  let rf-initial = tuning-stage-one.find(row => row.config.slice(1) == tuning-rf-best.config.slice(1))
  [
    For Logistic Regression, clipping has the largest effect on performance, increasing mean average precision from #tuning-ap(lr-unclipped.ap) to #tuning-ap(lr-best.ap) for the selected model settings (#ref(<fig:draft-tuning-panels>)a). Balanced _class weights_ also improve performance, while increasing $C$ provides only a small improvement when clipping is enabled. For Decision Tree, the interaction between maximum depth and minimum leaf size is shown in #ref(<fig:draft-tuning-panels>)b. At depth #(dt-best.config.at(0)), increasing the minimum leaf size from #(dt-smallest-leaf.config.at(1)) to #(dt-best.config.at(1)) improves average precision from #tuning-ap(dt-smallest-leaf.ap) to #tuning-ap(dt-best.ap), while increasing depth beyond #(dt-best.config.at(0)) slightly reduces performance at a leaf size of #(dt-best.config.at(1)). Random Forest achieves the highest mean average precision among the tested configurations of all three models. However, the diminishing returns from adding more trees are evident in #ref(<fig:draft-tuning-panels>)c, where increasing the number of trees from #(rf-initial.config.first()) to #(tuning-rf-best.config.first()) improves average precision from #tuning-ap(rf-initial.ap) to #tuning-ap(tuning-rf-best.ap) for the selected configuration.
  ]
}

#figure(
  {
    let lr = tuning-lr
    let dt = tuning-dt
    let rf = tuning-rf
    let lr-best = lr.first()
    let dt-best = dt.first()
    let rf-best = tuning-rf-best
    let lr-l2 = lr.filter(row => row.config.at(0) == "L2" and row.config.at(3) == "balanced")
    let dt-unweighted = dt.filter(row => row.config.at(2) == "None")
    let promoted = tuning-promoted
    let rf-promoted = rf.filter(row => row.config.slice(1) in promoted)

    let leaf-styles = (
      (report-palette.slate-gray, "dashed", "o"),
      (report-palette.teal, "dotted", "square"),
      (model-colors.decision-tree, "solid", "triangle"),
      (report-palette.purple, "dash-dotted", 5),
    )
    let selected(point) = plot.add((point,), style: (stroke: none), mark: "diamond",
      mark-size: .25, mark-style: (fill: report-palette.gold, stroke: .45pt + white))
    let canvas-unit = 8mm
    let plot-size = (4.9, 3.35)
    let panel(index, title, x-label, ticks, x-range, rows, layers, log-scale: false, y-format: "float") = {
      import cetz.draw: content, group, translate
      let ap = rows.map(row => row.ap)
      let span = calc.max(..ap) - calc.min(..ap)
      let padding = span * .09
      let unit = calc.pow(10, calc.floor(calc.log(span / 4)))
      let tick-step = (1, 2, 2.5, 5, 10).find(step => step * unit >= span / 4) * unit
      group({
        translate(x: index * 7.25)
        content((plot-size.first() / 2, plot-size.last() + 4pt / canvas-unit),
          text(size: 8pt, weight: "bold", title), anchor: "south")
        plot.plot(
          size: plot-size,
          axis-style: "scientific-auto",
          x-label: x-label, y-label: [Mean CV AP],
          x-mode: if log-scale { "log" } else { "lin" },
          x-min: x-range.first(), x-max: x-range.last(),
          x-tick-step: none,
          x-ticks: ticks.map(value => (value, [#value])),
          y-min: calc.min(..ap) - padding, y-max: calc.max(..ap) + padding,
          y-tick-step: tick-step, y-grid: true, y-decimals: 3, y-format: y-format,
          legend: (plot-size.first() / 2, -1),
          legend-anchor: "north",
          legend-style: (orientation: ltr, stroke: none, fill: none,
            padding: 0, spacing: .12, item: (spacing: .14, preview: (width: .35, height: .25, margin: .07))),
          layers,
        )
      })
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

    set text(size: 7pt)
    let charts = cetz.canvas(length: canvas-unit, padding: 0, {
      panel(0, [(a) Logistic Regression], [Regularization parameter $C$], c-values,
        (c-values.first() / 1.4, c-values.last() * 1.4), lr-l2, lr-layers, log-scale: true)
      panel(1, [(b) Decision Tree], [Maximum depth], depths,
        (depths.first() - .7, depths.last() + .7), dt-unweighted, dt-layers)
      panel(2, [(c) Random Forest], [Number of trees], tree-counts,
        (tree-counts.first() - 12, tree-counts.last() + 12), rf-promoted, rf-layers, y-format: three-decimals)
    })
    block(width: 100%, align(center, charts))
  },
  caption: [
    *Hyperparameter tuning results.* Mean average precision across four chronological cross-validation folds. Gold diamonds indicate the selected configurations. Each panel uses a different vertical scale.
  ],
  scope: "parent",
  placement: auto,
) <fig:draft-tuning-panels>

#{
  let final-trees = calc.max(..tuning-stability.map(row => int(row.n_estimators)))
  let selected-trees = int(tuning-rf-best.config.first())
  let mean-ap(tree-count) = {
    let scores = tuning-stability.filter(row => int(row.n_estimators) == tree-count).map(
      row => float(row.average_precision),
    )
    scores.sum() / scores.len()
  }
  let seeds = tuning-stability.map(row => row.seed).dedup()
  let folds = tuning-stability.map(row => row.fold).dedup()
  let max-iterations = calc.max(..tuning-solver.map(row => int(row.n_iter)))
  let iteration-limit = calc.max(..tuning-solver.map(row => int(row.max_iter)))
  [
    All #tuning-word(tuning-solver.len()) Logistic Regression diagnostic fits converge within #max-iterations iterations without convergence warnings, suggesting that the limit of #input-count(iteration-limit) iterations is sufficient. To check whether Random Forest benefits from more trees, we increase the number of trees to #final-trees using #tuning-word(seeds.len()) random seeds across #tuning-word(folds.len()) chronological folds. We consider the model _stable_ if the absolute change in mean cross-validation average precision does not exceed 0.001 for each seed, and the mean and 95th percentile of absolute probability changes do not exceed 0.005 and 0.020, respectively, for each fold and seed. We require these conditions to hold for both the 200-to-300 and 300-to-500 tree transitions. Increasing from #selected-trees to #final-trees trees improves mean average precision by only #tuning-ap(mean-ap(final-trees) - mean-ap(selected-trees)) across seeds. Changes in predicted probabilities also remain below the predefined tolerances (@fig:draft-rf-stability), so we retain #selected-trees trees.
  ]
}

#figure(
  {
    let changes = tuning-stability.filter(row => row.previous_n_estimators != "").map(row => (
      fold: row.fold,
      seed: int(row.seed),
      transition: (int(row.previous_n_estimators), int(row.n_estimators)),
      mean-change: float(row.mean_abs_probability_change),
      p95-change: float(row.p95_abs_probability_change),
    ))
    let transitions = changes.map(row => row.transition).dedup().sorted(key: pair => pair.first())
    let folds = changes.map(row => row.fold).dedup().sorted()
    let seeds = changes.map(row => row.seed).dedup().sorted()
    let seed-styles = (
      (report-palette.blue, "o", "●"),
      (report-palette.red, "square", "■"),
      (report-palette.teal, "triangle", "▲"),
    )

    let stability-panel(title, field, tolerance, intervals, show-x-labels: false) = {
      set text(size: 7pt)
      let maximum = calc.max(tolerance, ..changes.map(row => row.at(field)))
      let y-ticks = range(intervals + 1).map(index => {
        let value = index * tolerance / intervals
        let digits = str(int(calc.round(1000 * value)))
        (value, [0.#("0" * (3 - digits.len()) + digits)])
      })
      let x-ticks = transitions.enumerate().map(((index, (before, after))) =>
        (index, if show-x-labels { [#before–#after] } else { [] }))
      align(center)[
        #text(size: 8pt, weight: "bold", title)
        #cetz.canvas(length: 8mm, {
          plot.plot(
            size: (8.6, 2.35),
            axis-style: "scientific-auto",
            x-label: if show-x-labels { [Tree-count transition] } else { none },
            y-label: box(width: 57pt, align(center)[Absolute \ probability change]),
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

    stack(
      dir: ttb,
      spacing: 3pt,
      stability-panel([(a) Mean absolute change], "mean-change", .005, 5),
      stability-panel([(b) 95th percentile absolute change], "p95-change", .020, 4, show-x-labels: true),
    )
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
    supporting the selection of #(tuning-rf-best.config.first()) trees.
  ],
  placement: bottom,
) <fig:draft-rf-stability>

== Predictive Performance

#let performance-metrics = csv("/results/analysis/final_evaluation_metrics.csv", row-type: dictionary)
#let performance-score(model, split, field) = float(performance-metrics.find(
  row => row.model == model and row.split == split,
).at(field))
#let performance-decimals(value, digits) = {
  let parts = str(calc.round(value, digits: digits)).split(".")
  let fraction = parts.at(1, default: "")
  parts.first() + "." + fraction + "0" * (digits - fraction.len())
}
#let forest-ap(split) = performance-score("random_forest", split, "Average Precision")
#let forest-ap-gain(split) = {
  let baseline = performance-score("historical_outflow", split, "Average Precision")
  100 * (forest-ap(split) - baseline) / baseline
}

The selected models are fitted on the training dataset only and evaluated on both validation and test sets without further tuning or retraining. All three trained models outperform both baselines on every reported validation metric (@tab:draft-validation-test-metrics). Random Forest achieves the highest average precision, ROC-AUC, and F1-score on both datasets. Its average precision of #performance-decimals(forest-ap("validation"), 4) on validation and #performance-decimals(forest-ap("test"), 4) on test represents improvements of #performance-decimals(forest-ap-gain("validation"), 1)% and #performance-decimals(forest-ap-gain("test"), 1)%, respectively, over the historical outflow baseline.

Average precision increases from validation to test for Decision Tree and Random Forest, while Logistic Regression performs slightly worse and falls below the historical outflow baseline. All three models achieve higher ROC-AUC on the test set, while their precision, recall, and F1-score decrease at the selected classification thresholds.

#figure(
  {
    let methods = (
      ("dummy_classifier", [Dummy]),
      ("historical_outflow", [Historical Outflow]),
      ("logistic_regression", [Logistic Regression]),
      ("decision_tree", [Decision Tree]),
      ("random_forest", [Random Forest]),
    )
    let splits = (("validation", [Validation]), ("test", [Test]))
    let metrics = (
      ("Average Precision", [AP]),
      ("ROC-AUC", [ROC-AUC]),
      ("Precision", [Prec.]),
      ("Recall", [Recall]),
      ("F1", [F1]),
    )
    let results = methods.map(((model, model-label)) => (
      label: model-label,
      scores: splits.map(((split, _)) => {
        metrics.map(((field, _)) => performance-score(model, split, field))
      }),
    ))
    let best-by-split = splits.enumerate().map(((split-index, _)) =>
      metrics.enumerate().map(((metric-index, _)) =>
        calc.max(..results.map(result => result.scores.at(split-index).at(metric-index)))))
    table(
      columns: (auto, auto, auto, auto, auto, auto),
      align: (left, right, right, right, right, right),
      inset: (x: 3pt, y: 2pt),
      stroke: none,
      table.hline(),
      table.header([*Model*], ..metrics.map(((_, label)) => strong(label))),
      table.hline(stroke: .5pt),
      ..splits.enumerate().map(((split-index, (_, label))) => (
        table.cell(colspan: 6, align: left, strong(label)),
        ..results.map(result => (
          result.label,
          ..result.scores.at(split-index).enumerate().map(((metric-index, value)) => {
            let formatted = performance-decimals(value, 4)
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
    #set text(fill: black)
    *Model performance on validation and test sets.* Bold values indicate the best performance for each metric within each dataset.
  ],
) <tab:draft-validation-test-metrics>

On the test set, Decision Tree achieves the highest precision, while the historical outflow baseline achieves the highest recall. Despite its stronger overall performance, Random Forest identifies only #performance-decimals(100 * performance-score("random_forest", "test", "Recall"), 1)% of actual large-outflow events.

= Evidence of Meaningfulness

== Model Complexity and Generalization

#let complexity-cv = model-fit-diagnostics.filter(row => row.evaluation == "chronological_cv")
#let complexity-fold-count = complexity-cv.map(row => row.fold).dedup().len()
#let selected-depth = complexity-cv.filter(
  row => row.complexity_parameter == "max_depth" and row.is_selected == "True",
).map(row => int(float(row.complexity_value))).dedup().first()

We examine _overfitting and underfitting_ by comparing training and held-out average precision across the #tuning-word(complexity-fold-count) chronological folds. For Logistic Regression, we vary the regularization parameter $C$, while for Decision Tree and Random Forest, we vary maximum depth. All other hyperparameters remain fixed.

Logistic Regression shows little difference between training and held-out performance, even with weaker regularization (#ref(<fig:draft-complexity-generalization>)a). However, its lower average precision compared with the tree-based models suggests that a linear model may be too simple for this problem. Both Decision Tree and Random Forest perform worse at smaller depths (#ref(<fig:draft-complexity-generalization>)b and #ref(<fig:draft-complexity-generalization>)c). Increasing depth beyond #selected-depth improves training performance but slightly reduces mean held-out average precision, suggesting overfitting. Although Random Forest has the largest gap between training and held-out average precision, it still performs best on held-out data.

#figure(
  {
    let series = (
      ("train_ap", [Training AP], report-palette.blue, "solid", "o", "●"),
      ("held_out_ap", [CV AP], report-palette.red, "dashed", "square", "■"),
    )
    let panels = (
      ("logistic_regression", [(a) Logistic Regression], [Regularization parameter $C$], true),
      ("decision_tree", [(b) Decision Tree], [Maximum depth], false),
      ("random_forest", [(c) Random Forest], [Maximum depth], false),
    ).map(((model, title, x-label, log-scale)) => {
      let rows = complexity-cv.filter(row => row.model == model)
      let values = rows.map(row => float(row.complexity_value)).dedup().sorted()
      let points = values.map(value => {
        let matching = rows.filter(row => float(row.complexity_value) == value)
        let means = series.map(item => {
          let scores = matching.map(row => float(row.at(item.first())))
          scores.sum() / scores.len()
        })
        (x: value, means: means, selected: matching.any(row => row.is_selected == "True"))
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
    *Model complexity and generalization.* Mean training and held-out average precision across #tuning-word(complexity-fold-count) chronological cross-validation folds. Gold diamonds indicate the selected configurations.
  ],
  scope: "parent",
  placement: auto,
) <fig:draft-complexity-generalization>

== Bias–Variance Analysis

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
  let chart-width = 7.1
  let chart-top = values.len() * .76
  let x(value) = chart-width * (calc.log(value, base: 10) - first-exponent) / (last-exponent - first-exponent)
  let fixed-decimals(value, digits) = {
    let digits-text = str(int(calc.round(value * calc.pow(10, digits))))
    let padded = "0" * calc.max(0, digits + 1 - digits-text.len()) + digits-text
    let split-at = padded.len() - digits
    padded.slice(0, split-at) + "." + padded.slice(split-at)
  }

  [
    A single training dataset is not sufficient to determine how much model predictions depend on the particular sample used for training. We therefore generate #(repetitions.first()) bootstrap samples by _sampling funds with replacement_ from the training dataset. All three models are fitted on the same bootstrap samples using their selected hyperparameter configurations. We evaluate their predicted probabilities on the same validation set. We use the Brier score because it allows us to decompose the squared prediction error into variance and a _squared bias proxy_. Since the true event probabilities are unknown, we use observed outcomes instead. As a result, we cannot separate squared bias from irreducible outcome noise.

    The largest difference between Decision Tree and Random Forest is in _prediction variance_, which is #fixed-decimals(variance-reduction, 1)% lower for Random Forest (@fig:draft-bias-variance). Their squared bias proxies are nearly identical. Since Decision Tree and Random Forest were tuned independently, this comparison does not isolate the effect of averaging trees. Logistic Regression has low variance but a much higher squared bias proxy, possibly due in part to balanced class weights.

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
            content((-.17, y), text(size: 8pt, row.label), anchor: "east")
            line((variance-x, y), (bias-x, y), stroke: .6pt + report-palette.slate-gray)
            circle((bias-x, y), radius: .10, fill: bias-color, stroke: none)
            rect((variance-x - .09, y - .09), (variance-x + .09, y + .09), fill: variance-color, stroke: none)
            content((bias-x, y + .16), text(size: 7pt, fixed-decimals(row.bias, 6)), anchor: "south")
            content((variance-x, y + .16), text(size: 7pt, fixed-decimals(row.variance, 6)), anchor: "south")
          }
          line((0, chart-top), (0, 0), (chart-width, 0), stroke: .6pt + black)
          content((chart-width / 2, -.48), text(size: 8pt, [Error component (log scale)]), anchor: "north")
        }),
        grid(
          columns: (auto, auto),
          column-gutter: 9pt,
          text(size: 7pt)[#text(fill: bias-color, "●") Squared bias proxy],
          text(size: 7pt)[#text(fill: variance-color, "■") Prediction variance],
        ),
      )),
      caption: [
        *Bias–variance analysis.* Squared bias proxy and prediction variance
        across fund-level bootstrap repetitions, displayed on a common logarithmic
        scale.
        #metadata(repetitions.first()) <draft-bootstrap-repetitions>
      ],
    ) <fig:draft-bias-variance>
  ]
}

== Feature Importance

#let importance-data = ("logistic_regression", "decision_tree", "random_forest").map(model => (
  model, csv("/results/feature_importance/" + model + "_feature_importance.csv", row-type: dictionary),
)).to-dict()
#let importance-score(model, feature) = performance-decimals(
  float(importance-data.at(model).find(row => row.feature == feature).importance_mean), 4,
)

We use _permutation feature importance_ to examine the predictors contributing to each model's performance. Importance is measured as the mean decrease in average precision across ten random permutations of each feature on the validation set.

Monetary flow amounts rank highest for Logistic Regression, with net outflow producing the largest decrease in average precision (#importance-score("logistic_regression", "net_outflow")). Normalized flow rates rank highest for Decision Tree and Random Forest (@fig:draft-permutation-importance). For Random Forest, current redemption and outflow rates have nearly equal importance scores of #importance-score("random_forest", "current_redemption_rate") and #importance-score("random_forest", "current_outflow_rate"), respectively. Prior outflow rate is also among the five most important predictors for both tree-based models. Net assets rank third for Decision Tree, while asset growth rate ranks third for Random Forest. Correlations between predictors may affect their individual importance scores.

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
      let features = importance-data.at(model).map(row => {
        let name = row.feature
        (
          label: feature-labels.at(name, default: [#(name.replace("_", " "))]),
          mean: float(row.importance_mean),
          sd: float(row.importance_std),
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
    *Permutation feature importance.* Five most important predictors for each model based on the mean decrease in validation average precision. Error bars represent one standard deviation across permutation repetitions.
  ],
  scope: "parent",
  placement: top,
) <fig:draft-permutation-importance>

== Error Analysis

#let error-models = (
  ("logistic_regression", [(a) Logistic Regression]),
  ("decision_tree", [(b) Decision Tree]),
  ("random_forest", [(c) Random Forest]),
)
#let error-test = performance-metrics.filter(row => row.split == "test")
#let error-positives-missed(model) = {
  let row = error-test.find(row => row.model == model)
  let missed = int(row.fn)
  performance-decimals(100 * missed / (missed + int(row.tp)), 1)
}
#let validation-error-records = csv(
  "/results/error_analysis/cross_model_error_comparison.csv", row-type: dictionary,
)
#let validation-shared-errors = validation-error-records.filter(
  row => int(row.models_incorrect) == error-models.len(),
)
#let validation-shared-misses = validation-shared-errors.filter(row => row.actual_label == "1").len()
#let validation-positive-count = validation-error-records.filter(row => row.actual_label == "1").len()
#let forest-current-outflow = csv(
  "/results/error_analysis/random_forest_error_feature_summary.csv", row-type: dictionary,
).find(row => row.feature == "current_outflow_rate")
#let error-missing-difference = calc.max(..error-models.map(((model, _)) => {
  let rows = csv("/results/error_analysis/" + model + "_missing_feature_summary.csv", row-type: dictionary)
  calc.max(..rows.map(row => calc.max(calc.abs(float(row.FP_minus_TN)), calc.abs(float(row.FN_minus_TP)))))
}))

We compare the types of errors made by the three models and examine whether incorrectly classified observations share common characteristics. @fig:draft-test-confusion-matrices compares the classification errors on the test set. Logistic Regression produces the fewest false positives (#input-count(int(error-test.find(row => row.model == "logistic_regression").fp))) but misses #error-positives-missed("logistic_regression")% of actual large-outflow events. Random Forest reduces this proportion to #error-positives-missed("random_forest")%, although it produces more false positives (#input-count(int(error-test.find(row => row.model == "random_forest").fp))). Decision Tree falls between the two models in both types of errors.

#figure(
  cetz.canvas(length: 1pt, {
    import cetz.draw: *
    let classes = ([P], [N])
    let cell-width = 27
    let cell-height = 23
    let matrix-width = 2 * cell-width
    let matrix-top = 2 * cell-height
    let pitch = 73
    let total-width = (error-models.len() - 1) * pitch + matrix-width
    let shade(rate) = color.mix((white, (1 - rate) * 100%), (report-palette.blue, rate * 100%))

    content((total-width / 2, matrix-top + 32), text(size: 8pt, [Predicted class]))
    content((-21, matrix-top / 2), text(size: 8pt, [Actual class]), angle: 90deg)
    for (index, label) in classes.enumerate() {
      content((-5, (1.5 - index) * cell-height), text(size: 7pt, label), anchor: "east")
    }
    for (index, (model, title)) in error-models.enumerate() {
      let left = index * pitch
      let row = error-test.find(row => row.model == model)
      let counts = (("tp", "fn"), ("fp", "tn"))
        .map(fields => fields.map(field => int(row.at(field))))
      content((left + matrix-width / 2, matrix-top + 19), text(size: 7.5pt, weight: "bold", title))
      for (column, label) in classes.enumerate() {
        content((left + (column + .5) * cell-width, matrix-top + 6), text(size: 7pt, label))
      }
      for (row-index, actual) in counts.enumerate() {
        for (column-index, count) in actual.enumerate() {
          let rate = count / actual.sum()
          let x = left + column-index * cell-width
          let y = (1 - row-index) * cell-height
          let ink = if rate >= .78 { white } else { black }
          rect((x, y), (x + cell-width, y + cell-height), fill: shade(rate),
            stroke: .4pt + report-palette.light-gray)
          content((x + cell-width / 2, y + cell-height / 2), align(center)[
            #text(size: 9pt, fill: ink, weight: "bold", input-count(count))
            #linebreak()
            #text(size: 7pt, fill: ink)[#performance-decimals(100 * rate, 1)%]
          ])
        }
      }
    }

    let scale-width = 130
    let scale-left = (total-width - scale-width) / 2
    let scale-right = scale-left + scale-width
    let steps = 50
    let step-width = scale-width / steps
    for index in range(steps) {
      rect((scale-left + index * step-width, -10), (scale-left + (index + 1) * step-width, -6),
        fill: shade((index + .5) / steps), stroke: none)
    }
    rect((scale-left, -10), (scale-right, -6), fill: none, stroke: .45pt + report-palette.light-gray)
    content((scale-left, -12), text(size: 7pt, [0%]), anchor: "north")
    content((scale-right, -12), text(size: 7pt, [100%]), anchor: "north")
    content((total-width / 2, -12), text(size: 7pt, [Percentage within actual class]), anchor: "north")
  }),
  caption: [*Test set confusion matrices.* Percentages are normalized by actual class. P = positive; N = negative.],
  gap: 3pt,
) <fig:draft-test-confusion-matrices>

On the validation set, all three models misclassify #input-count(validation-shared-errors.len()) of the same observations, including #input-count(validation-shared-misses) actual large-outflow events. These account for #performance-decimals(100 * validation-shared-misses / validation-positive-count, 1)% of all positive cases in the validation set. Across the three models, false positives tend to have higher current and prior outflow rates than true negatives. For example, the median current outflow rate for Random Forest's false positives is #performance-decimals(100 * float(forest-current-outflow.FP), 2)%, compared with #(performance-decimals(100 * float(forest-current-outflow.TN), 2).replace("-", "−"))% (a net inflow) for true negatives. False negatives generally have lower historical outflow rates than correctly identified positive cases. Large outflows without substantial preceding withdrawals appear harder to predict.

We compare the proportion of missing values for each feature between false positives and true negatives, and between false negatives and true positives. The largest absolute difference across all three models is only #performance-decimals(100 * error-missing-difference, 1) percentage points. We find no clear pattern linking feature missingness to classification errors.

== Individual Record Analysis

#let illustrative-rate(value) = {
  let parts = str(calc.round(100 * float(value), digits: 2)).split(".")
  let fraction = parts.at(1, default: "")
  parts.first() + "." + fraction + "0" * (2 - fraction.len()) + "%"
}

We select four actual large-outflow events from the validation set with different classification outcomes: an event detected by all three models (A), detected only by Random Forest (B), missed by Random Forest but detected by another model (C), and missed by all three models (D). For each group, we select the first observation with complete values for the features presented in @tab:draft-illustrative-validation-records, after sorting by fund identifier and report date.

#figure(
  {
    let data = csv("/results/error_analysis/representative_validation_records.csv")
    set par(justify: false)
    set text(hyphenate: false)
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
      inset: (x: 3pt, y: 2.5pt),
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
    *Illustrative validation records with large next-quarter outflows.*
    All four records have actual next-quarter outflow rates above the large-outflow
    threshold of #illustrative-rate(training-threshold).
    Checkmarks indicate correctly predicted large outflows (true positives).
    Crosses indicate missed large outflows (false negatives).
  ],
  placement: none,
) <tab:draft-illustrative-validation-records>

Observation A has high current outflow and redemption rates, and all three models correctly predict a large outflow. Random Forest also identifies observation B despite net inflows in the prior reporting period. However, it misses observation C, which Logistic Regression correctly classifies. Observation D has net inflows in the current reporting period and the lowest current redemption rate of the four observations, yet experiences a large outflow in the following quarter. None of the models identifies this event.

These records illustrate different classification outcomes but are not necessarily representative of their respective groups.

= Conclusions

Our main goal was to determine whether fund characteristics and historical investor flows can help predict unusually large outflows in the following quarter. We constructed a dataset from publicly available SEC filings and evaluated three classification models to address this question. Random Forest achieved the highest average precision on both the validation and test sets, followed by Decision Tree and Logistic Regression. Although Logistic Regression showed little evidence of overfitting, it achieved lower average precision than the historical outflow baseline on the test set. Random Forest also had substantially lower prediction variance than Decision Tree. Recent redemption activity and historical outflow rates were among the most important predictors. However, all three models struggled to predict large outflows when previous quarters showed limited signs of outflow risk.

Our study is limited by the short historical period, the available fund characteristics, and the retrospective selection of filing versions and fund classifications. Future work could incorporate fund returns and broader market conditions as additional predictors, use a longer historical period, and reconstruct the dataset using only filing versions and fund classifications available at each prediction date.

= Statement of Contributions

*Kateryna Lysytsyna:* Project design and methodology, data collection and preparation, feature engineering, experimental design, implementation and evaluation of Dummy Classifier, Logistic Regression, Decision Tree, and Random Forest, hyperparameter tuning, model diagnostics, bias–variance analysis, final test evaluation, code refactoring and repository management, technical report development and finalization, and development of final figures and tables.

*Maximillian Kildon:* Historical outflow baseline implementation, permutation feature importance, error analysis, initial report preparation, and preliminary visualizations.

= AI Disclosure

Codex and ChatGPT were used to assist with:

- Data retrieval
- Grammar and clarity of the written text
- Typst formatting and dynamic extraction of numerical values
- Code optimization, debugging, and refactoring
- Technical guidance and feedback on methodology and model selection

= References

#bibliography("refs.bib", style: "ieee", title: none)
