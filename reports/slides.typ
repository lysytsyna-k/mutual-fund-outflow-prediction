// Compile from repository root: typst compile --root . reports/slides.typ
#import "@preview/aatts:0.2.0": constants, slides
#import "@preview/cetz:0.5.2"

// Shared report palette and numerical helpers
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
  historical-outflow: report-palette.purple,
  dummy: black.lighten(30%),
)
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

#let importance-data = ("logistic_regression", "decision_tree", "random_forest").map(model => (
  model, csv("/results/feature_importance/" + model + "_feature_importance.csv", row-type: dictionary),
)).to-dict()
#let importance-score(model, feature) = performance-decimals(
  float(importance-data.at(model).find(row => row.feature == feature).importance_mean), 4,
)
#let error-models = (
  ("logistic_regression", [(a) Logistic Regression]),
  ("decision_tree", [(b) Decision Tree]),
  ("random_forest", [(c) Random Forest]),
)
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
#let input-count(count) = {
  let digits = str(count)
  range(digits.len()).map(index => {
    if index > 0 and calc.rem(digits.len() - index, 3) == 0 { "," }
    digits.at(index)
  }).join()
}
#let illustrative-rate(value) = {
  let parts = str(calc.round(100 * float(value), digits: 2)).split(".")
  let fraction = parts.at(1, default: "")
  parts.first() + "." + fraction + "0" * (2 - fraction.len()) + "%"
}

#let baseline-threshold = performance-score("historical_outflow", "validation", "threshold")
#let pct(value, digits: 1) = performance-decimals(100 * value, digits) + "%"

// Figure 6: original report plotting logic, enlarged for slides.
#let importance-figure() = {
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
    let chart-width = 4.2
    let x(value) = chart-width * (value - x-min) / (x-max - x-min)

    let importance-panel(panel) = align(center)[
      #text(size: 14pt, weight: "bold", panel.title)
      #v(2pt)
      #cetz.canvas(length: 11mm, {
        import cetz.draw: *
        let chart-top = panel.features.len() * 1.15
        for tick in range(first-tick, last-tick + 1) {
          let value = tick * tick-step
          let position = x(value)
          line((position, 0), (position, chart-top), stroke: .45pt + report-palette.light-gray)
          line((position, 0), (position, -.10), stroke: .55pt + black)
          content((position, -.18), text(size: 10pt, str(calc.round(value, digits: 2))), anchor: "north")
        }
        for (index, feature) in panel.features.enumerate() {
          let y = chart-top - (index + .5) * 1.15
          let low = x(feature.mean - feature.sd)
          let high = x(feature.mean + feature.sd)
          content((-.18, y), box(width: 110pt, align(right, {
            set par(justify: false)
            text(size: 11pt, feature.label)
          })), anchor: "east")
          rect((x(0), y - .26), (x(feature.mean), y + .26), fill: panel.color, stroke: none)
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
      column-gutter: 8pt,
      align: top,
      ..panels.map(importance-panel),
    )
    v(2pt)
    align(center, text(size: 14pt, [Mean decrease in AP]))

}

// Table V: original CSV and formatting, without identifiers or dates.
#let record-table() = {
    let data = csv("/results/error_analysis/representative_validation_records.csv")
    set par(justify: false)
    set text(hyphenate: false)
    let header = data.first()
    let col(name) = header.position(field => field == name)
    let records = data.slice(1).sorted(key: row => row.at(col("case_id")))
    let fields = (
      ("current_outflow_rate", [Current outflow rate]),
      ("current_redemption_rate", [Current redemption rate]),
      ("prior_outflow_rate", [Prior outflow rate]),
      ("next_net_outflow_rate", [Next-quarter outflow]),
      ("logistic_regression_predicted_label", [Logistic Regression]),
      ("decision_tree_predicted_label", [Decision Tree]),
      ("random_forest_predicted_label", [Random Forest]),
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
      columns: (1.7fr, 1fr, 1fr, 1fr, 1fr),
      align: (left, center, center, center, center),
      inset: (x: 8pt, y: 5pt),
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
}

// Figure 7: report confusion matrices, enlarged for slides.
#let test-confusion-figure() = {
  let error-test = performance-metrics.filter(row => row.split == "test")
  cetz.canvas(length: 2.5pt, {
    import cetz.draw: *
    let classes = ([P], [N])
    let cell-width = 27
    let cell-height = 23
    let matrix-width = 2 * cell-width
    let matrix-top = 2 * cell-height
    let pitch = 73
    let total-width = (error-models.len() - 1) * pitch + matrix-width
    let shade(rate) = color.mix((white, (1 - rate) * 100%), (report-palette.blue, rate * 100%))

    content((total-width / 2, matrix-top + 32), text(size: 13pt, [Predicted class]))
    content((-21, matrix-top / 2), text(size: 13pt, [Actual class]), angle: 90deg)
    for (index, label) in classes.enumerate() {
      content((-5, (1.5 - index) * cell-height), text(size: 12pt, label), anchor: "east")
    }
    for (index, (model, title)) in error-models.enumerate() {
      let left = index * pitch
      let row = error-test.find(row => row.model == model)
      let counts = (("tp", "fn"), ("fp", "tn"))
        .map(fields => fields.map(field => int(row.at(field))))
      content((left + matrix-width / 2, matrix-top + 19), text(size: 14pt, weight: "bold", title))
      for (column, label) in classes.enumerate() {
        content((left + (column + .5) * cell-width, matrix-top + 6), text(size: 12pt, label))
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
            #text(size: 16pt, fill: ink, weight: "bold", input-count(count))
            #linebreak()
            #text(size: 12pt, fill: ink)[#performance-decimals(100 * rate, 1)%]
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
    content((scale-left, -12), text(size: 12pt, [0%]), anchor: "north")
    content((scale-right, -12), text(size: 12pt, [100%]), anchor: "north")
    content((total-width / 2, -12), text(size: 12pt, [Percentage within actual class]), anchor: "north")
  })
}

#show: slides.theme.style.with(
  highlight: constants.palette.red,
  footer: [CS 6220 — Data Mining | Northeastern University],
)
#set document(title: "Predicting Mutual Fund Investor Outflows Using Data Mining", author: ("Kateryna Lysytsyna", "Maximillian Kildon"))

#slides.layouts.title(
  title: [Predicting Mutual Fund Investor Outflows],
  subtitle: [Using Data Mining],
  meta-top: [CS 6220 — Data Mining Techniques],
  meta-bottom: [*Kateryna Lysytsyna and Maximillian Kildon* \ Northeastern University \ Fall 2026],
)

// Kateryna's slides — intentionally left empty.
#slides.layouts.base(title: [Problem Definition])[
  #let training-split = csv("dataset_splits.csv", row-type: dictionary).find(row => row.split == "Train")
  #let threshold = pct(float(training-split.training_outflow_threshold), digits: 2)
  #set text(size: 15pt)
  #set list(spacing: 8pt)
  #set par(leading: 0.45em, spacing: 5pt)
  #set block(spacing: 5pt)
  #move(dy: -6pt, grid(
    columns: (1fr, 1.15fr),
    column-gutter: 24pt,
    align: left + top,
    [
      *Motivation*
      #v(4pt)
      - Large investor outflows create liquidity pressure.
      - Early detection could support fund risk management.

      #v(31pt)
      *Objective*
      #v(4pt)
      - Predict unusually large net outflows one quarter ahead.
      - Formulate the problem as binary classification.
    ],
    [
      *Net outflow rate*
      #text(size: 19pt)[$ r_(i,t) = (R_(i,t) - S_(i,t) - I_(i,t)) / A_(i,t-1) $]
      #text(size: 13pt)[
        $R$, $S$, and $I$ are total redemptions, sales, and reinvestments.
        Prior-period net assets $A_(i,t-1)$ normalize rates across fund sizes.
      ]

      #v(18pt)
      *Binary target*
      #text(size: 19pt)[$ y_(i,t+1) = cases(1 & "if" r_(i,t+1) >= tau, 0 & "if" r_(i,t+1) < tau) $]
      #text(size: 13pt)[
        *Class 1* is elevated outflow. *Class 0* is non-elevated outflow.
        #linebreak()
        $tau$ = #threshold (90th percentile of training outflow rates).
      ]
    ],
  ))

  #block(above: 14pt, below: 9pt, line(length: 100%, stroke: 0.5pt + report-palette.light-gray))
  #text(size: 13pt)[*Prediction timeline*]
  #v(5pt)
  #grid(
    columns: (1fr, auto, 1fr, auto, 1fr),
    column-gutter: 10pt,
    align: center + top,
    [*Fund history* #linebreak() #text(size: 13pt)[Information available at filing date]],
    [#sym.arrow.r],
    [*Prediction date* #linebreak() #text(size: 13pt)[Predict elevated outflow risk]],
    [#sym.arrow.r],
    [*Next-quarter outflow* #linebreak() #text(size: 13pt)[Outcome observed in quarter $t+1$]],
  )
]

#slides.layouts.base(title: [Data and Feature Engineering])[
  #let stats = csv("dataset_summary.csv").slice(1).to-dict()
  #let splits = csv("dataset_splits.csv", row-type: dictionary)
  #let first-year = calc.min(..splits.map(row => int(row.filing_start.slice(0, 4))))
  #let last-year = calc.max(..splits.map(row => int(row.filing_end.slice(0, 4))))
  #let raw = input-count(stats.raw_record_count)
  #let eligible = input-count(stats.eligible_record_count)
  #let labeled = input-count(stats.eligible_outcome_count)
  #let observations = input-count(splits.map(row => int(row.observations)).sum())
  #let predictors = input-count(stats.feature_count)
  #let funds = input-count(stats.final_series_count)
  #set text(size: 17pt)

  *Data sources* — SEC N-PORT (#first-year–#last-year) and N-CEN fund classifications

  #v(18pt)
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 27pt,
    align: left + top,
    [
      #set text(fill: black)
      *Dataset construction*

      #v(6pt)
      #text(size: 15pt)[
        #table(
          columns: (1fr, auto),
          align: (left, right),
          inset: (x: 4pt, y: 7pt),
          stroke: none,
          table.hline(stroke: 0.6pt + black),
          [Stage], [Observations],
          table.hline(stroke: 0.4pt + black),
          [Raw N-PORT records], raw,
          [Deduplication and fund filtering], eligible,
          [Valid next-quarter outcomes], labeled,
          [Split-boundary exclusions], [*#observations*],
          table.hline(stroke: 0.6pt + black),
        )
      ]

      #v(6pt)
      Final dataset: #funds unique funds
    ],
    [
      #set list(spacing: 5pt)
      #set par(leading: 0.5em)

      *#predictors engineered features*

      #v(6pt)
      - *Fund characteristics:* size and asset growth.
      - *Investor activity:* quarterly flows and asset-normalized rates.
      - *Historical behavior:* lagged rates, rolling averages, volatility, trends and outflow streaks.

      #v(6pt)
      *Feature selection*

      #v(6pt)
      - Financially relevant predictors.
      - No identifiers or future information.
      - Missingness assessment.
    ],
  )
]

#slides.layouts.base(title: [Experimental Design])[
  #let splits = csv("dataset_splits.csv", row-type: dictionary)
  #let split-row(label, period, name) = {
    let split = splits.find(row => row.split == name)
    let count = int(split.observations)
    let positive = 100 * int(split.positive_count) / count
    (label, period, input-count(count), performance-decimals(positive, 1))
  }
  #set text(size: 16pt, fill: black)

  #set list(spacing: 8pt)
  #set par(leading: 0.5em, spacing: 6pt)
  #set block(spacing: 6pt)
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 24pt,
    row-gutter: 44pt,
    align: left + top,
    [
      *Chronological split by filing date*
      #v(4pt)
      #text(size: 14pt)[
        #table(
          columns: (auto, 112pt, auto, auto),
          align: left,
          inset: (x: 5pt, y: 5pt),
          stroke: none,
          table.hline(stroke: 0.6pt + black),
          table.header([Dataset], [Period], [Observations], [Pos. (%)]),
          table.hline(stroke: 0.4pt + black),
          ..split-row([Training], [2023–2024], "Train"),
          ..split-row([Validation], [Jan–Jun 2025], "Validation"),
          ..split-row([Test], [Jul–Dec 2025], "Test"),
          table.hline(stroke: 0.6pt + black),
        )
      ]
    ],
    [
      *Training strategy*
      #v(4pt)
      - Four expanding-window cross-validation folds
      - Outcomes available before split boundaries
      - Hyperparameter tuning on training data only
      - Classification thresholds selected by maximizing out-of-fold F1
    ],
    [
      *Preprocessing*
      #v(4pt)
      - Median imputation
      - Standardization
      - One-hot encoding of reporting quarter
      - Fitted on training data only
    ],
    [
      *Evaluation metrics*
      #v(4pt)
      - Primary: Average Precision (class imbalance)
      - Secondary: ROC-AUC, Precision, Recall, F1
    ],
  )
]

#slides.layouts.base(title: [Model Development])[
  #let searches = (
    ("logistic_regression", [Logistic Regression], [Grid search], ("regularization", "c", "clip_ratios", "class_weight")),
    ("decision_tree", [Decision Tree], [Grid search], ("max_depth", "min_samples_leaf", "class_weight")),
    ("random_forest", [Random Forest], [Two-stage search], ("n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight")),
  )
  #let tuning = searches.map(((model, label, method, fields)) => {
    let rows = csv("/results/tuning/" + model + "_cv.csv", row-type: dictionary)
    let configuration(row) = fields.map(field => row.at(field))
    let ranked = rows.map(configuration).dedup().map(config => {
      let scores = rows.filter(row => configuration(row) == config).map(row => float(row.average_precision))
      (config: config, ap: scores.sum() / scores.len())
    }).sorted(key: row => row.ap).rev()
    (model: model, label: label, method: method, fields: fields, rows: rows, ranked: ranked)
  })
  #let forest = tuning.last()
  #let labels = (
    regularization: [Penalty],
    c: [Regularization parameter #emph[C]],
    class_weight: [Class weights],
    clip_ratios: [Ratio clipping],
    n_estimators: [Trees],
    max_depth: [Maximum depth],
    min_samples_leaf: [Minimum leaf size],
    max_features: [Feature sampling],
  )
  #let numeric-fields = ("c", "n_estimators", "max_depth", "min_samples_leaf")
  #let display-value(field, value) = {
    if field == "c" { str(float(value)) }
    else if field == "clip_ratios" { if value == "True" { "On" } else { "Off" } }
    else if field == "max_depth" and value == "None" { "Unlimited" }
    else if field == "max_features" and value == "sqrt" { "√p" }
    else if field == "class_weight" and value == "balanced" { "Balanced" }
    else { value }
  }
  #let levels(configs, index, field) = {
    let values = configs.map(config => config.at(index)).dedup()
    if field in numeric-fields {
      values.filter(value => value != "None").sorted(key: float) + values.filter(value => value == "None")
    } else {
      values.sorted()
    }
  }
  #let tree-counts = forest.rows.map(row => int(row.n_estimators)).dedup().sorted()
  #let promoted = tree-counts.slice(1)
  #let stage-one = forest.ranked.filter(row => int(row.config.first()) == tree-counts.first()).map(row => row.config)
  #let promoted-configs = forest.ranked.filter(row => int(row.config.first()) > tree-counts.first())
  #let promoted-count = promoted-configs.map(row => row.config.slice(1)).dedup().len()
  #let configurations = tuning.map(search => search.ranked.len()).sum()
  #let fits = tuning.map(search => search.rows.len()).sum()
  #let folds = tuning.first().rows.map(row => row.fold).dedup().len()
  #let fold-label = ("zero", "one", "two", "three", "four").at(folds, default: str(folds))
  #let best-ap = calc.max(..tuning.map(search => search.ranked.first().ap))
  #set text(size: 13pt, fill: black)
  #set par(leading: 0.5em)
  #set list(spacing: 5pt)

  #v(8pt)
  #v(0.3fr)
  #table(
    columns: (1.45fr, 2.65fr, 0.95fr, 0.95fr, 0.85fr),
    align: (left + top, left + top, left + top, right + top, right + top),
    inset: (x: 3pt, y: 2pt),
    stroke: none,
    table.hline(stroke: 0.6pt + black),
    table.header([Model / Search], [Search space], [Selected], [Best CV AP], [Threshold]),
    table.hline(stroke: 0.4pt + black),
    ..tuning.map(search => {
      let configs = search.ranked.map(row => row.config)
      let selected = configs.first()
      let score = search.ranked.first().ap
      let displayed-score = performance-decimals(score, 4)
      let threshold = performance-decimals(performance-score(search.model, "validation", "threshold"), 4)
      let candidates = if search.model == "random_forest" { stage-one } else { configs }
      let span = search.fields.len()
      (
        ..search.fields.enumerate().map(((index, field)) => {
          let values = if field == "n_estimators" { tree-counts.map(str) } else {
            levels(candidates, index, field).map(value => display-value(field, value))
          }
          let search-space = [#labels.at(field): #values.join(", ")]
          let chosen = display-value(field, selected.at(index))
          let row-inset = (x: 3pt, top: if index == 0 { 5pt } else { 2pt },
            bottom: if index == span - 1 { 5pt } else { 2pt })
          let cells = (table.cell(inset: row-inset, search-space), table.cell(inset: row-inset, strong(chosen)))
          if index == 0 {
            (
              table.cell(rowspan: span, inset: row-inset)[
                #set par(leading: 0.45em)
                *#search.label* \
                #text(size: 12pt)[#search.method \ (#configs.len() configurations)]
              ],
              ..cells,
              table.cell(rowspan: span, inset: row-inset, if score == best-ap { strong(displayed-score) } else { displayed-score }),
              table.cell(rowspan: span, inset: row-inset, threshold),
            )
          } else { cells }
        }).flatten(),
        table.hline(stroke: 0.4pt + black),
      )
    }).flatten(),
  )

  #v(12pt)
  #grid(
    columns: (1.15fr, 1fr),
    column-gutter: 20pt,
    align: left + top,
    [
      *Tuning strategy*
      #v(4pt)
      - Two-stage RF search: #stage-one.len() configurations at #tree-counts.first() trees, then the top #promoted-count at #promoted.first() and #promoted.last() trees.
      - #configurations configurations and #fits model fits across all models.
      - Selected the highest mean AP across #fold-label chronological folds.
    ],
    [
      *Classification threshold selection*
      #v(4pt)
      - Maximized pooled out-of-fold F1 on training data only.
      - Replaced the default threshold of 0.5.
    ],
  )
  #v(0.7fr)
]

#slides.layouts.base(title: [Overfitting and Convergence])[
  #import "@preview/cetz-plot:0.1.4": plot
  #let diagnostics = csv("/results/analysis/model_fit_diagnostics.csv", row-type: dictionary)
  #let complexity = diagnostics.filter(row => row.evaluation == "chronological_cv")
  #let series = (
    ("train_ap", [Training AP], report-palette.blue, "solid", "o", "●"),
    ("held_out_ap", [Held-out AP], report-palette.red, "dashed", "square", "■"),
  )
  #let panels = (
    ("logistic_regression", [Logistic Regression], [Regularization parameter #emph[C]], true),
    ("decision_tree", [Decision Tree], [Maximum tree depth], false),
    ("random_forest", [Random Forest], [Maximum tree depth], false),
  ).map(((model, label, axis-label, log-scale)) => {
    let rows = complexity.filter(row => row.model == model)
    let values = rows.map(row => float(row.complexity_value)).dedup().sorted()
    let points = values.map(value => {
      let matching = rows.filter(row => float(row.complexity_value) == value)
      let means = series.map(item => {
        let scores = matching.map(row => float(row.at(item.first())))
        scores.sum() / scores.len()
      })
      (x: value, means: means, selected: matching.any(row => row.is_selected == "True"))
    })
    (label: label, axis-label: axis-label, log-scale: log-scale, values: values, points: points)
  })
  #let ap = panels.map(panel => panel.points.map(point => point.means).flatten()).flatten()
  #let ap-step = 0.05
  #let ap-min = calc.floor(calc.min(..ap) / ap-step) * ap-step
  #let ap-max = calc.ceil(calc.max(..ap) / ap-step) * ap-step
  #let complexity-panel(panel, show-y-label: false) = {
    let (first, last) = (panel.values.first(), panel.values.last())
    let padding = (last - first) * 0.08
    let (x-min, x-max) = if panel.log-scale { (first / 1.4, last * 1.4) } else { (first - padding, last + padding) }
    let selected = panel.points.filter(point => point.selected).map(point => (point.x, point.means.last()))
    align(center)[
      #text(size: 12pt, weight: "bold", panel.label)
      #v(2pt)
      #set text(size: 11pt)
      #cetz.canvas(length: 9mm, {
        plot.plot(
          size: (7.25, 4.25), axis-style: "scientific-auto",
          x-label: panel.axis-label, y-label: if show-y-label { [Mean AP] } else { none },
          x-mode: if panel.log-scale { "log" } else { "lin" },
          x-min: x-min, x-max: x-max,
          x-tick-step: none, x-ticks: panel.values.map(value => (value, [#value])),
          y-min: ap-min, y-max: ap-max, y-tick-step: ap-step, y-grid: true,
          legend: none,
          {
            for (index, (_, _, color, dash, mark, _)) in series.enumerate() {
              plot.add(panel.points.map(point => (point.x, point.means.at(index))),
                style: (stroke: (paint: color, thickness: 1.05pt, dash: dash)),
                mark: mark, mark-size: 0.14, mark-style: (stroke: none, fill: color))
            }
            plot.add(selected, style: (stroke: none), mark: "diamond", mark-size: 0.22,
              mark-style: (fill: report-palette.gold, stroke: 0.45pt + white))
          },
        )
      })
    ]
  }
  #let variance-data = csv("/results/analysis/bias_variance_summary.csv", row-type: dictionary)
  #let forest-result = variance-data.find(row => row.model == "random_forest")
  #let selected-trees = json(bytes(forest-result.configuration)).n_estimators
  #let stability = csv("/results/tuning/random_forest_tree_count_stability.csv", row-type: dictionary)
  #let max-trees = calc.max(..stability.map(row => int(row.n_estimators)))
  #set text(size: 15pt, fill: black)
  #set par(leading: 0.6em)
  #set list(spacing: 8pt)

  #grid(
    columns: (1fr, 1fr, 1fr), column-gutter: 3pt, align: top,
    ..panels.enumerate().map(((index, panel)) => complexity-panel(panel, show-y-label: index == 0)),
  )
  #v(4pt)
  #align(center, grid(columns: (auto, auto), column-gutter: 14pt,
    ..series.map(((_, label, color, _, _, symbol)) => text(size: 11pt)[#text(fill: color, symbol) #label]),
  ))

  #v(14pt)
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 22pt,
    align: left + top,
    [
      *Overfitting findings*
      #v(4pt)
      - LR: Small generalization gap, but lower held-out AP.
      - DT: The gap widened at greater depths.
      - RF: The gap widened with depth, but held-out AP was highest.
    ],
    [
      *Convergence and stability*
      #v(4pt)
      - LR: The solver converged without warnings.
      - #text(fill: black)[DT: Fitting required no iterative solver.]
      - RF: AP and predicted probabilities stabilized at #selected-trees trees, checked up to #max-trees.
    ],
  )
]

#slides.layouts.base(title: [Bias–Variance Analysis])[
  #let variance-data = csv("/results/analysis/bias_variance_summary.csv", row-type: dictionary)
  #let forest-result = variance-data.find(row => row.model == "random_forest")
  #let bootstrap-samples = input-count(forest-result.n_repetitions)
  #let tree-result = variance-data.find(row => row.model == "decision_tree")
  #let tree-variance = float(tree-result.prediction_variance)
  #let variance-reduction = pct((tree-variance - float(forest-result.prediction_variance)) / tree-variance)
  #let models = (
    ("logistic_regression", [Logistic Regression], model-colors.logistic-regression),
    ("decision_tree", [Decision Tree], model-colors.decision-tree),
    ("random_forest", [Random Forest], model-colors.random-forest),
  ).map(((model, label, color)) => (
    label: label, color: color, result: variance-data.find(row => row.model == model),
  ))
  #let component-chart(field, axis-label, step, digits, value-digits) = {
    let values = models.map(model => float(model.result.at(field)))
    let intervals = int(calc.ceil(calc.max(..values) / step))
    let axis-max = step * intervals
    set text(size: 11pt)
    cetz.canvas(length: 9mm, {
      import cetz.draw: *
      let width = 8.8
      let height = 3.35
      for tick in range(intervals + 1) {
        let x = width * tick / intervals
        line((x, 0), (x, height), stroke: 0.45pt + report-palette.light-gray)
        let label = if tick == 0 { "0" } else { performance-decimals(tick * step, digits) }
        content((x, -0.10), label, anchor: "north")
      }
      for (index, (model, value)) in models.zip(values).enumerate() {
        let y = height * (1 - (index + 0.5) / models.len())
        content((-0.15, y), model.label, anchor: "east")
        let bar-end = width * value / axis-max
        rect((0, y - 0.25), (bar-end, y + 0.25), fill: model.color, stroke: none)
        content((bar-end + 0.14, y), performance-decimals(value, value-digits), anchor: "west")
      }
      line((0, height), (0, 0), (width, 0), stroke: 0.6pt + black)
      content((width / 2, -0.60), text(fill: black, axis-label), anchor: "north")
    })
  }
  #set text(size: 15pt, fill: black)
  #set par(leading: 0.6em)
  #set list(spacing: 8pt)

  #v(0.28fr)
  #bootstrap-samples fund-level bootstrap repetitions. Models retrained on resampled training funds and evaluated on the same validation set.

  #v(13pt)
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 12pt,
    align: center + top,
    component-chart("prediction_variance", [Prediction variance], 0.002, 3, 5),
    component-chart("squared_bias_proxy", [Squared bias proxy], 0.05, 2, 4),
  )

  #v(16pt)
  - LR: Low variance but higher squared bias proxy.
  - DT: Highest prediction variance.
  - RF: *#variance-reduction* lower prediction variance than DT, with a similar squared bias proxy.
  #v(0.72fr)
]

#{
  let methods = (
    ("logistic_regression", [Logistic Regression], model-colors.logistic-regression),
    ("decision_tree", [Decision Tree], model-colors.decision-tree),
    ("random_forest", [Random Forest], model-colors.random-forest),
    ("historical_outflow", [Historical outflow baseline], model-colors.historical-outflow),
    ("dummy_classifier", [Dummy Classifier], model-colors.dummy),
  )
  let forest-leads(split, metrics) = metrics.all(metric => {
    let forest-score = performance-score("random_forest", split, metric)
    methods.all(method => performance-score(method.first(), split, metric) <= forest-score)
  })

  slides.layouts.base(title: [Model Performance])[
    #let metrics = ("Average Precision", "ROC-AUC", "Precision", "Recall", "F1")
    #let performance-table(split) = {
      let scores = methods.map(method => metrics.map(metric => performance-score(method.first(), split, metric)))
      let best = metrics.enumerate().map(((index, _)) => calc.max(..scores.map(row => row.at(index))))
      table(
        columns: (2.6fr, 0.75fr, 1fr, 0.95fr, 0.8fr, 0.7fr),
        align: (left, right, right, right, right, right),
        inset: (x: 4pt, y: 3pt),
        stroke: none,
        table.hline(stroke: 0.6pt + black),
        table.header([Method], [AP], [ROC-AUC], [Precision], [Recall], [F1]),
        table.hline(stroke: 0.4pt + black),
        ..methods.zip(scores).map(((method, row)) => (
          method.at(1),
          ..row.enumerate().map(((index, value)) => {
            let formatted = performance-decimals(value, 3)
            if value == best.at(index) { strong(formatted) } else { formatted }
          }),
        )).flatten(),
        table.hline(stroke: 0.6pt + black),
      )
    }
    #let comparison-metrics = ("Average Precision", "F1")
    #let comparisons = comparison-metrics.map(metric => methods.map(method => (
      performance-score(method.first(), "validation", metric),
      performance-score(method.first(), "test", metric),
    )))
    #let step = 0.1
    #let intervals = int(calc.ceil(calc.max(..comparisons.flatten().flatten()) / step))
    #let validation-color = report-palette.slate-gray.lighten(25%)
    #let test-color = report-palette.blue
    #let split-chart(scores) = {
      set text(size: 12pt)
      cetz.canvas(length: 9mm, {
        import cetz.draw: *
        let width = 8.45
        let height = 4.0
        for tick in range(intervals + 1) {
          let x = width * tick / intervals
          line((x, 0), (x, height), stroke: 0.45pt + report-palette.light-gray)
          content((x, -0.08), performance-decimals(tick * step, 1), anchor: "north")
        }
        for (index, ((_, label, _), (validation, test))) in methods.zip(scores).enumerate() {
          let y = height * (1 - (index + 0.5) / methods.len())
          content((-0.13, y), label, anchor: "east")
          rect((0, y + 0.03), (width * validation / (step * intervals), y + 0.27),
            fill: validation-color, stroke: none)
          rect((0, y - 0.27), (width * test / (step * intervals), y - 0.03),
            fill: test-color, stroke: none)
        }
        line((0, height), (0, 0), (width, 0), stroke: 0.6pt + black)
      })
    }
    #set text(size: 13pt, fill: black)
    #set list(spacing: 6pt)
    #set block(spacing: 5pt)

    #move(dy: -6pt)[
      *Test set*
      #v(3pt)
      #performance-table("test")
    ]

    #v(7pt)
    #grid(
      columns: (1fr, 1fr),
      column-gutter: 14pt,
      align: center + top,
      [*AP by split* #v(3pt) #split-chart(comparisons.first())],
      [*F1 by split* #v(3pt) #split-chart(comparisons.last())],
    )
    #v(4pt)
    #align(center)[
      #box(width: 11pt, height: 7pt, fill: validation-color) Validation
      #h(14pt)
      #box(width: 11pt, height: 7pt, fill: test-color) Test
    ]
    #v(4pt)
    #list(
      [Random Forest achieved *#int(calc.round(forest-ap-gain("test")))% higher test AP* than the historical baseline.],
      ..if ("validation", "test").all(split => forest-leads(split, ("Average Precision", "ROC-AUC", "F1"))) {
        ([Random Forest achieved the highest AP, ROC-AUC, and F1 on both validation and test sets.],)
      } else { () },
    )
  ]

  slides.layouts.base(title: [Precision–Recall and ROC Analysis])[
    #import "@preview/cetz-plot:0.1.4": plot
    #let predictions = csv("/results/predictions/final_test_predictions.csv", row-type: dictionary)
    #let compact-curve(points) = {
      let path = ()
      for point in points {
        if path.len() > 0 and path.last() == point { continue }
        // Remove interior vertices on straight horizontal or vertical segments.
        while path.len() >= 2 {
          let (ax, ay) = path.at(-2)
          let (bx, by) = path.last()
          let (cx, cy) = point
          let vertical = ax == bx and bx == cx and (by - ay) * (cy - by) >= 0
          let horizontal = ay == by and by == cy and (bx - ax) * (cx - bx) >= 0
          if not (vertical or horizontal) { break }
          let _ = path.pop()
        }
        path.push(point)
      }
      path
    }
    #let curves = methods.map(((model, label, color)) => {
      let rows = predictions.filter(row => row.model == model).map(row => (
        score: float(row.score), positive: int(row.actual_label),
      )).sorted(key: row => -row.score)
      let positives = rows.map(row => row.positive).sum()
      let negatives = rows.len() - positives
      let tp = 0
      let previous-recall = 0
      let pr = ((0, 1),)
      let roc = ((0, 0),)
      // Equal scores share one threshold, including the constant-score dummy.
      for (index, row) in rows.enumerate() {
        tp += row.positive
        let count = index + 1
        if count == rows.len() or row.score != rows.at(count).score {
          let recall = tp / positives
          let precision = tp / count
          let false-positive-rate = (count - tp) / negatives
          pr.push((previous-recall, precision))
          pr.push((recall, precision))
          roc.push((false-positive-rate, recall))
          previous-recall = recall
        }
      }
      let thickness = if model == "random_forest" { 2.1pt } else { 1.65pt }
      let dash = if model == "dummy_classifier" { "dashed" } else { "solid" }
      (label: label, stroke: (paint: color, thickness: thickness, dash: dash),
        pr: compact-curve(pr), roc: compact-curve(roc), prevalence: positives / rows.len())
    })
    #let prevalence = curves.first().prevalence
    #let performance-chart(title, field, x-label, y-label) = align(center)[
      *#title*
      #v(2pt)
      #set text(size: 13pt)
      #cetz.canvas(length: 9mm, {
        plot.plot(
          size: (12, 6.65), axis-style: "scientific-auto",
          x-label: x-label, y-label: y-label,
          x-min: 0, x-max: 1, y-min: 0, y-max: 1,
          x-tick-step: 0.2, y-tick-step: 0.25,
          y-grid: true, legend: none,
          {
            for curve in curves.rev() {
              plot.add(curve.at(field), style: (stroke: curve.stroke))
            }
          },
        )
      })
    ]
    #let legend-entry(label, stroke) = text(size: 11pt, grid(
      columns: (auto, auto),
      column-gutter: 4pt,
      align: left + horizon,
      line(length: 16pt, stroke: stroke),
      label,
    ))
    #set text(size: 15pt, fill: black)
    #set list(spacing: 8pt)
    #set block(spacing: 5pt)

    *Test-set performance*
    #v(4pt)
    #grid(
      columns: (1fr, 1fr),
      column-gutter: 14pt,
      align: top,
      performance-chart([Precision–Recall], "pr", [Recall], [Precision]),
      performance-chart([ROC], "roc", [False positive rate], [True positive rate]),
    )
    #v(6pt)
    #align(center, grid(
      columns: (auto, auto, auto, auto, auto),
      column-gutter: 9pt,
      ..curves.map(curve => legend-entry(curve.label, curve.stroke)),
    ))
    #v(7pt)
    #list(
      ..if forest-leads("test", ("Average Precision", "ROC-AUC")) {
        ([Random Forest achieved the highest test AP and ROC-AUC.],)
      } else { () },
      [With only #pct(prevalence) positives, PR shows the trade-off between detecting more outflows and raising false alarms.],
    )
  ]
}

#slides.layouts.base(title: [Feature Importance])[
  #set text(size: 14pt)
  #set list(spacing: 5pt)
  #move(dy: -8pt)[
    Validation AP decrease after shuffling each predictor; error bars show standard deviation.
    #v(5pt)
    #importance-figure()
    #v(5pt)
    - Logistic Regression: monetary flow amounts dominate.
    - Tree models: normalized rates capture withdrawal severity relative to fund size.
    - Recent withdrawals may signal persistent investor outflow behavior.
  ]
]

#slides.layouts.base(title: [Error Analysis])[
  #set text(size: 13pt)
  #set list(spacing: 3pt)
  #set par(leading: 0.35em, spacing: 3pt)
  #move(dy: -8pt)[
    *Test-set confusion matrices* — P = large outflow; N = non-elevated outflow.
    #v(2pt)
    #block(width: 100%, above: 0pt, below: 0pt)[
      #align(center, scale(x: 83%, y: 83%, reflow: true, test-confusion-figure()))
    ]
    #v(2pt)
    *Validation error patterns*
    - *#pct(validation-shared-misses / validation-positive-count)* of large-outflow events missed by all models.
    - False positives: higher current and prior outflows than true negatives.
    - False negatives: weaker historical outflow signals than true positives.
  ]
]

#slides.layouts.base(title: [Individual Record Analysis])[
  #set text(size: 15pt)
  *Illustrative validation events*
  #v(6pt)
  #record-table()
  #v(4pt)
  #text(size: 12pt)[#sym.checkmark Detected · #sym.times Missed. Selected examples, not representative samples.]
  #v(10pt)
  #grid(columns: (1fr, 1fr), gutter: 16pt,
    [*Case A:* Strong preceding withdrawal signals.],
    [*Case D:* Large outflow following a net inflow.],
  )
]

#slides.layouts.base(title: [Conclusions])[
  #slides.widgets.statement()[Random Forest achieved the highest average precision on both evaluation sets.]
  #v(8pt)
  - Recent redemptions and historical outflows were informative, but sudden large outflows remain difficult to predict.
  - Limitations: short history, limited predictors and retrospective filing selection.
  - Future work: fund returns, market conditions, longer history and point-in-time data.
]
