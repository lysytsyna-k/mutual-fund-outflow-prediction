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
  historical-outflow: report-palette.slate-gray,
  dummy: report-palette.light-gray,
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
    let chart-width = 3.8
    let x(value) = chart-width * (value - x-min) / (x-max - x-min)

    let importance-panel(panel) = align(center)[
      #text(size: 12pt, weight: "bold", panel.title)
      #v(2pt)
      #cetz.canvas(length: 8mm, {
        import cetz.draw: *
        let chart-top = panel.features.len() * 1.0
        for tick in range(first-tick, last-tick + 1) {
          let value = tick * tick-step
          let position = x(value)
          line((position, 0), (position, chart-top), stroke: .45pt + report-palette.light-gray)
          line((position, 0), (position, -.10), stroke: .55pt + black)
          content((position, -.18), text(size: 8pt, str(calc.round(value, digits: 2))), anchor: "north")
        }
        for (index, feature) in panel.features.enumerate() {
          let y = chart-top - (index + .5) * 1.0
          let low = x(feature.mean - feature.sd)
          let high = x(feature.mean + feature.sd)
          content((-.18, y), box(width: 78pt, align(right, {
            set par(justify: false)
            text(size: 8pt, feature.label)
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
      column-gutter: 8pt,
      align: top,
      ..panels.map(importance-panel),
    )
    v(2pt)
    align(center, text(size: 12pt, [Mean decrease in AP]))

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
#slides.layouts.base(title: [Project Overview])[
  // Content
]

#slides.layouts.base(title: [Input Data and Feature Engineering])[
  // Content
]

#slides.layouts.base(title: [Problem Definition])[
  // Content
]

#slides.layouts.base(title: [Experimental Design and Preprocessing])[
  // Content
]

#slides.layouts.base(title: [Hyperparameter Tuning and Stability])[
  // Content
]

#slides.layouts.base(title: [Final Model Performance])[
  // Content
]

#slides.layouts.base(title: [Overfitting and Convergence])[
  // Content
]

#slides.layouts.base(title: [Bias–Variance Analysis])[
  // Content
]

#slides.layouts.base(title: [Historical Outflow Baseline])[
  #grid(columns: (1fr, 1fr), gutter: 18pt, align: horizon,
    [
      - Current-quarter net outflow rate as prediction score.
      - Missing scores replaced by the training median.
      - Threshold chosen to maximize training F1 and fixed for evaluation.
    ],
    slides.widgets.card(title: [Selected outflow threshold])[
      #text(size: 36pt, weight: "bold", fill: constants.palette.red, pct(baseline-threshold, digits: 2))
      #parbreak()
      Benchmark based solely on recent outflow behavior.
    ],
  )
]

#slides.layouts.base(title: [Feature Importance])[
  #set text(size: 13pt)
  Validation AP decrease after shuffling each predictor; error bars show standard deviation.
  #v(6pt)
  #importance-figure()
  #v(6pt)
  - Logistic Regression: monetary flow amounts dominate.
  - Tree models: normalized redemption and outflow rates dominate.
]

#slides.layouts.base(title: [Error and Individual Record Analysis])[
  #set text(size: 13pt)
  #grid(columns: (0.85fr, 1.15fr), gutter: 14pt, align: top,
    [
      #text(size: 28pt, weight: "bold", fill: constants.palette.red, pct(validation-shared-misses / validation-positive-count))
      of validation large-outflow events missed by all models.
      #v(6pt)
      - False positives: higher current and prior outflows.
      - False negatives: weaker historical outflow signals.
      - No clear missingness pattern.
    ],
    [
      *Illustrative validation events*
      #v(4pt)
      #set text(size: 10pt)
      #record-table()
      #text(size: 9pt)[#sym.checkmark Detected · #sym.times Missed. Selected examples, not representative samples.]
    ],
  )
]

#slides.layouts.base(title: [Conclusions])[
  #slides.widgets.statement()[Random Forest achieved the highest average precision on both evaluation sets.]
  #v(8pt)
  - Recent redemptions and historical outflows were informative, but sudden large outflows remain difficult to predict.
  - Limitations: short history, limited predictors and retrospective filing selection.
  - Future work: fund returns, market conditions, longer history and point-in-time data.
]
