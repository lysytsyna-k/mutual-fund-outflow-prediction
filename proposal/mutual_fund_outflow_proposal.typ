// CS6220 Data Mining — project proposal
 // Compile from the repository root:
 // typst compile proposal/mutual_fund_outflow_proposal.typ

 #import "@preview/charged-ieee:0.1.4": ieee

 #set page(numbering: "1")

 #show: ieee.with(
   title: [Predicting Mutual Fund Investor Outflows Using Data Mining],
   authors: (
     (
       name: "Kateryna Lysytsyna, Maximillian Kildon, and Jenny Morgan",
       department: [CS6220 Data Mining, Northeastern University],
     ),
   ),
   abstract: [
     This project investigates whether historical mutual fund characteristics and investor flows can help predict unusually large net outflows in a subsequent quarter. We use SEC Form N-PORT filings from 2023-2025, obtained through a public Hugging Face mirror, to examine reported fund assets and investor flows over time. We will define large outflow events relative to fund size, compare Logistic Regression, Random Forest, and XGBoost against a simple historical-flow baseline, and evaluate the models on later reporting periods. We will also examine prediction errors across different fund groups. The goal is to assess the usefulness and limitations of public filing data for identifying elevated outflow risk.
   ],
   index-terms: (
     "Mutual funds",
     "SEC Form N-PORT",
     "Investor outflows",
     "Classification",
     "Data mining",
   ),
   bibliography: none,
 )

 #set document(author: (
   "Kateryna Lysytsyna",
   "Maximillian Kildon",
   "Jenny Morgan",
 ))

 = Introduction

 Mutual funds pool investors' money and invest it in portfolios of financial assets. Investors can buy or redeem fund shares, producing inflows and outflows that fund managers must manage. These amounts can be substantial. U.S. equity mutual funds experienced approximately \$655 billion in net outflows during 2024, according to the Investment Company Institute @ici2025. Although redemptions are a routine part of fund operations, unusually large outflows can create liquidity pressure and force changes in a fund's portfolio.

 Previous research has examined factors associated with mutual fund flows and their consequences. Sirri and Tufano @sirri1998 found that investors respond asymmetrically to past performance, investing disproportionately more in funds with strong recent returns. Search costs also help explain investor flows. Chen, Goldstein, and Jiang @chen2010 found that outflows from funds holding less-liquid assets are more sensitive to poor past performance. Coval and Stafford @coval2007 showed that funds experiencing extreme capital flows may adjust their holdings in ways that create price pressure. Together, these studies explain why large outflows matter, although they do not establish that such events can be predicted accurately from public filings.

 More recently, Fausch et al. @fausch2025 investigated machine learning methods for predicting future mutual fund flows. Their nonlinear models outperformed linear approaches in out-of-sample prediction of continuous net flows, with historical fund flows and Morningstar ratings among the most important predictors. Our project addresses a different task: *Can information in publicly available SEC filings help classify whether a mutual fund will experience an unusually large net outflow in a subsequent quarter?* Rather than predicting exact flow amounts, we will evaluate large-outflow classification and examine whether prediction quality differs across fund groups.

 = Team Members and Repository

 The team members are Kateryna Lysytsyna, Maximillian Kildon, and Jenny Morgan. The code and documentation are available in the *GitHub*: #link("https://github.com/lysytsyna-k/mutual-fund-outflow-prediction")[mutual-fund-outflow-prediction repository].

 = Dataset

 We use publicly available Form N-PORT data published by the U.S. Securities and Exchange Commission (SEC) @sec_nport, downloaded in Parquet format from a community-maintained Hugging Face mirror @hf_nport. N-PORT contains reports for registered investment funds, including mutual funds and exchange-traded funds (ETFs); therefore, *not every downloaded record is an eligible mutual fund*. We will verify fund type using SEC identifiers and, if needed, additional SEC series/class information @sec_series, rather than identifying ETFs from fund names alone.

 The initial analysis uses two tables:
 - *FUND_REPORTED_INFO*: financial values such as net assets, total assets, sales, redemptions, and reinvestments.
 - *SUBMISSION*: filing metadata, including accession number and filing/report dates.

 We link these tables using `ACCESSION_NUMBER`, which identifies an SEC submission. To follow the same fund across periods, we will verify the relevant fund-series identifier, reconcile amended filings, and distinguish *filing quarter* (when a document was submitted) from *reporting quarter* (the financial period it describes).

 == Initial Data Summary

 Our preliminary download covers 2023-2025 and contains 156,083 records in each of the two tables across twelve quarterly source partitions. The local Parquet view reports 49 columns for `FUND_REPORTED_INFO` and 9 for `SUBMISSION`, including the two source-partition fields `year` and `quarter`; the underlying SEC tables have 47 and 7 columns respectively. The downloaded `SUBMISSION` filing-date range is January 3, 2023 through December 31, 2025. No repeated `ACCESSION_NUMBER` values were found in this initial downloaded selection.

 These numbers describe *filings before cleaning*, not distinct funds or the final modeling sample. We will report the final number of eligible mutual funds and fund-quarter observations after checking fund type, amended filings, and missing values.

 == Sample records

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
     These are actual SEC N-PORT mutual-fund records. Report dates are from the SUBMISSION table; sales, redemptions, and reinvestments are quarterly sums of the three reported monthly values. Monetary values are rounded to millions or billions for display. The final modeling cohort will exclude ineligible fund types.
   ],
   placement: auto,
   scope: "parent",
 ) <tab:sample-records>

 = Data Mining Problem

 The task is *binary classification*: for each eligible fund, use historical information available at a prediction date to estimate whether a *subsequent quarter* will have an unusually large *net investor outflow*. We plan to calculate a net flow measure from reported sales, reinvestments, and redemptions, after checking the sign conventions and completeness of these SEC fields.

 As an initial operational definition, let $R_(i,t)$ be total redemptions, $S_(i,t)$ sales, $I_(i,t)$ reinvestments, and $A_(i,t-1)$ the fund's net assets in the preceding reporting period, where $i$ identifies a fund, and $t$ is the current reporting quarter. We will calculate:

 $
   "Net outflow rate"_(i,t) = (R_(i,t) - S_(i,t) - I_(i,t)) / A_(i,t-1)
 $

 The outcome will be labeled *large outflow* if its positive outflow rate exceeds a high percentile (initially the 90th percentile) calculated *only from the training period*. Scaling by assets allows withdrawals to be compared across funds of different sizes. The exact threshold and treatment of missing or unusual flow values will be checked during data exploration and fixed before final test evaluation.

 = Proposed Methods

 == Data preparation

 We will join filing metadata and financial records, identify funds consistently across reporting periods, and verify which observations are mutual funds rather than Exchange-Traded Funds (ETFs). We will check missing values, fund closures, amendments, and repeated fund-quarter reports. The analysis will then arrange the usable records by fund and reporting quarter. Because SEC filings are published after the reporting period, we will use *filing dates* to verify when each predictor became publicly available and exclude or redefine forecast cases that would otherwise use future information.

 == Feature engineering

 Initial predictors will include fund size, recent net outflow rates, redemption rates, quarter-to-quarter asset changes, and short historical averages or changes in flow rates. These features are derived from the available financial and flow fields. We will include additional predictors, such as returns, only if the necessary data can be verified and aligned with the prediction date. All rolling features and transformations will use past observations only.

 == Classification models and baseline

 We will compare Logistic Regression (an interpretable linear classifier), Random Forest (a nonlinear tree ensemble), and XGBoost (gradient-boosted trees). To test whether these models add value, we will also include a simple baseline that ranks funds by their most recently available outflow rate. The objective is not to assume that a more complex model performs better, but to measure whether it improves predictions on unseen periods.

 = Evaluation and Meaningfulness

 We will split observations chronologically into training, validation, and test periods. The precise boundaries will be chosen after confirming available reporting dates and consecutive fund histories. Training data will define preprocessing parameters and the large-outflow threshold. Validation data will be used for hyperparameter selection and any model-score cutoff. The final test period will remain untouched until model choices are fixed. We will assess the timing of filing availability so that evaluation does not imply an early warning when the relevant outcome was already observable.

 We will report precision, recall, F1-score, and area under the precision--recall curve (PR-AUC), along with the number and proportion of large-outflow cases. These measures are suitable for evaluating a potentially imbalanced classification task. We will compare results against the historical-outflow baseline, examine confusion matrices and individual false positives and false negatives, and compare training and validation performance to investigate overfitting or underfitting.

 Finally, we will evaluate model performance separately for smaller and larger funds and for groups with different historical outflow rates. The groups will be defined using training-period information, and we will report group sizes so that apparent differences are not overinterpreted. These checks will help establish whether the predictions capture useful patterns rather than only reflecting fund size, class imbalance, or reporting artifacts.

 = Expected Outcomes

 The project aims to determine whether past SEC-reported fund characteristics and investor flows are informative about unusually large subsequent outflows, and whether nonlinear models offer an improvement over simple benchmarks. We expect to produce a comparison of predictive performance, interpretable summaries of important predictors, and an analysis of where predictions fail. 

 = AI Disclosure
*Codex* was used to assist with:
- Grammar and clarity of the written text
- Typst formatting 
- Data retrieval.

 = References

 #bibliography("refs.bib", style: "ieee")
