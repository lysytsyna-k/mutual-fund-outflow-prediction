
# Mutual Fund Outflow Prediction

**CS6220 Data Mining | Northeastern University**

## Project Overview

This project investigates whether historical mutual fund characteristics and investor flows can help predict unusually large net investor outflows in the following quarter. Large withdrawals can create liquidity challenges for mutual funds and affect portfolio management decisions. Our goal is to explore whether publicly available financial data can help identify funds at higher risk of experiencing these events. We approach this as a **binary classification problem**, predicting whether a fund will experience an unusually large net outflow in a subsequent quarter.

## Dataset
We use SEC Form N-PORT data from 2023–2025, downloaded from a public Hugging Face mirror.

**Sources:**
- [SEC Form N-PORT](https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets)
- [Hugging Face dataset](https://huggingface.co/datasets/trader298/sec-nport)

The two main tables are:

- `FUND_REPORTED_INFO`: Fund assets, investor sales, redemptions, and reinvestments.
- `SUBMISSION`: Filing dates, reporting periods, and submission information.

The tables are joined using `ACCESSION_NUMBER`.

### Initial Data Summary
The downloaded files contain:

| Table | Records | Columns |
|---|---:|---:|
| FUND_REPORTED_INFO | 156,083 | 49 |
| SUBMISSION | 156,083 | 9 |

The column counts include year and quarter partition fields.
These are filing records, not distinct mutual funds. The final dataset will be filtered to identify eligible mutual funds, exclude ETFs, and handle amended or duplicate reporting periods.

See [data/README.md](data/README.md) for more information.

## Proposed Methodology

### 1. Data Preparation

- Explore and clean the SEC data.
- Join the relevant tables.
- Identify individual funds across reporting periods.
- Check missing values, duplicate records, and filing dates.

### 2. Feature Engineering

We plan to investigate features such as:

- Fund size and asset growth
- Historical net investor flows
- Redemption rates
- Changes in investor flows over time

### 3. Prediction
We will define unusually large net outflows relative to fund size, using a threshold determined from the training data.

We plan to compare:
- Logistic Regression
- Random Forest
- XGBoost
- A simple historical-outflow baseline

### 4. Evaluation
We will use chronological training, validation, and test sets to avoid using future information.

Evaluation will include:

- Precision, recall, F1-score, and PR-AUC
- Overfitting and underfitting analysis
- Performance comparisons across fund groups
- Examination of incorrect predictions

### 5. Visualization
We will create charts to explain model performance and important patterns. If time permits, we may also develop a Power BI dashboard.

## Repository Structure

```text
data/        Downloaded data and documentation
notebooks/   Exploratory analysis
src/         Python scripts
proposal/    Typst proposal and references
reports/     Final project reports
```

Raw and processed datasets are excluded from Git to avoid uploading large files.

## Current Progress

- [x] Research question selected
- [x] Initial SEC N-PORT data downloaded
- [x] Data availability and basic quality inspected
- [x] Project proposal prepared
- [x] Complete exploratory data analysis
- [x] Identify eligible funds and prepare the modeling data
- [x] Engineer predictive features
- [ ] Train and tune models
- [ ] Evaluate and interpret results
- [ ] Prepare final report and presentation

## Project Proposal

The proposal source is available at:

[proposal/mutual_fund_outflow_proposal.typ](proposal/mutual_fund_outflow_proposal.typ)

## Team

- Kateryna Lysytsyna
- Maximillian Kildon
- Jenny Morgan

## License

This project is licensed under the MIT License.
