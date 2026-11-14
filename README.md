# Mutual Fund Outflow Prediction

Project goal: predict which U.S. mutual funds are likely to experience unusually large investor outflows in the next quarter by combining SEC Form N-PORT portfolio holdings with fund-level risk, flow, and market context signals.

## Project overview

This repository is structured as a research and modeling project for forecasting outflows in the U.S. mutual fund industry. The main objective is to build a repeatable pipeline that turns regulatory and market data into a prediction problem with clear performance metrics and interpretable features.

The target variable is a fund-quarter outflow signal, such as a large negative net flow relative to assets under management or a percentile-based outflow event. The model can then be used for risk monitoring, investor communications, or portfolio strategy analysis.

## Repository structure

```text
mutual-fund-outflow-prediction/
├── LICENSE
├── README.md
├── data/
│   ├── README.md
│   ├── dataset_manifest.csv
│   ├── raw/
│   │   └── README.md
│   └── processed/
│       └── README.md
├── notebooks/
│   └── README.md
├── src/
│   ├── README.md
│   ├── data_ingestion.py
│   ├── feature_engineering.py
│   ├── modeling.py
│   └── evaluation.py
├── proposal/
│   └── mutual_fund_outflow_proposal.typ
└── reports/
    └── README.md
```

## Planned workflow

1. Data acquisition from SEC and market sources.
2. Cleaning and harmonization of fund identifiers, timestamps, and asset-level records.
3. Feature construction from holdings, flow history, liquidity, turnover, and style exposures.
4. Label generation for large outflow events.
5. Model training with baseline and tree-based or gradient boosting approaches.
6. Evaluation using precision-at-k, AUC, calibration, and business-oriented thresholds.
7. Documentation and final report drafting.

## Data sources

This project relies primarily on public and regulated financial datasets, including:

- SEC Form N-PORT filings for mutual fund portfolio holdings and public fund attributes.
- CRSP/Center for Research in Security Prices for market, return, style, and fund metadata.
- Morningstar or similar fund-level fund characteristics for category, expense ratio, and product context.
- Optional macro and market variables such as realized volatility and Treasury yields.

Note: raw data files are not stored in this repository by default because the source datasets are often large, versioned, and subject to licensing or access constraints.

## Setup and development

Create a Python environment and install the core dependencies for data work:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

Recommended usage pattern:

```bash
# 1. Download or place raw source files into data/raw/
# 2. Run preprocessing scripts in src/
# 3. Store engineered features in data/processed/
# 4. Use notebooks/ for exploratory analysis and model iteration
```

## Inputs and outputs

- Raw data are stored under `data/raw/`.
- Processed tables and engineered features live under `data/processed/`.
- Notebook experiments are organized under `notebooks/`.
- Reusable modeling logic lives under `src/`.
- The project proposal is stored under `proposal/`.

## Expected modeling targets

The project can frame the prediction task in several ways:

- Binary classification: fund experiences an extreme outflow event in next quarter.
- Regression: forecast next-quarter outflow amount or percentage.
- Ranking: identify top-risk funds within a given quarter.

The emphasis should remain on out-of-sample generalization and interpretability because the decisions are financially meaningful.

## Deliverables

- A reproducible data pipeline.
- A benchmark model and improved model candidates.
- Feature importance and error analysis.
- A written project proposal and final analysis report.

## License

This project is released under the MIT License; see [LICENSE](LICENSE).
