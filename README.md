# Mutual Fund Outflow Prediction
**CS6220 Data Mining | Northeastern University**

We use fund characteristics and past investor flows to predict large net outflows for U.S. mutual funds next quarter. The cutoff is the 90th percentile of next-quarter outflow rates in the training data.

- N-PORT provides fund and flow data for 2023–2025. [SEC N-PORT](https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets) · [Hugging Face mirror](https://huggingface.co/datasets/trader298/sec-nport)
- N-CEN provides fund classifications used to identify potential traditional mutual funds and exclude ETFs. [SEC N-CEN](https://www.sec.gov/data-research/sec-markets-data/form-n-cen-data-sets)

## Setup

Use Python 3.14 and run commands from the repository root.

### Windows (PowerShell)

```powershell
python -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
python -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Quick start

The prepared dataset is included at `data/processed/modeling_dataset.parquet`. After setup, run:

```text
python src/preprocessing.py
python src/dummy_classifier.py
python -m src.models.lr.logistic_regression
```

Logistic Regression uses the included `results/logistic_regression_cv.csv`. To rerun tuning, use `python -m src.models.lr.tune_logistic_regression`.

## Full workflow

1. Download N-PORT with `python src/download_hf_sec_nport.py`.
2. Run `python -m marimo edit notebooks/02_data_preparation.py` and execute all cells to export the candidate filings.
3. Run `python -m marimo edit notebooks/03_feature_engineering.py` and execute all cells to generate `data/processed/modeling_dataset.parquet`.
4. Run the Quick start commands.
5. Run `python src/historical_outflow_baseline.py` to evaluate the historical outflow baseline.
6. Run `python -m src.feature_importance` to calculate permutation feature importance for all three models and generate individual and combined visualizations.
7. Run `python -m src.generate_predictions` to generate and save record-level validation predictions for the tuned Random Forest, Decision Tree, and Logistic Regression models. These predictions are used for downstream error and subgroup analysis.
8. Run `python -m src.error_analysis` to analyze classification errors across all three models, including confusion matrices, feature distributions, missing feature values, and cross-model error comparisons.

**Team** — Kateryna Lysytsyna, Maximillian Kildon, and Jenny Morgan

**License** — [MIT License](LICENSE)
