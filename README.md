# Mutual Fund Outflow Prediction
**CS6220 Data Mining | Northeastern University**

We use fund characteristics and past investor flows to predict large net outflows for U.S. mutual funds next quarter. The cutoff is the 90th percentile of next-quarter outflow rates in the training data.

- N-PORT provides fund and flow data for 2023–2025. [SEC N-PORT](https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets) · [Hugging Face mirror](https://huggingface.co/datasets/trader298/sec-nport)
- N-CEN provides fund classifications used to identify potential traditional mutual funds and exclude ETFs. [SEC N-CEN](https://www.sec.gov/data-research/sec-markets-data/form-n-cen-data-sets)

## Setup

Use Python 3.14 and run commands from the repository root.

```powershell
python -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
python -m pip install marimo==0.25.2 duckdb numpy pandas pyarrow scikit-learn==1.9.1 huggingface-hub==0.36.0
```

On macOS or Linux, use `python3.14 -m venv .venv` and `source .venv/bin/activate` for the first two lines.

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

**Team** — Kateryna Lysytsyna, Maximillian Kildon, and Jenny Morgan

**License** — [MIT License](LICENSE)
