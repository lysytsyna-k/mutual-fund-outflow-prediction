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
python -m src.models.preprocessing
python -m src.baselines.dummy_classifier
python -m src.models.lr.train_logistic_regression
```

Logistic Regression uses the included `results/tuning/logistic_regression_cv.csv`. To rerun tuning, use `python -m src.models.lr.tune_logistic_regression`.

To run only the Random Forest tree-count stability experiment, use `python -m src.models.rf.tune_random_forest --stability`. It compares CV average precision and changes in predicted probabilities at 100, 200, 300, and 500 trees across four chronological training folds and three seeds. Results are saved in `results/tuning/random_forest_tree_count_stability.csv`.

Run `python -m src.analysis.bias_variance_analysis` to compare prediction variance, squared bias proxies, and average Brier scores for the three tuned models. The analysis uses paired fund-level bootstrap samples and the saved validation split. It writes final estimates to `results/analysis/bias_variance_summary.csv` and checkpoint changes to `results/analysis/bias_variance_convergence.csv`.

Each model command reports validation metrics and uses the same fitted pipeline to save record-level predictions in `results/predictions/` and permutation importance in `results/feature_importance/`. Decision Tree and Random Forest also save their validation metrics in `results/validation/`. Model tuning scripts save their CSVs in `results/tuning/`.

## Final held-out evaluation

Run `python -m src.analysis.final_evaluation` to fit the selected models on the original training split and evaluate them alongside both baselines. The script opens the saved test split only after all 25 validation metrics match the saved results within an absolute tolerance of `1e-8`.

The three tuned models use the thresholds saved with their validation predictions. Historical Outflow uses its saved training median and threshold. The Dummy Classifier uses its original prediction rule.

- `results/analysis/final_evaluation_metrics.csv` contains validation and test metrics and confusion counts.
- `results/predictions/final_test_predictions.csv` contains record-level test scores and predicted labels for all five methods.

## Full workflow

1. Download N-PORT with `python src/data/download_hf_sec_nport.py`.
2. Run `python -m marimo edit notebooks/02_data_preparation.py` and execute all cells to export the candidate filings.
3. Run `python -m marimo edit notebooks/03_feature_engineering.py` and execute all cells to generate `data/processed/modeling_dataset.parquet`.
4. Run `python -m src.models.preprocessing` and `python -m src.baselines.dummy_classifier`.
5. Run `python -m src.baselines.historical_outflow_baseline` to evaluate the historical outflow baseline and save its metrics and parameters in `results/baselines/`.
6. Run `python -m src.models.lr.train_logistic_regression`, `python -m src.models.dt.train_decision_tree`, and `python -m src.models.rf.train_random_forest`. Each command selects its threshold from chronological out-of-fold predictions and fits one final pipeline for the validation outputs.
7. After all three model runs, run `python -m src.analysis.feature_importance` to combine the saved permutation importance summaries into one CSV.
8. Run `python -m src.analysis.error_analysis` to align the saved predictions by `SERIES_ID` and `REPORT_DATE` and export classification error, feature, missingness, and cross-model summaries.

## Report data exports

Run these commands from the repository root to refresh the report tables:

- `python notebooks/03_feature_engineering.py --export-split-summary` writes `reports/dataset_splits.csv` from the saved modeling Parquet.
- `python -m src.data.extract_sample_records --report` writes `reports/sample_records.csv` from the downloaded SEC N-PORT filings.

**Team** — Kateryna Lysytsyna, Maximillian Kildon, and Jenny Morgan

**License** — [MIT License](LICENSE)
