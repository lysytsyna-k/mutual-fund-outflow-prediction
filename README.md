# Mutual Fund Outflow Prediction

## Project overview

This CS6220 Data Mining project predicts which U.S. mutual funds will have large net outflows next quarter. The cutoff is the 90th percentile of next-quarter outflow rates in the training data.

- [SEC Form N-PORT](https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets) provides 2023–2025 fund and flow data. The download script uses the [Hugging Face Parquet mirror](https://huggingface.co/datasets/trader298/sec-nport).
- [SEC Form N-CEN](https://www.sec.gov/data-research/sec-markets-data/form-n-cen-data-sets) provides fund classifications used to identify traditional mutual funds and exclude ETFs.

## Setup

Install Python 3.14, make sure it is available on PATH, and run the commands from the repository root.

**Windows (PowerShell)**

```powershell
python --version
python -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
python -m pip install -r requirements.txt
```

**macOS or Linux**

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce results

Raw SEC data is not included, but the compact processed dataset (`data/processed/modeling_dataset.parquet`) is provided for reproducibility. The tuning results (`results/tuning/`) are also included. Use a separate clone if you want to keep your local results intact. These commands refresh outputs under `results/`.

Random Forest training, model diagnostics, and bias–variance analysis can be computationally expensive.

```bash
python -m src.models.preprocessing
python -m src.baselines.dummy_classifier
python -m src.baselines.historical_outflow_baseline
python -m src.models.lr.train_logistic_regression
python -m src.models.dt.train_decision_tree
python -m src.models.rf.train_random_forest
python -m src.analysis.model_diagnostics
python -m src.analysis.bias_variance_analysis
python -m src.analysis.feature_importance
python -m src.analysis.error_analysis
```

Final evaluation refuses to overwrite its two Git-tracked outputs. Move both files into a new backup directory before running it. If the directory already exists, choose another name.

**Windows (PowerShell)**

```powershell
if (New-Item -ItemType Directory -Path evaluation-backup -ErrorAction Stop) {
    Move-Item -LiteralPath results/analysis/final_evaluation_metrics.csv, results/predictions/final_test_predictions.csv -Destination evaluation-backup -ErrorAction Stop
}
```

**macOS or Linux**

```bash
mkdir evaluation-backup &&
  mv results/analysis/final_evaluation_metrics.csv results/predictions/final_test_predictions.csv evaluation-backup/
```

Once both files are backed up, run:

```bash
python -m src.analysis.final_evaluation
```

The script verifies the validation results before evaluating the test set and saves both outputs to their original paths.

## Optional: Rebuild the dataset

Download the raw N-PORT files. The N-CEN classification file is included at `data/processed/ncen_fund_classification.parquet`.

```bash
python -m src.data.download_hf_sec_nport
python -m marimo edit notebooks/02_data_preparation.py
```

Run all cells to export the candidate filings, then close the notebook server and open the feature engineering notebook. Run all cells to export the modeling dataset.

```bash
python -m marimo edit notebooks/03_feature_engineering.py
```

The report data tables are included in `results/data_summary/`. To refresh them after rebuilding the dataset, run:

```bash
python -m notebooks.03_feature_engineering --export-split-summary
python -m notebooks.02_data_preparation --export-dataset-summary
python -m src.data.extract_sample_records --report
```

## Optional: Rerun hyperparameter tuning

These experiments can be computationally expensive and update CSVs under `results/tuning/`.

```bash
python -m src.models.lr.tune_logistic_regression
python -m src.models.dt.tune_decision_tree
python -m src.models.rf.tune_random_forest
```

Logistic Regression and Random Forest tuning can resume from their saved tuning CSVs. To restart Logistic Regression tuning from scratch, use `python -m src.models.lr.tune_logistic_regression --restart`. To run the separate random forest tree-count stability experiment, use `python -m src.models.rf.tune_random_forest --stability`.

## Report and presentation

- [Final report](reports/mutual_fund_outflow_report.pdf)
- [Presentation](reports/slides.pdf)

Install Typst. The first build may need internet access to fetch Typst packages. Compile from the repository root.

```bash
typst compile --root . reports/mutual_fund_outflow_report.typ
typst compile --root . reports/slides.typ
```

## Team and license

Kateryna Lysytsyna and Maximillian Kildon. [MIT License](LICENSE).
