# Source code

- `data/download_hf_sec_nport.py`: download SEC N-PORT data from Hugging Face.
- `data/extract_sample_records.py`: extract reproducible sample records for the proposal.
- `models/preprocessing.py`: load the modeling dataset, create chronological splits, and preprocess predictors.
- `baselines/dummy_classifier.py`: run a simple baseline classifier.
- `baselines/historical_outflow_baseline.py`: evaluate historical outflow rates as a predictive baseline and save results in `results/baselines/`.
- `analysis/error_analysis.py`: align validation predictions and summarize classification errors.
- `analysis/feature_importance.py`: export permutation importance for fitted models and combine saved summaries.
- `data/update_ncen_classification.py`: append an official N-CEN archive to the compact fund classification data.

## Logistic Regression (`models/lr/`)

- `train_logistic_regression.py`: train the tuned model and evaluate it on validation data.
- `tune_logistic_regression.py`: tune model configurations with training-only cross-validation. Results are saved in `results/tuning/logistic_regression_cv.csv`.
- `logistic_regression_common.py`: shared model-building and scoring helpers.
