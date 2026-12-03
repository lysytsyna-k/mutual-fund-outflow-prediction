# Source code

- `download_hf_sec_nport.py`: download SEC N-PORT data from Hugging Face.
- `extract_sample_records.py`: extract reproducible sample records for the proposal.
- `preprocessing.py`: load the modeling dataset, create chronological splits, and preprocess predictors.
- `dummy_classifier.py`: run a simple baseline classifier.
- `update_ncen_classification.py`: append an official N-CEN archive to the compact fund classification data.

## Logistic Regression (`models/lr/`)

- `logistic_regression.py`: train the tuned model and evaluate it on validation data.
- `tune_logistic_regression.py`: tune model configurations with training-only cross-validation. Results are saved in `results/logistic_regression_cv.csv`.
- `logistic_regression_common.py`: shared model-building and scoring helpers.
