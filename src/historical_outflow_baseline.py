"""Evaluate historical outflow rates as a predictive baseline."""

from pathlib import Path

import pandas as pd
from src.models.common import load_evaluation_splits, classification_metrics, select_f1_threshold


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "historical_baseline"
VALIDATION_RESULTS_PATH = RESULTS_DIR / "historical_outflow_validation.csv"
PARAMETERS_PATH = RESULTS_DIR / "historical_outflow_parameters.csv"


def main() -> None:
    X_train, y_train, X_validation, y_validation = load_evaluation_splits()
    train_scores = X_train["current_outflow_rate"]
    validation_scores = X_validation["current_outflow_rate"]
    median_outflow = train_scores.median()
    train_scores = train_scores.fillna(median_outflow)
    validation_scores = validation_scores.fillna(median_outflow)
    threshold = select_f1_threshold(y_train, train_scores.to_numpy())
    train_metrics = classification_metrics(y_train, train_scores.to_numpy(), threshold)
    validation_metrics = classification_metrics(y_validation, validation_scores.to_numpy(), threshold)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([validation_metrics])
    summary.to_csv(VALIDATION_RESULTS_PATH, index=False)
    parameters = pd.DataFrame([{"median_outflow": median_outflow, "threshold": threshold}])
    parameters.to_csv(PARAMETERS_PATH, index=False)

    print(f"Training median: {median_outflow:.8g}")
    print(f"Training F1 threshold: {threshold:.8g}")
    print("\nTraining Metrics (In-Sample):")
    print(pd.DataFrame([train_metrics]).to_string(index=False, float_format="{:.4f}".format))
    print("\nValidation Metrics:")
    print(summary.to_string(index=False, float_format="{:.4f}".format))
    print(f"\nValidation results saved to: {VALIDATION_RESULTS_PATH}")
    print(f"Baseline parameters saved to: {PARAMETERS_PATH}")


if __name__ == "__main__":
    main()
