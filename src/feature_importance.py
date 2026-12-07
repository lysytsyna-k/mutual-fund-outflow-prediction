"""Evaluate fitted models using permutation importance."""

from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from src.models.common import RANDOM_STATE


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "feature_importance"


def calculate_feature_importance(pipeline: Pipeline, X_validation: pd.DataFrame, y_validation: pd.Series) -> pd.DataFrame:
    """Rank features by the decrease in validation average precision."""
    print("Calculating permutation importance...")
    importance = permutation_importance(pipeline, X_validation, y_validation, scoring="average_precision",
                                       n_repeats=10, random_state=RANDOM_STATE)
    print("Permutation importance complete.")
    results = pd.DataFrame({"feature": X_validation.columns, "importance_mean": importance.importances_mean,
                            "importance_std": importance.importances_std})
    return results.sort_values(by="importance_mean", ascending=False).reset_index(drop=True)


def save_feature_importance(pipeline: Pipeline, X_validation: pd.DataFrame, y_validation: pd.Series,
                            model_name: str) -> None:
    """Export permutation importance for a fitted pipeline."""
    results = calculate_feature_importance(pipeline, X_validation, y_validation)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_DIR / f"{model_name}_feature_importance.csv", index=False)
    print(results.to_string(index=False))


def save_combined_feature_importance() -> None:
    """Combine saved importance scores and rank features by their mean."""
    rf = pd.read_csv(RESULTS_DIR / "random_forest_feature_importance.csv")
    dt = pd.read_csv(RESULTS_DIR / "decision_tree_feature_importance.csv")
    lr = pd.read_csv(RESULTS_DIR / "logistic_regression_feature_importance.csv")
    rf = rf.set_index("feature")["importance_mean"]
    dt = dt.set_index("feature")["importance_mean"]
    lr = lr.set_index("feature")["importance_mean"]
    combined = pd.DataFrame({"Random Forest": rf, "Decision Tree": dt, "Logistic Regression": lr})
    combined["mean_importance"] = combined.mean(axis=1)
    combined = combined.sort_values("mean_importance").drop(columns="mean_importance")
    combined.to_csv(RESULTS_DIR / "combined_feature_importance.csv")


if __name__ == "__main__":
    save_combined_feature_importance()
