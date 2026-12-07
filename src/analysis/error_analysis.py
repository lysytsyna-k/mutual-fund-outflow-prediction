"""Analyze classification errors across tuned models using validation predictions."""

from pathlib import Path

import pandas as pd
from src.models.common import VALIDATION_ID_COLUMNS
from src.models.preprocessing import DATASET_PATH, SPLIT_COLUMN, TARGET_COLUMN


PROJECT_DIR = Path(__file__).resolve().parents[2]
PREDICTIONS_DIR = PROJECT_DIR / "results" / "predictions"
RESULTS_DIR = PROJECT_DIR / "results" / "error_analysis"


def index_validation_records(records: pd.DataFrame, source: str) -> pd.DataFrame:
    """Validate and index rows by series and report date."""
    identifiers = list(VALIDATION_ID_COLUMNS)
    missing_columns = [column for column in identifiers if column not in records.columns]
    if missing_columns:
        raise ValueError(f"{source} is missing identifier columns: {', '.join(missing_columns)}.")

    records = records.copy()
    records["REPORT_DATE"] = pd.to_datetime(records["REPORT_DATE"], errors="coerce")
    if records[identifiers].isna().any().any():
        raise ValueError(f"{source} contains null or invalid SERIES_ID or REPORT_DATE identifiers.")
    if records.duplicated(identifiers).any():
        raise ValueError(f"{source} contains duplicate SERIES_ID and REPORT_DATE pairs.")
    return records.set_index(identifiers, drop=False)


def load_validation_labels() -> pd.Series:
    """Load actual labels from the validation dataset."""
    validation = pd.read_parquet(DATASET_PATH, columns=[*VALIDATION_ID_COLUMNS, TARGET_COLUMN],
                                 filters=[(SPLIT_COLUMN, "==", "Validation")])
    return index_validation_records(validation, "Validation dataset")[TARGET_COLUMN]


def load_predictions(model_name: str, validation_labels: pd.Series) -> pd.DataFrame:
    """Load and align a model's predictions to the validation labels."""
    file_path = PREDICTIONS_DIR / f"{model_name}_validation_predictions.csv"
    predictions = pd.read_csv(file_path, dtype={"SERIES_ID": str})
    predictions = index_validation_records(predictions, file_path.name)

    missing = validation_labels.index.difference(predictions.index)
    extra = predictions.index.difference(validation_labels.index)
    if len(missing) or len(extra):
        raise ValueError(f"{file_path.name} has {len(missing)} missing and {len(extra)} extra "
                         "SERIES_ID and REPORT_DATE pairs compared with the validation dataset.")

    predictions = predictions.reindex(validation_labels.index)
    if "actual_label" not in predictions.columns:
        raise ValueError(f"{file_path.name} is missing the actual_label column.")
    if not predictions["actual_label"].eq(validation_labels).fillna(False).all():
        raise ValueError(f"{file_path.name} has actual labels that differ from the validation dataset.")
    return predictions.reset_index(drop=True)


def categorize_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Assign a classification outcome to each prediction."""
    results = predictions.copy()
    actual = results["actual_label"]
    predicted = results["predicted_label"]
    results.loc[(actual == 1) & (predicted == 1), "outcome"] = "TP"
    results.loc[(actual == 0) & (predicted == 0), "outcome"] = "TN"
    results.loc[(actual == 0) & (predicted == 1), "outcome"] = "FP"
    results.loc[(actual == 1) & (predicted == 0), "outcome"] = "FN"
    return results


def summarize_errors(results: pd.DataFrame, model_name: str) -> dict:
    """Calculate classification outcome counts and error rates."""
    counts = results["outcome"].value_counts()
    tp = counts.get("TP", 0)
    tn = counts.get("TN", 0)
    fp = counts.get("FP", 0)
    fn = counts.get("FN", 0)
    total = len(results)

    return {
        "model": model_name,
        "total_records": total,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "total_errors": fp + fn,
        "error_rate": (fp + fn) / total,
        "false_positive_rate": fp / (fp + tn),
        "false_negative_rate": fn / (fn + tp)}


def summarize_error_features(results: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Export median feature values and differences by outcome."""
    features = ["NET_ASSETS", "asset_growth_rate", "current_outflow_rate", "current_redemption_rate",
                "prior_outflow_rate", "mean_outflow_rate_3q", "outflow_rate_volatility_3q",
                "observed_outflow_streak"]

    summary = results.groupby("outcome")[features].median().T
    summary = summary.reindex(columns=["TN", "FP", "TP", "FN"])
    summary["FP_minus_TN"] = summary["FP"] - summary["TN"]
    summary["FN_minus_TP"] = summary["FN"] - summary["TP"]
    summary.index.name = "feature"
    summary.to_csv(RESULTS_DIR / f"{model_name}_error_feature_summary.csv")
    return summary


def summarize_missing_features(results: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Export missing feature proportions and differences by outcome."""
    excluded_columns = [*VALIDATION_ID_COLUMNS, "actual_label", "predicted_label",
                        "predicted_probability", "threshold", "outcome"]

    features = results.columns.difference(excluded_columns)
    missing = results[features].isna()
    summary = missing.groupby(results["outcome"]).mean().T
    summary = summary.reindex(columns=["TN", "FP", "TP", "FN"])
    summary["FP_minus_TN"] = summary["FP"] - summary["TN"]
    summary["FN_minus_TP"] = summary["FN"] - summary["TP"]
    summary.index.name = "feature"
    summary.to_csv(RESULTS_DIR / f"{model_name}_missing_feature_summary.csv")
    return summary


def compare_model_errors(model_results: dict) -> pd.DataFrame:
    """Export per-record outcomes and summarize shared errors."""
    first_model = next(iter(model_results.values()))
    comparison = first_model[[*VALIDATION_ID_COLUMNS, "actual_label"]].copy()

    for model_name, results in model_results.items():
        outcomes = results[[*VALIDATION_ID_COLUMNS, "outcome"]].rename(columns={"outcome": model_name})
        comparison = comparison.merge(outcomes, on=list(VALIDATION_ID_COLUMNS), how="left", validate="one_to_one")

    outcomes = comparison[list(model_results)]
    if outcomes.isna().any().any():
        raise ValueError("Prediction records do not align across models.")

    comparison["models_incorrect"] = outcomes.isin(["FP", "FN"]).sum(axis=1)
    comparison.to_csv(RESULTS_DIR / "cross_model_error_comparison.csv", index=False)

    summary = (comparison["models_incorrect"].value_counts().reindex([0, 1, 2, 3], fill_value=0)
               .sort_index().rename_axis("models_incorrect").reset_index(name="record_count"))
    summary["proportion"] = summary["record_count"] / len(comparison)
    summary.to_csv(RESULTS_DIR / "cross_model_error_summary.csv", index=False)
    return summary


def main() -> None:
    """Run error analysis for the three tuned models."""
    models = ["random_forest", "decision_tree", "logistic_regression"]
    validation_labels = load_validation_labels()
    predictions_by_model = {model_name: load_predictions(model_name, validation_labels) for model_name in models}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    error_summaries = []
    model_results = {}

    for model_name, predictions in predictions_by_model.items():
        print(f"\nAnalyzing {model_name}...")
        results = categorize_predictions(predictions)
        model_results[model_name] = results
        error_summaries.append(summarize_errors(results, model_name))
        summarize_error_features(results, model_name)
        summarize_missing_features(results, model_name)

    error_summary = pd.DataFrame(error_summaries)
    error_summary.to_csv(RESULTS_DIR / "classification_error_summary.csv", index=False)
    cross_model_summary = compare_model_errors(model_results)

    print("\nClassification Error Summary:")
    print(error_summary.to_string(index=False, float_format="{:.4f}".format))
    print("\nCross-Model Error Summary:")
    print(cross_model_summary.to_string(index=False, float_format="{:.4f}".format))
    print(f"\nError analysis results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
