"""Reproduce validation results before evaluating the saved test split.

Use `py -m src.analysis.final_evaluation` to run.
Outputs are saved to results/analysis/ and results/predictions/."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix
from src.baselines import dummy_classifier, historical_outflow_baseline
from src.models.common import (PREDICTIONS_DIR, VALIDATION_ID_COLUMNS, fit_model, label_metrics,
                               load_evaluation_splits, load_training_data, predict_probabilities, ranking_metrics)
from src.models.dt import train_decision_tree as dt
from src.models.lr import train_logistic_regression as lr
from src.models.preprocessing import DATASET_PATH, PREDICTOR_COLUMNS, SPLIT_COLUMN, TARGET_COLUMN
from src.models.rf import train_random_forest as rf


METRICS_PATH = PREDICTIONS_DIR.parent / "analysis" / "final_evaluation_metrics.csv"
TEST_PREDICTIONS_PATH = PREDICTIONS_DIR / "final_test_predictions.csv"
EXPECTED_TEST_SIZE = 7658
VALIDATION_TOLERANCE = 1e-8
METRIC_COLUMNS = ["Average Precision", "ROC-AUC", "Precision", "Recall", "F1"]
ID_COLUMNS = list(VALIDATION_ID_COLUMNS)


def load_test_split() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Read only the saved test rows and fields needed for scoring."""
    columns = [*PREDICTOR_COLUMNS, TARGET_COLUMN, *ID_COLUMNS]
    data = pd.read_parquet(DATASET_PATH, columns=columns, filters=[(SPLIT_COLUMN, "==", "Test")])
    if len(data) != EXPECTED_TEST_SIZE:
        raise ValueError(f"Expected {EXPECTED_TEST_SIZE:,} test observations, found {len(data):,}.")
    identifiers = data[ID_COLUMNS]
    if identifiers.isna().any().any() or identifiers.duplicated().any():
        raise ValueError("Test SERIES_ID and REPORT_DATE pairs must be non-null and unique.")
    predictors = data[list(PREDICTOR_COLUMNS)].apply(pd.to_numeric, errors="raise")
    return predictors, data[TARGET_COLUMN], identifiers


def evaluate_split(split: str, predictors: pd.DataFrame, targets: pd.Series, identifiers: pd.DataFrame,
                   models: dict[str, tuple[BaseEstimator | None, float | None]],
                   median_outflow: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the fitted methods on the same ordered records."""
    if not (predictors.index.equals(targets.index) and predictors.index.equals(identifiers.index)):
        raise ValueError(f"{split} predictors, targets, and identifiers are misaligned.")
    if not targets.isin([0, 1]).all():
        raise ValueError(f"{split} targets must be binary.")

    metric_rows = []
    prediction_frames = []
    for name, (model, threshold) in models.items():
        if model is None:
            scores = predictors["current_outflow_rate"].fillna(median_outflow).to_numpy()
            score_type = "outflow_rate"
        else:
            scores = predict_probabilities(model, predictors)
            score_type = "positive_class_probability"
        if threshold is None:
            predicted = model.predict(predictors)
            decision_rule = "predict"
        else:
            predicted = (scores >= threshold).astype(int)
            decision_rule = "score >= threshold"
        if scores.shape != (len(targets),) or predicted.shape != scores.shape or not np.isfinite(scores).all():
            raise ValueError(f"{name} produced invalid or misaligned {split} predictions.")
        if model is not None and ((scores < 0) | (scores > 1)).any():
            raise ValueError(f"{name} produced positive-class probabilities outside [0, 1] on {split}.")

        counts = confusion_matrix(targets, predicted, labels=[0, 1])
        if counts.sum() != len(targets):
            raise ValueError(f"{name} confusion counts do not cover all {split} observations.")
        tn, fp, fn, tp = counts.ravel()
        metric_rows.append({"model": name, "split": split, "n_observations": len(targets),
                            "positive_prevalence": targets.mean(), "decision_rule": decision_rule,
                            "threshold": threshold, **ranking_metrics(targets, scores),
                            **label_metrics(targets, predicted), "tn": tn, "fp": fp, "fn": fn, "tp": tp})
        prediction_frames.append(identifiers.assign(model=name, actual_label=targets.to_numpy(),
                                                    predicted_label=predicted, score=scores,
                                                    score_type=score_type, threshold=threshold))
    return pd.DataFrame(metric_rows), pd.concat(prediction_frames, ignore_index=True)


def verify_validation(metrics: pd.DataFrame, reference_paths: dict[str, Path]) -> None:
    """Require all 25 saved validation metrics to reproduce."""
    discrepancies = []
    checks = 0
    for model, path in reference_paths.items():
        saved = pd.read_csv(path)[METRIC_COLUMNS]
        actual = metrics.loc[metrics["model"] == model, METRIC_COLUMNS]
        if len(saved) != 1 or len(actual) != 1:
            raise ValueError(f"Expected one saved and one reproduced validation row for {model}.")
        for metric in METRIC_COLUMNS:
            expected = saved[metric].iloc[0]
            reproduced = actual[metric].iloc[0]
            checks += 1
            if not np.isfinite(expected) or not np.isclose(reproduced, expected, atol=VALIDATION_TOLERANCE, rtol=0):
                discrepancies.append(f"{model}, {metric}: saved {expected:.12g}, reproduced {reproduced:.12g}")
    if checks != 25 or discrepancies:
        detail = "\n".join(discrepancies)
        raise ValueError(f"Validation reproduction failed ({checks - len(discrepancies)}/{checks} matched, "
                         f"25 required).\n{detail}")
    print(f"All {checks} validation scores match within {VALIDATION_TOLERANCE:g}.")


def main() -> None:
    for path in (METRICS_PATH, TEST_PREDICTIONS_PATH):
        if path.exists():
            raise FileExistsError(f"Final evaluation output already exists: {path}")

    training_data = load_training_data()
    X_train, y_train, X_validation, y_validation, validation_ids = load_evaluation_splits(include_identifiers=True)
    model_trainers = (("logistic_regression", lr.train_logistic_regression, lr.VALIDATION_RESULTS_PATH),
                      ("decision_tree", dt.train_decision_tree, dt.VALIDATION_RESULTS_PATH),
                      ("random_forest", rf.train_random_forest, rf.VALIDATION_RESULTS_PATH))
    models = {}
    reference_paths = {}
    for name, train, reference_path in model_trainers:
        path = PREDICTIONS_DIR / f"{name}_validation_predictions.csv"
        thresholds = pd.read_csv(path, usecols=["threshold"], dtype=str)["threshold"].unique()
        if len(thresholds) != 1 or not np.isfinite(float(thresholds[0])):
            raise ValueError(f"Expected one finite saved threshold for {name}.")
        model, _ = train(training_data, X_train, y_train, calculate_threshold=False)
        models[name] = (model, float(thresholds[0]))
        reference_paths[name] = reference_path

    dummy = DummyClassifier(strategy="prior")
    fit_model(dummy, X_train, y_train)
    models["dummy_classifier"] = (dummy, None)
    reference_paths["dummy_classifier"] = dummy_classifier.VALIDATION_RESULTS_PATH

    parameters = pd.read_csv(historical_outflow_baseline.PARAMETERS_PATH, dtype=str)
    if len(parameters) != 1:
        raise ValueError("Expected one saved parameter row for the historical baseline.")
    median_outflow, threshold = parameters.loc[:, ["median_outflow", "threshold"]].iloc[0].astype(float)
    if not np.isfinite([median_outflow, threshold]).all():
        raise ValueError("The historical baseline median and threshold must be finite.")
    models["historical_outflow"] = (None, threshold)
    reference_paths["historical_outflow"] = historical_outflow_baseline.VALIDATION_RESULTS_PATH

    validation_metrics, _ = evaluate_split("validation", X_validation, y_validation, validation_ids,
                                           models, median_outflow)
    verify_validation(validation_metrics, reference_paths)

    X_test, y_test, test_ids = load_test_split()
    test_metrics, predictions = evaluate_split("test", X_test, y_test, test_ids, models, median_outflow)
    expected_ids = test_ids.reset_index(drop=True)
    records_by_model = predictions.groupby("model", sort=False)[ID_COLUMNS]
    if set(records_by_model.groups) != set(models) or any(
        not records.reset_index(drop=True).equals(expected_ids) for _, records in records_by_models):
        raise ValueError("All methods must be evaluated on the same ordered test records.")

    metrics = pd.concat([validation_metrics, test_metrics], ignore_index=True)
    comparison = test_metrics.set_index("model")[METRIC_COLUMNS] - validation_metrics.set_index("model")[METRIC_COLUMNS]
    print("\nTest minus validation:")
    print(comparison.to_string(float_format="{:+.6f}".format))
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_PATH, index=False, mode="x")
    predictions.to_csv(TEST_PREDICTIONS_PATH, index=False, mode="x")


if __name__ == "__main__":
    main()