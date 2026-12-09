"""Shared model preprocessing, chronological validation, and scoring."""

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from src.models.preprocessing import DATASET_PATH, PREDICTOR_COLUMNS, SPLIT_COLUMN, TARGET_COLUMN, build_preprocessor


RANDOM_STATE = 42
FOLD_COUNT = 4
OUTCOME_COLUMN = "next_net_outflow_rate"
OUTFLOW_QUANTILE = 0.90
PREDICTIONS_DIR = Path(__file__).resolve().parents[2] / "results" / "predictions"
VALIDATION_ID_COLUMNS = ("SERIES_ID", "REPORT_DATE")


def build_pipeline(model: BaseEstimator, model_step_name: str, clip_ratios: bool = False) -> Pipeline:
    """Pair the estimator with the shared preprocessor."""
    preprocessor = build_preprocessor(clip_ratios=clip_ratios)
    steps = [("preprocessing", preprocessor), (model_step_name, model)]
    return Pipeline(steps)


def fit_model(model: BaseEstimator, X_train: pd.DataFrame, y_train: pd.Series) -> None:
    """Fit on training rows with convergence warnings enabled."""
    with warnings.catch_warnings():
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_train, y_train)


def predict_probabilities(model: BaseEstimator, X_score: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities from a fitted model."""
    probabilities = model.predict_proba(X_score)
    positive_class = model.classes_ == 1
    return probabilities[:, positive_class].ravel()


def save_validation_predictions(model_name: str, X_validation: pd.DataFrame, y_validation: pd.Series,
                                probabilities: np.ndarray, threshold: float, identifiers: pd.DataFrame) -> None:
    """Export record-level validation predictions for error analysis."""
    results = pd.concat([identifiers, X_validation], axis=1)
    results["actual_label"] = y_validation.to_numpy()
    results["predicted_label"] = (probabilities >= threshold).astype(int)
    results["predicted_probability"] = probabilities
    results["threshold"] = threshold

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PREDICTIONS_DIR / f"{model_name}_validation_predictions.csv"
    results.to_csv(output_path, index=False)
    print(f"\nPredictions saved to: {output_path}")
    print(f"Records saved: {len(results)}")


def fit_predict_probabilities(model: BaseEstimator, X_train: pd.DataFrame, y_train: pd.Series, X_score: pd.DataFrame) -> np.ndarray:
    """Fit on training rows and predict positive-class probabilities."""
    fit_model(model, X_train, y_train)
    return predict_probabilities(model, X_score)


def ranking_metrics(y: pd.Series, probabilities: np.ndarray) -> dict:
    """Calculate Average Precision and ROC-AUC."""
    return {"Average Precision": average_precision_score(y, probabilities), "ROC-AUC": roc_auc_score(y, probabilities)}


def label_metrics(y: pd.Series, predictions: np.ndarray) -> dict:
    """Calculate metrics from predicted class labels."""
    return {"Precision": precision_score(y, predictions, zero_division=0),
            "Recall": recall_score(y, predictions, zero_division=0),
            "F1": f1_score(y, predictions, zero_division=0)}


def classification_metrics(y: pd.Series, probabilities: np.ndarray, threshold: float) -> dict:
    """Calculate ranking and threshold-based classification metrics."""
    return {**ranking_metrics(y, probabilities), **label_metrics(y, probabilities >= threshold)}


def chronological_folds(data: pd.DataFrame) -> list:
    """Split by reporting quarter using only available training outcomes."""
    report_dates = pd.to_datetime(data["REPORT_DATE"])
    quarters = report_dates.dt.to_period("Q")
    filing_dates = pd.to_datetime(data["FILING_DATE"])
    outcome_dates = pd.to_datetime(data["next_filing_date"])
    outflows = data[OUTCOME_COLUMN]
    folds = []
    for quarter in sorted(quarters.unique())[1:]:
        validation_rows = quarters == quarter
        first_validation_filing = filing_dates[validation_rows].min()
        training_rows = ((quarters < quarter) & (filing_dates < first_validation_filing)
                         & (outcome_dates < first_validation_filing))
        training_outflows = outflows[training_rows]
        cutoff = training_outflows.quantile(OUTFLOW_QUANTILE)
        y_train = (training_outflows >= cutoff).astype(int)
        y_validation = (outflows[validation_rows] >= cutoff).astype(int)
        if y_train.nunique() == 2 and y_validation.nunique() == 2:
            folds.append((str(quarter), training_rows, validation_rows, y_train, y_validation))
    if len(folds) < FOLD_COUNT:
        raise ValueError(f"Expected {FOLD_COUNT} valid reporting-quarter folds but found {len(folds)}.")
    return folds[-FOLD_COUNT:]


def load_training_data() -> pd.DataFrame:
    """Read only the predictors and outcome fields needed for tuning."""
    columns = [*PREDICTOR_COLUMNS, OUTCOME_COLUMN, "REPORT_DATE", "FILING_DATE", "next_filing_date"]
    filters = [(SPLIT_COLUMN, "==", "Train")]
    data = pd.read_parquet(DATASET_PATH, columns=columns, filters=filters)
    finite_outcomes = data[OUTCOME_COLUMN].map(math.isfinite)
    if not finite_outcomes.all():
        raise ValueError("Training outcomes must have finite next-quarter outflow rates.")
    return data


def select_f1_threshold(labels: pd.Series, probabilities: np.ndarray) -> float:
    """Find the probability threshold with the highest F1."""
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    precision = precision[:-1]
    recall = recall[:-1]
    precision_plus_recall = precision + recall
    f1_scores = np.zeros_like(precision_plus_recall)
    np.divide(2 * precision * recall, precision_plus_recall, out=f1_scores, where=precision_plus_recall != 0)
    best_index = f1_scores.argmax()
    return float(thresholds[best_index])


def load_evaluation_splits(include_identifiers: bool = False, *, include_training_ids: bool = False):
    """Read the saved splits and append requested validation and training identifiers."""
    columns = [*PREDICTOR_COLUMNS, TARGET_COLUMN, SPLIT_COLUMN]
    if include_identifiers:
        columns.extend(VALIDATION_ID_COLUMNS)
    elif include_training_ids:
        columns.append("SERIES_ID")
    filters = [(SPLIT_COLUMN, "in", ["Train", "Validation"])]
    data = pd.read_parquet(DATASET_PATH, columns=columns, filters=filters)
    predictors = data[list(PREDICTOR_COLUMNS)].apply(pd.to_numeric, errors="raise")
    training = data[SPLIT_COLUMN] == "Train"
    validation = data[SPLIT_COLUMN] == "Validation"
    X_train = predictors.loc[training]
    y_train = data.loc[training, TARGET_COLUMN]
    X_validation = predictors.loc[validation]
    y_validation = data.loc[validation, TARGET_COLUMN]
    splits = (X_train, y_train, X_validation, y_validation)
    if include_identifiers:
        identifiers = data.loc[validation, list(VALIDATION_ID_COLUMNS)]
        if identifiers.isna().any().any():
            raise ValueError("Validation SERIES_ID and REPORT_DATE must be non-null.")
        if identifiers.duplicated().any():
            raise ValueError("Validation SERIES_ID and REPORT_DATE pairs must be unique.")
        splits += (identifiers,)
    if include_training_ids:
        splits += (data.loc[training, "SERIES_ID"],)
    return splits


def select_training_threshold(pipeline: Pipeline, training_data: pd.DataFrame, folds: list) -> float:
    """Select a threshold from chronological out-of-fold training predictions."""
    predictors = training_data[list(PREDICTOR_COLUMNS)].apply(pd.to_numeric, errors="raise")
    fold_probabilities = []
    fold_labels = []
    for _, training_rows, validation_rows, y_train, y_validation in folds:
        fold_model = clone(pipeline)
        probabilities = fit_predict_probabilities(
            fold_model, predictors.loc[training_rows], y_train, predictors.loc[validation_rows])
        fold_probabilities.append(probabilities)
        fold_labels.append(y_validation)
    return select_f1_threshold(pd.concat(fold_labels), np.concatenate(fold_probabilities))
