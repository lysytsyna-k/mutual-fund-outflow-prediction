"""Train the tuned logistic regression model and evaluate it on validation."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.pipeline import Pipeline
from .logistic_regression_common import (build_pipeline, build_regularized_model, fit_predict_probabilities, ranking_metrics)
from src.preprocessing import DATASET_PATH, PREDICTOR_COLUMNS, SPLIT_COLUMN, TARGET_COLUMN
from .tune_logistic_regression import load_best_configuration, load_training_data


def select_f1_threshold(labels: pd.Series, probabilities: np.ndarray) -> float:
    """Find the probability threshold with the highest F1."""
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    precision = precision[:-1]
    recall = recall[:-1]
    precision_plus_recall = precision + recall
    f1_scores = np.zeros_like(precision_plus_recall)
    np.divide(2 * precision * recall, precision_plus_recall, out=f1_scores, where=precision_plus_recall != 0 )
    best_index = f1_scores.argmax()
    return float(thresholds[best_index])


def load_evaluation_splits():
    """Read the saved training and validation splits."""
    columns = [*PREDICTOR_COLUMNS, TARGET_COLUMN, SPLIT_COLUMN]
    filters = [(SPLIT_COLUMN, "in", ["Train", "Validation"])]
    data = pd.read_parquet(DATASET_PATH, columns=columns, filters=filters)
    predictors = data[list(PREDICTOR_COLUMNS)].apply(pd.to_numeric, errors="raise")
    training = data[SPLIT_COLUMN] == "Train"
    validation = data[SPLIT_COLUMN] == "Validation"
    X_train = predictors.loc[training]
    y_train = data.loc[training, TARGET_COLUMN]
    X_validation = predictors.loc[validation]
    y_validation = data.loc[validation, TARGET_COLUMN]
    return X_train, y_train, X_validation, y_validation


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


def main() -> None:
    training_data = load_training_data()
    best, folds = load_best_configuration(training_data)
    regularization = best["regularization"]
    c_value = float(best["c"])
    clipping = best["clip_ratios"] == "True"
    class_weight = best["class_weight"]
    if class_weight == "None":
        class_weight = None
    model = build_regularized_model(regularization, c_value, class_weight=class_weight)
    pipeline = build_pipeline(model, clip_ratios=clipping)
    threshold = select_training_threshold(pipeline, training_data, folds)
    X_train, y_train, X_validation, y_validation = load_evaluation_splits()
    probabilities = fit_predict_probabilities(pipeline, X_train, y_train, X_validation)
    predictions = probabilities >= threshold
    scores = ranking_metrics(y_validation, probabilities)
    scores["Precision"] = precision_score(y_validation, predictions, zero_division=0)
    scores["Recall"] = recall_score(y_validation, predictions, zero_division=0)
    scores["F1"] = f1_score(y_validation, predictions, zero_division=0)
    print(f"{regularization}, C={c_value:g}, clipping={clipping}, class_weight={class_weight}")
    print(f"Training out-of-fold F1 threshold: {threshold:.8g}")
    summary = pd.DataFrame([scores])
    print(summary.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
