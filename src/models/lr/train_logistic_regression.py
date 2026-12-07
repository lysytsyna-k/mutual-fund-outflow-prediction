"""Train the tuned logistic regression model and evaluate it on validation.
Use `py -m src.models.lr.train_logistic_regression` to run."""

import pandas as pd
from src.analysis.feature_importance import save_feature_importance
from src.models.common import (build_pipeline, classification_metrics, fit_model, load_evaluation_splits,
                               load_training_data, predict_probabilities, save_validation_predictions,
                               select_training_threshold)
from src.models.lr.logistic_regression_common import build_regularized_model
from src.models.lr.tune_logistic_regression import RESULTS_PATH, load_best_configuration


VALIDATION_RESULTS_PATH = RESULTS_PATH.parents[1] / "validation" / "logistic_regression_validation.csv"


def train_logistic_regression(training_data, X_train, y_train, calculate_threshold=False):
    """Fit the tuned pipeline and optionally select its training threshold."""
    best, folds = load_best_configuration(training_data)
    regularization = best["regularization"]
    c_value = float(best["c"])
    clipping = best["clip_ratios"] == "True"
    class_weight = best["class_weight"]
    if class_weight == "None":
        class_weight = None
    model = build_regularized_model(regularization, c_value, class_weight=class_weight)
    pipeline = build_pipeline(model, "logistic_regression", clip_ratios=clipping)
    threshold = None
    if calculate_threshold:
        threshold = select_training_threshold(pipeline, training_data, folds)
    fit_model(pipeline, X_train, y_train)
    print(f"{regularization}, C={c_value:g}, clipping={clipping}, class_weight={class_weight}")
    return pipeline, threshold


def main() -> None:
    training_data = load_training_data()
    X_train, y_train, X_validation, y_validation, identifiers = load_evaluation_splits(include_identifiers=True)
    pipeline, threshold = train_logistic_regression(training_data, X_train, y_train, calculate_threshold=True)
    probabilities = predict_probabilities(pipeline, X_validation)
    scores = classification_metrics(y_validation, probabilities, threshold)
    print(f"Training out-of-fold F1 threshold: {threshold:.8g}")
    summary = pd.DataFrame([scores])
    VALIDATION_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(VALIDATION_RESULTS_PATH, index=False)
    print(summary.to_string(index=False, float_format="{:.4f}".format))
    save_validation_predictions("logistic_regression", X_validation, y_validation, probabilities, threshold, identifiers)
    save_feature_importance(pipeline, X_validation, y_validation, "logistic_regression")


if __name__ == "__main__":
    main()
