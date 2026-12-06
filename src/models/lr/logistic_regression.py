"""Train the tuned logistic regression model and evaluate it on validation."""

import pandas as pd
from src.models.common import (build_pipeline, classification_metrics, fit_predict_probabilities, load_evaluation_splits,
                               load_training_data, select_training_threshold)
from src.models.lr.logistic_regression_common import build_regularized_model
from src.models.lr.tune_logistic_regression import load_best_configuration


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
    pipeline = build_pipeline(model, "logistic_regression", clip_ratios=clipping)
    threshold = select_training_threshold(pipeline, training_data, folds)
    X_train, y_train, X_validation, y_validation = load_evaluation_splits()
    probabilities = fit_predict_probabilities(pipeline, X_train, y_train, X_validation)
    scores = classification_metrics(y_validation, probabilities, threshold)
    print(f"{regularization}, C={c_value:g}, clipping={clipping}, class_weight={class_weight}")
    print(f"Training out-of-fold F1 threshold: {threshold:.8g}")
    summary = pd.DataFrame([scores])
    print(summary.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
