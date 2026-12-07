"""Train the tuned random forest and evaluate it on validation.
Use `py -m src.models.rf.train_random_forest` to run."""

import pandas as pd
from src.analysis.feature_importance import save_feature_importance
from src.models.common import (build_pipeline, classification_metrics, fit_model, load_evaluation_splits,
                               load_training_data, predict_probabilities, save_validation_predictions,
                               select_training_threshold)
from src.models.rf.tune_random_forest import RESULTS_PATH, build_random_forest, load_best_configuration


VALIDATION_RESULTS_PATH = RESULTS_PATH.parents[1] / "validation" / "random_forest_validation.csv"


def train_random_forest(training_data, X_train, y_train, calculate_threshold=False):
    """Fit the tuned pipeline and optionally select its training threshold."""
    best, folds = load_best_configuration(training_data)
    n_estimators = int(best["n_estimators"])
    max_depth = None if best["max_depth"] == "None" else int(best["max_depth"])
    min_samples_leaf = int(best["min_samples_leaf"])
    max_features = best["max_features"]
    if max_features != "sqrt":
        max_features = float(max_features)
    class_weight = best["class_weight"]
    if class_weight == "None":
        class_weight = None
    model = build_random_forest(n_estimators, max_depth, min_samples_leaf, max_features, class_weight)
    pipeline = build_pipeline(model, "random_forest", clip_ratios=False)
    threshold = None
    if calculate_threshold:
        threshold = select_training_threshold(pipeline, training_data, folds)
    fit_model(pipeline, X_train, y_train)
    print(f"n_estimators={n_estimators}, max_depth={max_depth}, min_samples_leaf={min_samples_leaf}, "
          f"max_features={max_features}, class_weight={class_weight}")
    return pipeline, threshold


def main() -> None:
    training_data = load_training_data()
    X_train, y_train, X_validation, y_validation, identifiers = load_evaluation_splits(include_identifiers=True)
    pipeline, threshold = train_random_forest(training_data, X_train, y_train, calculate_threshold=True)
    probabilities = predict_probabilities(pipeline, X_validation)
    scores = classification_metrics(y_validation, probabilities, threshold)
    print(f"Training out-of-fold F1 threshold: {threshold:.8g}")
    summary = pd.DataFrame([scores])
    VALIDATION_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(VALIDATION_RESULTS_PATH, index=False)
    print(summary.to_string(index=False, float_format="{:.4f}".format))
    save_validation_predictions("random_forest", X_validation, y_validation, probabilities, threshold, identifiers)
    save_feature_importance(pipeline, X_validation, y_validation, "random_forest")


if __name__ == "__main__":
    main()
