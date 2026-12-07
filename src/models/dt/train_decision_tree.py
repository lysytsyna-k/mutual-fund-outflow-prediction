"""Train the tuned decision tree and evaluate it on validation.
Use `py -m src.models.dt.train_decision_tree` to run."""

import pandas as pd
from src.analysis.feature_importance import save_feature_importance
from src.models.common import (build_pipeline, classification_metrics, fit_model, load_evaluation_splits,
                               load_training_data, predict_probabilities, save_validation_predictions,
                               select_training_threshold)
from src.models.dt.tune_decision_tree import RESULTS_PATH, build_decision_tree, load_best_configuration


VALIDATION_RESULTS_PATH = RESULTS_PATH.parents[1] / "validation" / "decision_tree_validation.csv"


def train_decision_tree(training_data, X_train, y_train, calculate_threshold=False):
    """Fit the tuned pipeline and optionally select its training threshold."""
    best, folds = load_best_configuration(training_data)
    max_depth = int(best["max_depth"])
    min_samples_leaf = int(best["min_samples_leaf"])
    class_weight = best["class_weight"]
    if class_weight == "None":
        class_weight = None
    model = build_decision_tree(max_depth, min_samples_leaf, class_weight)
    pipeline = build_pipeline(model, "decision_tree", clip_ratios=False)
    threshold = None
    if calculate_threshold:
        threshold = select_training_threshold(pipeline, training_data, folds)
    fit_model(pipeline, X_train, y_train)
    print(f"max_depth={max_depth}, min_samples_leaf={min_samples_leaf}, class_weight={class_weight}")
    return pipeline, threshold


def main() -> None:
    training_data = load_training_data()
    X_train, y_train, X_validation, y_validation, identifiers = load_evaluation_splits(include_identifiers=True)
    pipeline, threshold = train_decision_tree(training_data, X_train, y_train, calculate_threshold=True)
    probabilities = predict_probabilities(pipeline, X_validation)
    scores = classification_metrics(y_validation, probabilities, threshold)
    print(f"Training out-of-fold F1 threshold: {threshold:.8g}")
    summary = pd.DataFrame([scores])
    VALIDATION_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(VALIDATION_RESULTS_PATH, index=False)
    print(summary.to_string(index=False, float_format="{:.4f}".format))
    save_validation_predictions("decision_tree", X_validation, y_validation, probabilities, threshold, identifiers)
    save_feature_importance(pipeline, X_validation, y_validation, "decision_tree")


if __name__ == "__main__":
    main()
