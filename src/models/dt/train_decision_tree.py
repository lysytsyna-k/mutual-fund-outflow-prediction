"""Train the tuned decision tree and evaluate it on validation.
Use `py -m src.models.dt.train_decision_tree` to run."""

import pandas as pd
from src.models.common import (build_pipeline, classification_metrics, fit_predict_probabilities,
                               load_evaluation_splits, load_training_data, select_training_threshold)
from src.models.dt.tune_decision_tree import RESULTS_PATH, build_decision_tree, load_best_configuration


VALIDATION_RESULTS_PATH = RESULTS_PATH.with_name("decision_tree_validation.csv")


def main() -> None:
    training_data = load_training_data()
    best, folds = load_best_configuration(training_data)
    max_depth = int(best["max_depth"])
    min_samples_leaf = int(best["min_samples_leaf"])
    class_weight = best["class_weight"]
    if class_weight == "None":
        class_weight = None
    model = build_decision_tree(max_depth, min_samples_leaf, class_weight)
    pipeline = build_pipeline(model, "decision_tree", clip_ratios=False)
    threshold = select_training_threshold(pipeline, training_data, folds)
    X_train, y_train, X_validation, y_validation = load_evaluation_splits()
    probabilities = fit_predict_probabilities(pipeline, X_train, y_train, X_validation)
    scores = classification_metrics(y_validation, probabilities, threshold)
    print(f"max_depth={max_depth}, min_samples_leaf={min_samples_leaf}, class_weight={class_weight}")
    print(f"Training out-of-fold F1 threshold: {threshold:.8g}")
    summary = pd.DataFrame([scores])
    summary.to_csv(VALIDATION_RESULTS_PATH, index=False)
    print(summary.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
