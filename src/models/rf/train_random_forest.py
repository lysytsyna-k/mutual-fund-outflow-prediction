"""Train the tuned random forest and evaluate it on validation.
Use `py -m src.models.rf.train_random_forest` to run."""

import pandas as pd
from src.models.common import (build_pipeline, classification_metrics, fit_predict_probabilities,
                               load_evaluation_splits, load_training_data, select_training_threshold)
from src.models.rf.tune_random_forest import RESULTS_PATH, build_random_forest, load_best_configuration


VALIDATION_RESULTS_PATH = RESULTS_PATH.with_name("random_forest_validation.csv")


def main() -> None:
    training_data = load_training_data()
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
    threshold = select_training_threshold(pipeline, training_data, folds)
    X_train, y_train, X_validation, y_validation = load_evaluation_splits()
    probabilities = fit_predict_probabilities(pipeline, X_train, y_train, X_validation)
    scores = classification_metrics(y_validation, probabilities, threshold)
    print(f"n_estimators={n_estimators}, max_depth={max_depth}, min_samples_leaf={min_samples_leaf}, "
          f"max_features={max_features}, class_weight={class_weight}")
    print(f"Training out-of-fold F1 threshold: {threshold:.8g}")
    summary = pd.DataFrame([scores])
    summary.to_csv(VALIDATION_RESULTS_PATH, index=False)
    print(summary.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
