"""Train the tuned decision tree and evaluate it on validation.
Use `py -m src.models.dt.train_decision_tree` to run."""

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from src.models.dt.tune_decision_tree import CONFIG_FIELDS, RESULTS_PATH
from src.models.lr.logistic_regression import load_evaluation_splits, select_training_threshold
from src.models.lr.logistic_regression_common import RANDOM_STATE, fit_predict_probabilities, ranking_metrics
from src.models.lr.tune_logistic_regression import chronological_folds, load_training_data
from src.preprocessing import build_logistic_preprocessor


VALIDATION_RESULTS_PATH = RESULTS_PATH.with_name("decision_tree_validation.csv")


def load_best_configuration(data: pd.DataFrame) -> tuple[pd.Series, list]:
    """Return the highest-AP configuration scored on every training fold."""
    if not RESULTS_PATH.exists():
        raise FileNotFoundError("Run python -m src.models.dt.tune_decision_tree first.")
    folds = chronological_folds(data)
    fold_names = [fold[0] for fold in folds]
    scores = pd.read_csv(RESULTS_PATH, keep_default_na=False)
    scores = scores.loc[scores["fold"].isin(fold_names)].copy()
    scores["average_precision"] = pd.to_numeric(scores["average_precision"], errors="coerce")
    scores = scores.loc[scores["average_precision"].between(0, 1)]
    configurations = scores.groupby(list(CONFIG_FIELDS), as_index=False)
    results = configurations.agg(folds=("fold", "nunique"), rows=("fold", "size"),
                                 mean_ap=("average_precision", "mean"))
    complete_results = results.loc[(results["folds"] == len(folds)) & (results["rows"] == len(folds))]
    if complete_results.empty:
        raise ValueError("No configuration has scores for all training folds. Run tuning again.")
    return complete_results.sort_values("mean_ap", ascending=False, kind="stable").iloc[0], folds


def main() -> None:
    training_data = load_training_data()
    best, folds = load_best_configuration(training_data)
    max_depth = int(best["max_depth"])
    min_samples_leaf = int(best["min_samples_leaf"])
    class_weight = best["class_weight"]
    if class_weight == "None":
        class_weight = None
    model = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                   class_weight=class_weight, random_state=RANDOM_STATE)
    pipeline = Pipeline([("preprocessing", build_logistic_preprocessor(clip_ratios=False)), ("decision_tree", model)])
    threshold = select_training_threshold(pipeline, training_data, folds)
    X_train, y_train, X_validation, y_validation = load_evaluation_splits()
    probabilities = fit_predict_probabilities(pipeline, X_train, y_train, X_validation)
    predictions = probabilities >= threshold
    scores = ranking_metrics(y_validation, probabilities)
    scores["Precision"] = precision_score(y_validation, predictions, zero_division=0)
    scores["Recall"] = recall_score(y_validation, predictions, zero_division=0)
    scores["F1"] = f1_score(y_validation, predictions, zero_division=0)
    print(f"max_depth={max_depth}, min_samples_leaf={min_samples_leaf}, class_weight={class_weight}")
    print(f"Training out-of-fold F1 threshold: {threshold:.8g}")
    summary = pd.DataFrame([scores])
    summary.to_csv(VALIDATION_RESULTS_PATH, index=False)
    print(summary.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
