"""Tune decision trees with training-only cross-validation.
Use `py -m src.models.dt.tune_decision_tree` to run tuning."""

from itertools import product
from pathlib import Path
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from src.models.common import RANDOM_STATE, chronological_folds, fit_predict_probabilities, load_training_data, ranking_metrics
from src.models.preprocessing import PREDICTOR_COLUMNS, build_preprocessor


MAX_DEPTH_VALUES = (3, 5, 8, 12, 15)
MIN_SAMPLES_LEAF_VALUES = (25, 50, 100, 200)
CLASS_WEIGHTS = (None, "balanced")
CONFIG_FIELDS = ("max_depth", "min_samples_leaf", "class_weight")
RESULTS_PATH = Path(__file__).resolve().parents[3] / "results" / "tuning" / "decision_tree_cv.csv"


def build_decision_tree(max_depth: int, min_samples_leaf: int, class_weight: str | None = None) -> DecisionTreeClassifier:
    """Build a decision tree classifier."""
    return DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                  class_weight=class_weight, random_state=RANDOM_STATE)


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


def run_tuning() -> None:
    """Score each configuration on the chronological folds and save the fold scores."""
    data = load_training_data()
    folds = chronological_folds(data)
    predictors = data[list(PREDICTOR_COLUMNS)].apply(pd.to_numeric, errors="raise")
    grid = list(product(MAX_DEPTH_VALUES, MIN_SAMPLES_LEAF_VALUES, CLASS_WEIGHTS))
    rows = []

    fold_names = ", ".join(fold[0] for fold in folds)
    print(f"{len(grid)} configurations across {len(folds)} folds ({fold_names})")
    for fold, training_rows, validation_rows, y_train, y_validation in folds:
        print(f"{fold}: {len(grid)} fits", flush=True)
        preprocessor = build_preprocessor(clip_ratios=False)
        X_train = preprocessor.fit_transform(predictors.loc[training_rows])
        X_validation = preprocessor.transform(predictors.loc[validation_rows])

        for max_depth, min_samples_leaf, class_weight in grid:
            model = build_decision_tree(max_depth, min_samples_leaf, class_weight)
            probabilities = fit_predict_probabilities(model, X_train, y_train, X_validation)
            scores = ranking_metrics(y_validation, probabilities)
            rows.append({"fold": fold, "max_depth": max_depth, "min_samples_leaf": min_samples_leaf,
                         "class_weight": str(class_weight), "average_precision": scores["Average Precision"],
                         "roc_auc": scores["ROC-AUC"]})

    scores = pd.DataFrame(rows)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS_PATH, index=False)

    configurations = scores.groupby(list(CONFIG_FIELDS), as_index=False)
    summary = configurations.agg(mean_ap=("average_precision", "mean"),
                                 sd_ap=("average_precision", "std"),
                                 mean_roc_auc=("roc_auc", "mean"))
    top = summary.sort_values("mean_ap", ascending=False, kind="stable").head(10)
    print(top.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    run_tuning()
