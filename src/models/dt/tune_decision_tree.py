"""Tune decision trees with training-only cross-validation.
Use `py -m src.models.dt.tune_decision_tree` to run tuning."""

from itertools import product
from pathlib import Path
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from src.preprocessing import PREDICTOR_COLUMNS, build_logistic_preprocessor
from src.models.lr.logistic_regression_common import RANDOM_STATE, fit_predict_probabilities, ranking_metrics
from src.models.lr.tune_logistic_regression import chronological_folds, load_training_data


MAX_DEPTH_VALUES = (3, 5, 8, 12, 15)
MIN_SAMPLES_LEAF_VALUES = (25, 50, 100, 200)
CLASS_WEIGHTS = (None, "balanced")
CONFIG_FIELDS = ("max_depth", "min_samples_leaf", "class_weight")
RESULTS_PATH = Path(__file__).resolve().parents[3] / "results" / "decision_tree_cv.csv"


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
        preprocessor = build_logistic_preprocessor()
        X_train = preprocessor.fit_transform(predictors.loc[training_rows])
        X_validation = preprocessor.transform(predictors.loc[validation_rows])

        for max_depth, min_samples_leaf, class_weight in grid:
            model = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                           class_weight=class_weight, random_state=RANDOM_STATE)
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
