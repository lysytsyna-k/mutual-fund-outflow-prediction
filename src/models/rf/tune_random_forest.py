"""Tune 100-tree random forests with training-only cross-validation."""

from itertools import product
from pathlib import Path
from random import Random
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src.models.common import RANDOM_STATE, chronological_folds, fit_predict_probabilities, load_training_data, ranking_metrics
from src.preprocessing import PREDICTOR_COLUMNS, build_preprocessor


MAX_DEPTH_VALUES = (8, 12, 20, None)
MIN_SAMPLES_LEAF_VALUES = (10, 50, 100)
MAX_FEATURES_VALUES = ("sqrt", 0.5)
CLASS_WEIGHTS = (None, "balanced")
N_ESTIMATORS = 100
CONFIGURATION_COUNT = 20
CONFIG_FIELDS = ("n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight")
RESULTS_PATH = Path(__file__).resolve().parents[3] / "results" / "random_forest_stage_one_cv.csv"


def build_random_forest(n_estimators: int, max_depth: int | None, min_samples_leaf: int,
                        max_features: str | float, class_weight: str | None = None) -> RandomForestClassifier:
    """Build a random forest classifier."""
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                  min_samples_leaf=min_samples_leaf, max_features=max_features,
                                  class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=-1)


def run_tuning() -> None:
    """Score sampled configurations on each chronological fold."""
    data = load_training_data()
    folds = chronological_folds(data)
    predictors = data[list(PREDICTOR_COLUMNS)].apply(pd.to_numeric, errors="raise")
    grid = list(product((N_ESTIMATORS,), MAX_DEPTH_VALUES, MIN_SAMPLES_LEAF_VALUES,
                        MAX_FEATURES_VALUES, CLASS_WEIGHTS))
    configurations = Random(RANDOM_STATE).sample(grid, CONFIGURATION_COUNT)
    rows = []

    fold_names = ", ".join(fold[0] for fold in folds)
    print(f"{len(configurations)} configurations across {len(folds)} folds ({fold_names})")
    for fold, training_rows, validation_rows, y_train, y_validation in folds:
        print(f"{fold}: {len(configurations)} fits", flush=True)
        preprocessor = build_preprocessor(clip_ratios=False)
        X_train = preprocessor.fit_transform(predictors.loc[training_rows])
        X_validation = preprocessor.transform(predictors.loc[validation_rows])

        for n_estimators, max_depth, min_samples_leaf, max_features, class_weight in configurations:
            model = build_random_forest(n_estimators, max_depth, min_samples_leaf, max_features, class_weight)
            probabilities = fit_predict_probabilities(model, X_train, y_train, X_validation)
            scores = ranking_metrics(y_validation, probabilities)
            rows.append({"fold": fold, "n_estimators": n_estimators, "max_depth": str(max_depth),
                         "min_samples_leaf": min_samples_leaf, "max_features": max_features,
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