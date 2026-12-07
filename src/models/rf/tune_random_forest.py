"""Tune random forests in two stages with training-only cross-validation.
Use `py -m src.models.rf.tune_random_forest` to run tuning."""

from itertools import product
from pathlib import Path
from random import Random
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src.models.common import RANDOM_STATE, chronological_folds, fit_predict_probabilities, load_training_data, ranking_metrics
from src.models.preprocessing import PREDICTOR_COLUMNS, build_preprocessor


MAX_DEPTH_VALUES = (8, 12, 20, None)
MIN_SAMPLES_LEAF_VALUES = (10, 50, 100)
MAX_FEATURES_VALUES = ("sqrt", 0.5, 0.7)
CLASS_WEIGHTS = (None, "balanced")
STAGE_ONE_TREES = 100
STAGE_ONE_COUNT = 30
STAGE_TWO_TREES = (200, 300)
STAGE_TWO_COUNT = 3
CONFIG_FIELDS = ("n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight")
KEY_FIELDS = ("fold", *CONFIG_FIELDS)
RESULTS_PATH = Path(__file__).resolve().parents[3] / "results" / "tuning" / "random_forest_cv.csv"


def build_random_forest(n_estimators: int, max_depth: int | None, min_samples_leaf: int,
                        max_features: str | float, class_weight: str | None = None) -> RandomForestClassifier:
    """Build a random forest classifier."""
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                  min_samples_leaf=min_samples_leaf, max_features=max_features,
                                  class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=-1)


def rank_configurations(scores: pd.DataFrame, fold_count: int) -> pd.DataFrame:
    """Rank complete configurations by mean Average Precision."""
    scores = scores.sort_values("fold", kind="stable")
    for field in CONFIG_FIELDS:
        scores[field] = scores[field].astype(str)
    summary = scores.groupby(list(CONFIG_FIELDS), as_index=False).agg(
        folds=("fold", "nunique"), mean_ap=("average_precision", "mean"),
        sd_ap=("average_precision", "std"), mean_roc_auc=("roc_auc", "mean"))
    complete = summary.loc[summary["folds"] == fold_count].drop(columns="folds")
    # Use deterministic ordering when mean AP scores are tied.
    return complete.sort_values(["mean_ap", *CONFIG_FIELDS],
                                ascending=[False, True, True, True, False, False], kind="stable")


def stage_two_configurations(scores: pd.DataFrame, fold_count: int) -> list:
    """Promote the top three complete 100-tree configurations."""
    stage_one = scores.loc[scores["n_estimators"] == STAGE_ONE_TREES]
    ranked = rank_configurations(stage_one, fold_count)
    if len(ranked) != STAGE_ONE_COUNT:
        raise ValueError("Stage 1 results are incomplete. Finish Stage 1 before tuning Stage 2.")
    top = ranked.head(STAGE_TWO_COUNT)
    configurations = []
    for (_, max_depth_setting, min_samples_leaf_setting, feature_setting,
         class_weight_setting) in top[list(CONFIG_FIELDS)].itertuples(index=False, name=None):
        max_depth = None if max_depth_setting == "None" else int(max_depth_setting)
        min_samples_leaf = int(min_samples_leaf_setting)
        max_features = "sqrt" if feature_setting == "sqrt" else float(feature_setting)
        class_weight = None if class_weight_setting == "None" else class_weight_setting
        for n_estimators in STAGE_TWO_TREES:
            configurations.append((n_estimators, max_depth, min_samples_leaf, max_features, class_weight))
    return configurations


def load_best_configuration(data: pd.DataFrame) -> tuple[pd.Series, list]:
    """Return the highest-AP configuration scored on every training fold."""
    if not RESULTS_PATH.exists():
        raise FileNotFoundError("Run python -m src.models.rf.tune_random_forest first.")
    folds = chronological_folds(data)
    fold_names = [fold[0] for fold in folds]
    scores = pd.read_csv(RESULTS_PATH, keep_default_na=False, float_precision="round_trip",
                        dtype={field: str for field in CONFIG_FIELDS})
    scores = scores.loc[scores["fold"].isin(fold_names)].copy()
    for field in ("average_precision", "roc_auc"):
        scores[field] = pd.to_numeric(scores[field], errors="coerce")
        scores = scores.loc[scores[field].between(0, 1)].copy()
    scores = scores.drop_duplicates()
    if scores.duplicated(list(KEY_FIELDS)).any():
        raise ValueError("Conflicting tuning scores for the same configuration and fold.")
    ranked = rank_configurations(scores, len(folds))
    if ranked.empty:
        raise ValueError("No configuration has scores for all training folds. Run tuning again.")
    return ranked.iloc[0], folds


def run_tuning() -> None:
    """Score both stages on each chronological fold."""
    data = load_training_data()
    folds = chronological_folds(data)
    predictors = data[list(PREDICTOR_COLUMNS)].apply(pd.to_numeric, errors="raise")
    grid = list(product((STAGE_ONE_TREES,), MAX_DEPTH_VALUES, MIN_SAMPLES_LEAF_VALUES,
                        MAX_FEATURES_VALUES, CLASS_WEIGHTS))
    stage_one_configs = Random(RANDOM_STATE).sample(grid, STAGE_ONE_COUNT)
    completed = {}
    if RESULTS_PATH.exists():
        saved = pd.read_csv(RESULTS_PATH, keep_default_na=False, float_precision="round_trip",
                            dtype={"max_depth": str, "max_features": str, "class_weight": str})
        for row in saved.to_dict("records"):
            key = tuple(str(row[field]) for field in KEY_FIELDS)
            completed[key] = row
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    total_fits = (len(stage_one_configs) + STAGE_TWO_COUNT * len(STAGE_TWO_TREES)) * len(folds)
    fold_names = ", ".join(fold[0] for fold in folds)
    print(f"{len(completed)} of {total_fits} fits already saved ({fold_names})")
    transformed_folds = {}

    for stage in (1, 2):
        if stage == 1:
            configurations = stage_one_configs
        else:
            configurations = stage_two_configurations(pd.DataFrame(completed.values()), len(folds))
        print(f"Stage {stage}: {len(configurations)} configurations", flush=True)
        for fold, training_rows, validation_rows, y_train, y_validation in folds:
            pending = []
            for config in configurations:
                key = (fold, *map(str, config))
                if key not in completed:
                    pending.append((key, config))
            if not pending:
                continue
            print(f"Stage {stage}, {fold}: {len(pending)} fits remaining", flush=True)
            if fold not in transformed_folds:
                preprocessor = build_preprocessor(clip_ratios=False)
                X_train = preprocessor.fit_transform(predictors.loc[training_rows])
                X_validation = preprocessor.transform(predictors.loc[validation_rows])
                transformed_folds[fold] = X_train, X_validation
            X_train, X_validation = transformed_folds[fold]

            for key, config in pending:
                n_estimators, max_depth, min_samples_leaf, max_features, class_weight = config
                model = build_random_forest(n_estimators, max_depth, min_samples_leaf, max_features, class_weight)
                probabilities = fit_predict_probabilities(model, X_train, y_train, X_validation)
                scores = ranking_metrics(y_validation, probabilities)
                completed[key] = {"fold": fold, "n_estimators": n_estimators, "max_depth": str(max_depth),
                                  "min_samples_leaf": min_samples_leaf, "max_features": str(max_features),
                                  "class_weight": str(class_weight), "average_precision": scores["Average Precision"],
                                  "roc_auc": scores["ROC-AUC"]}
                pd.DataFrame(completed.values()).to_csv(RESULTS_PATH, index=False)
                print(f"{len(completed)} of {total_fits} fits saved", flush=True)

    scores = pd.DataFrame(completed.values())
    top = rank_configurations(scores, len(folds)).head(10)
    print(top.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    run_tuning()
