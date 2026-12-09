"""Tune random forests and check tree-count stability on training folds."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src.models.common import (RANDOM_STATE, chronological_folds, fit_model, fit_predict_probabilities,
                               load_training_data, predict_probabilities, ranking_metrics)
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
STRUCTURE_FIELDS = list(CONFIG_FIELDS[1:])
KEY_FIELDS = ("fold", *CONFIG_FIELDS)
RESULTS_PATH = Path(__file__).resolve().parents[3] / "results" / "tuning" / "random_forest_cv.csv"
STABILITY_RESULTS_PATH = RESULTS_PATH.with_name("random_forest_tree_count_stability.csv")
STABILITY_TREE_COUNTS = (STAGE_ONE_TREES, *STAGE_TWO_TREES, 500)
STABILITY_SEEDS = (RANDOM_STATE, 43, 44)
MAX_MEAN_AP_CHANGE = 0.001
MAX_MEAN_PROBABILITY_CHANGE = 0.005
MAX_P95_PROBABILITY_CHANGE = 0.02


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


def parse_forest_structure(depth: str, leaf_size: str, features: str,
                           weight: str) -> tuple[int | None, int, str | float, str | None]:
    """Convert saved structural settings to estimator parameters."""
    return (None if depth == "None" else int(depth), int(leaf_size),
            "sqrt" if features == "sqrt" else float(features),
            None if weight == "None" else weight)


def stage_two_configurations(scores: pd.DataFrame, fold_count: int) -> list:
    """Promote the top three complete 100-tree configurations."""
    stage_one = scores.loc[scores["n_estimators"] == STAGE_ONE_TREES]
    ranked = rank_configurations(stage_one, fold_count)
    if len(ranked) != STAGE_ONE_COUNT:
        raise ValueError("Stage 1 results are incomplete. Finish Stage 1 before tuning Stage 2.")
    top = ranked.head(STAGE_TWO_COUNT)
    configurations = []
    for settings in top[STRUCTURE_FIELDS].itertuples(index=False, name=None):
        structure = parse_forest_structure(*settings)
        for n_estimators in STAGE_TWO_TREES:
            configurations.append((n_estimators, *structure))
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


def transform_fold(predictors: pd.DataFrame, training_rows: pd.Series, validation_rows: pd.Series) -> tuple:
    """Fit preprocessing on the training rows and transform both splits."""
    preprocessor = build_preprocessor(clip_ratios=False)
    X_train = preprocessor.fit_transform(predictors.loc[training_rows])
    X_validation = preprocessor.transform(predictors.loc[validation_rows])
    return X_train, X_validation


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
                transformed_folds[fold] = transform_fold(predictors, training_rows, validation_rows)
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


def run_tree_count_stability(data: pd.DataFrame, folds: list, best: pd.Series) -> pd.DataFrame:
    """Collect scores and probability changes as trees are added."""
    started = perf_counter()
    structure = parse_forest_structure(*best[STRUCTURE_FIELDS])
    predictors = data[list(PREDICTOR_COLUMNS)].apply(pd.to_numeric, errors="raise")
    total_checkpoints = len(folds) * len(STABILITY_SEEDS) * len(STABILITY_TREE_COUNTS)
    rows = []

    for fold, training_rows, validation_rows, y_train, y_validation in folds:
        X_train, X_validation = transform_fold(predictors, training_rows, validation_rows)
        for seed in STABILITY_SEEDS:
            model = build_random_forest(STABILITY_TREE_COUNTS[0], *structure)
            model.set_params(random_state=seed, warm_start=True)
            previous_tree_count = previous_ap = previous_probabilities = None

            for tree_count in STABILITY_TREE_COUNTS:
                model.set_params(n_estimators=tree_count)
                fit_started = perf_counter()
                fit_model(model, X_train, y_train)
                score_started = perf_counter()
                probabilities = predict_probabilities(model, X_validation)
                average_precision = ranking_metrics(y_validation, probabilities)["Average Precision"]
                score_seconds = perf_counter() - score_started

                delta_ap = mean_change = p95_change = None
                if previous_probabilities is not None:
                    changes = np.abs(probabilities - previous_probabilities)
                    delta_ap = average_precision - previous_ap
                    mean_change = changes.mean()
                    p95_change = np.quantile(changes, 0.95)

                rows.append({"fold": fold, "seed": seed, "n_estimators": tree_count,
                             "previous_n_estimators": previous_tree_count, "n_validation": len(y_validation),
                             "average_precision": average_precision, "delta_ap": delta_ap,
                             "mean_abs_probability_change": mean_change, "p95_abs_probability_change": p95_change,
                             "fit_seconds": score_started - fit_started, "score_seconds": score_seconds})
                previous_tree_count, previous_ap, previous_probabilities = tree_count, average_precision, probabilities
                print(f"[{len(rows)}/{total_checkpoints}] {fold}, seed {seed}, {tree_count} trees, "
                      f"AP {average_precision:.9f}, elapsed {perf_counter() - started:.1f}s", flush=True)

    results = pd.DataFrame(rows)
    results["previous_n_estimators"] = results["previous_n_estimators"].astype("Int64")
    if len(results) != 48 or results.duplicated(["fold", "seed", "n_estimators"]).any():
        raise ValueError("Expected 48 unique fold, seed, and tree-count checkpoints.")
    return results


def summarize_tree_count_stability(results: pd.DataFrame, best: pd.Series) -> None:
    """Report stability and compare seed 42 with the saved tuning scores."""
    mean_ap = results.groupby(["seed", "n_estimators"])["average_precision"].mean().unstack()
    print("\nMean chronological CV AP by seed:")
    print(mean_ap.to_string(float_format="{:.9f}".format))
    for previous_count, tree_count in ((200, 300), (300, 500)):
        checkpoint = results.loc[results["n_estimators"] == tree_count]
        max_ap_change = (mean_ap[tree_count] - mean_ap[previous_count]).abs().max()
        max_mean_change = checkpoint["mean_abs_probability_change"].max()
        max_p95_change = checkpoint["p95_abs_probability_change"].max()
        ap_stable = max_ap_change <= MAX_MEAN_AP_CHANGE
        probabilities_stable = (max_mean_change <= MAX_MEAN_PROBABILITY_CHANGE
                                and max_p95_change <= MAX_P95_PROBABILITY_CHANGE)
        print(f"\n{previous_count} to {tree_count} trees:")
        print(f"  AP stable: {ap_stable} (max absolute seed mean change {max_ap_change:.9f})")
        print(f"  Probabilities stable: {probabilities_stable} "
              f"(max fold-seed mean {max_mean_change:.9f}, max fold-seed p95 {max_p95_change:.9f})")
        print(f"  Both criteria met: {ap_stable and probabilities_stable}")

    tuning = pd.read_csv(RESULTS_PATH, keep_default_na=False, float_precision="round_trip",
                         dtype={**dict.fromkeys(STRUCTURE_FIELDS, str), "n_estimators": int, "average_precision": float})
    score_columns = ["fold", "n_estimators", "average_precision"]
    tuning = tuning.loc[tuning[STRUCTURE_FIELDS].eq(best[STRUCTURE_FIELDS]).all(axis=1), score_columns]
    seed_42 = results.loc[(results["seed"] == RANDOM_STATE)
                          & results["n_estimators"].isin(STABILITY_TREE_COUNTS[:-1]), score_columns]
    comparison = seed_42.merge(tuning, on=["fold", "n_estimators"], validate="one_to_one",
                               suffixes=("_warm_start", "_tuning"))
    if len(comparison) != 12:
        raise ValueError("Expected 12 seed-42 checkpoints with matching tuning scores.")
    comparison["ap_difference"] = comparison["average_precision_warm_start"] - comparison["average_precision_tuning"]
    print("\nSeed 42 AP compared with the tuning CSV:")
    print(comparison.to_string(index=False, float_format="{:.9f}".format))
    reproduced = comparison["ap_difference"].abs().le(1e-8).all()
    print(f"Seed 42 reproducibility: {'PASS' if reproduced else 'FAIL'} (all 12 AP scores within 1e-8)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stability", action="store_true", help="Run only the tree-count stability experiment.")
    if not parser.parse_args().stability:
        run_tuning()
        return

    started = perf_counter()
    data = load_training_data()
    best, folds = load_best_configuration(data)
    results = run_tree_count_stability(data, folds, best)
    summarize_tree_count_stability(results, best)
    STABILITY_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(STABILITY_RESULTS_PATH, index=False)
    print(f"\nSaved {len(results)} checkpoints to {STABILITY_RESULTS_PATH} in {perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
