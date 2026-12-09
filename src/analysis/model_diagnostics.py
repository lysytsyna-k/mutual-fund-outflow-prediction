"""Analyzes overfitting and underfitting in Logistic Regression, Decision Tree,
and Random Forest by comparing training and held-out performance across
different complexity levels. Also checks Logistic Regression solver convergence.

Use `py -m src.analysis.model_diagnostics` to run.
Results are saved to results/analysis/model_fit_diagnostics.csv."""

import json
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from src.models.common import (chronological_folds, fit_model, load_evaluation_splits, load_training_data,
                               predict_probabilities, ranking_metrics)
from src.models.dt import tune_decision_tree as dt
from src.models.lr import tune_logistic_regression as lr
from src.models.lr.logistic_regression_common import build_regularized_model
from src.models.preprocessing import PREDICTOR_COLUMNS, build_preprocessor
from src.models.rf import tune_random_forest as rf


RESULTS_PATH = Path(__file__).resolve().parents[2] / "results" / "analysis" / "model_fit_diagnostics.csv"
AP = "Average Precision"
ROC_AUC = "ROC-AUC"
SCORE_TOLERANCE = 1e-8
FIT_COUNT = 35
SCORE_CHECK_COUNT = 30
FULL_VALIDATION = "full_train_validation"


def build_model(model_name: str, configuration: dict[str, str]) -> BaseEstimator:
    """Build an estimator from its saved tuning settings."""
    class_weight = None if configuration["class_weight"] == "None" else configuration["class_weight"]
    if model_name == "logistic_regression":
        return build_regularized_model(configuration["regularization"], float(configuration["c"]), class_weight)
    if model_name == "decision_tree":
        return dt.build_decision_tree(int(configuration["max_depth"]), int(configuration["min_samples_leaf"]),
                                      class_weight)
    structure = rf.parse_forest_structure(*(configuration[field] for field in rf.STRUCTURE_FIELDS))
    return rf.build_random_forest(int(configuration["n_estimators"]), *structure)


def score_fit(model: BaseEstimator, X_train: pd.DataFrame, y_train: pd.Series,
              X_held_out: pd.DataFrame, y_held_out: pd.Series) -> dict:
    """Fit once and score the same estimator on both sides of the split."""
    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        started = perf_counter()
        fit_model(model, X_train, y_train)
        fit_seconds = perf_counter() - started

    convergence_warnings = []
    for warning in fit_warnings:
        if issubclass(warning.category, ConvergenceWarning):
            convergence_warnings.append(str(warning.message))
        else:
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)

    train = ranking_metrics(y_train, predict_probabilities(model, X_train))
    held_out = ranking_metrics(y_held_out, predict_probabilities(model, X_held_out))
    iterations = getattr(model, "n_iter_", None)
    return {"n_train": len(y_train), "n_held_out": len(y_held_out),
            "train_prevalence": y_train.mean(), "held_out_prevalence": y_held_out.mean(),
            "train_ap": train[AP], "held_out_ap": held_out[AP], "ap_gap": train[AP] - held_out[AP],
            "train_roc_auc": train[ROC_AUC], "held_out_roc_auc": held_out[ROC_AUC],
            "roc_auc_gap": train[ROC_AUC] - held_out[ROC_AUC],
            "n_iter": int(iterations[0]) if iterations is not None else None,
            "max_iter": getattr(model, "max_iter", None),
            "convergence_warning_count": len(convergence_warnings) if iterations is not None else None,
            "convergence_warning_messages": " | ".join(convergence_warnings), "fit_seconds": fit_seconds}


def run_model_fit_diagnostics(data: pd.DataFrame, folds: list,
                              configurations: list[tuple[str, str, dict[str, str], bool]]) -> pd.DataFrame:
    """Evaluate each configuration once per applicable split."""
    started = perf_counter()
    predictors = data[list(PREDICTOR_COLUMNS)].apply(pd.to_numeric, errors="raise")
    splits = [(fold, predictors.loc[train_rows], y_train, predictors.loc[held_out_rows], y_held_out)
              for fold, train_rows, held_out_rows, y_train, y_held_out in folds]
    X_train, y_train, X_validation, y_validation = load_evaluation_splits()
    splits.append((FULL_VALIDATION, X_train, y_train, X_validation, y_validation))
    rows = []
    for split, X_train, y_train, X_held_out, y_held_out in splits:
        full_training = split == FULL_VALIDATION
        transformed = {}
        for model_name, complexity_parameter, configuration, is_selected in configurations:
            if full_training and not is_selected:
                continue
            clip_ratios = configuration.get("clip_ratios") == "True"
            if clip_ratios not in transformed:
                preprocessor = build_preprocessor(clip_ratios=clip_ratios)
                transformed[clip_ratios] = (preprocessor.fit_transform(X_train), preprocessor.transform(X_held_out))
            train_features, held_out_features = transformed[clip_ratios]
            model = build_model(model_name, configuration)
            scores = score_fit(model, train_features, y_train, held_out_features, y_held_out)
            complexity_value = float(configuration[complexity_parameter])
            rows.append({"model": model_name, "complexity_parameter": complexity_parameter,
                         "complexity_value": complexity_value, "configuration": json.dumps(configuration),
                         "is_selected": is_selected, "evaluation": split if full_training else "chronological_cv",
                         "fold": None if full_training else split, **scores})
            print(f"[{len(rows)}/{FIT_COUNT}] {split} {model_name} {complexity_parameter}={complexity_value:g}, "
                  f"AP {scores['train_ap']:.6f}/{scores['held_out_ap']:.6f}, "
                  f"elapsed {perf_counter() - started:.1f}s", flush=True)

    results = pd.DataFrame(rows)
    fit_keys = ["model", "configuration", "evaluation", "fold"]
    if len(results) != FIT_COUNT or results.duplicated(fit_keys).any():
        raise ValueError(f"Expected {FIT_COUNT} unique model fits.")
    solver_columns = ["n_iter", "max_iter", "convergence_warning_count"]
    results[solver_columns] = results[solver_columns].astype("Int64")
    return results


def summarize_model_fit_diagnostics(results: pd.DataFrame, references: dict[str, pd.DataFrame]) -> None:
    """Report scores, solver warnings, fold gaps, complexity changes, and split sizes and prevalence."""
    cv = results.loc[results["evaluation"] == "chronological_cv"]
    group_columns = ["model", "complexity_parameter", "complexity_value", "is_selected"]
    print("\nChronological CV means and sample standard deviations:")
    for metric in ("ap", "roc_auc"):
        columns = [f"train_{metric}", f"held_out_{metric}", f"{metric}_gap"]
        summary = cv.groupby(group_columns, sort=False)[columns].agg(["mean", "std"])
        print(summary.to_string(float_format="{:.6f}".format))
    print("\nFull training and validation:")
    columns = ["model", "train_ap", "held_out_ap", "ap_gap", "train_roc_auc", "held_out_roc_auc", "roc_auc_gap"]
    print(results.loc[results["evaluation"] == FULL_VALIDATION, columns].to_string(index=False))

    split_labels = results["fold"].fillna(results["evaluation"])
    solver_columns = ["complexity_value", "n_iter", "max_iter", "convergence_warning_count",
                      "convergence_warning_messages"]
    solver = results.loc[results["model"] == "logistic_regression", solver_columns].rename(
        columns={"complexity_value": "C", "convergence_warning_count": "warnings",
                 "convergence_warning_messages": "messages"})
    solver.insert(0, "split", split_labels)
    solver[["n_iter", "max_iter", "warnings"]] = solver[["n_iter", "max_iter", "warnings"]].astype("Int64")
    print("\nLogistic Regression solver diagnostics:")
    print(solver.to_string(index=False, na_rep=""))

    print("\nSelected-model CV gaps (training minus held-out):")
    gaps = cv.loc[cv["is_selected"], ["fold", "model", "ap_gap", "roc_auc_gap"]]
    print(gaps.to_string(index=False, float_format="{:+.6f}".format))

    score_columns = ["train_ap", "held_out_ap", "train_roc_auc", "held_out_roc_auc"]
    transition_keys = ["fold", "model", "complexity_parameter"]
    ordered = cv.sort_values([*transition_keys, "complexity_value"])
    paired = ordered.groupby(transition_keys, sort=False)
    changes = ordered[[*transition_keys, "complexity_value"]].rename(columns={"complexity_value": "to"})
    changes["from"] = paired["complexity_value"].shift()
    changes[score_columns] = paired[score_columns].diff()
    print("\nPer-fold score changes (higher minus lower complexity):")
    print(changes.loc[changes["from"].notna(), [*transition_keys, "from", "to", *score_columns]].to_string(
        index=False, float_format="{:+.6f}".format, formatters={"from": "{:g}".format, "to": "{:g}".format}))

    split_columns = ["n_train", "n_held_out", "train_prevalence", "held_out_prevalence"]
    splits = results[split_columns].copy()
    splits.insert(0, "split", split_labels)
    print("\nSample sizes and positive-class prevalence by split:")
    print(splits.drop_duplicates().to_string(
        index=False, formatters={"train_prevalence": "{:.4%}".format, "held_out_prevalence": "{:.4%}".format}))

    checks = discrepancies = 0
    for row in results.loc[results["is_selected"]].itertuples(index=False):
        split = row.fold if row.evaluation == "chronological_cv" else FULL_VALIDATION
        saved = references[row.model]
        reference = saved.loc[saved.index == split]
        for metric, actual in ((AP, row.held_out_ap), (ROC_AUC, row.held_out_roc_auc)):
            checks += 1
            context = f"{row.model}, {split}, {metric}"
            if len(reference) != 1:
                discrepancies += 1
                print(f"{context}: expected one saved score, found {len(reference)}")
                continue
            expected = float(reference.iloc[0][metric])
            if not np.isclose(actual, expected, atol=SCORE_TOLERANCE, rtol=0):
                discrepancies += 1
                print(f"{context}: fitted {actual:.12g}, saved {expected:.12g}, difference {actual - expected:+.3g}")
    if checks != SCORE_CHECK_COUNT:
        raise ValueError(f"Expected {SCORE_CHECK_COUNT} saved-score checks, attempted {checks}.")
    print(f"Saved-score checks at absolute tolerance {SCORE_TOLERANCE:g}: {checks - discrepancies}/{checks} matched.")


def main() -> None:
    started = perf_counter()
    data = load_training_data()
    folds = chronological_folds(data)
    model_specs = (("logistic_regression", lr, "c", ("0.1", "100.0")),
                   ("decision_tree", dt, "max_depth", ("5", "12", "15")),
                   ("random_forest", rf, "max_depth", ("8", "12", "20")))
    configurations = []
    references = {}
    for model_name, tuner, complexity_parameter, values in model_specs:
        best, tuning_folds = tuner.load_best_configuration(data)
        if len(tuning_folds) != len(folds) or any(
            fold[0] != tuning_fold[0] or not all(left.equals(right) for left, right in zip(fold[1:], tuning_fold[1:]))
            for fold, tuning_fold in zip(folds, tuning_folds)
        ):
            raise ValueError(f"{model_name} tuning folds differ from the chronological diagnostic folds.")
        selected = {field: str(best[field]) for field in tuner.CONFIG_FIELDS}
        if selected[complexity_parameter] not in values or (
            model_name == "random_forest" and selected["n_estimators"] != "300"
        ):
            raise ValueError(f"Selected {model_name} settings are outside the planned comparison: {selected}")
        for value in values:
            configuration = {**selected, complexity_parameter: value}
            configurations.append((model_name, complexity_parameter, configuration, configuration == selected))

        tuning = pd.read_csv(tuner.RESULTS_PATH, keep_default_na=False, dtype=dict.fromkeys(selected, str))
        matched = tuning.loc[tuning[list(selected)].eq(pd.Series(selected)).all(axis=1),
                             ["fold", "average_precision", "roc_auc"]].drop_duplicates()
        saved = matched.set_index("fold").rename(columns={"average_precision": AP, "roc_auc": ROC_AUC})
        validation_path = tuner.RESULTS_PATH.parents[1] / "validation" / f"{model_name}_validation.csv"
        saved.loc[FULL_VALIDATION] = pd.read_csv(validation_path).iloc[0][[AP, ROC_AUC]]
        references[model_name] = saved

    results = run_model_fit_diagnostics(data, folds, configurations)
    summarize_model_fit_diagnostics(results, references)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    print(f"Saved {len(results)} fits to {RESULTS_PATH} in {perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
