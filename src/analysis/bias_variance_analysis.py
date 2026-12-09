"""Estimate prediction variance and squared bias proxies with paired fund bootstraps.
The squared bias proxies use observed validation labels rather than true outcome probabilities.

Use `py -m src.analysis.bias_variance_analysis` to run.
Results are saved to results/analysis/."""

import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from src.analysis.model_diagnostics import build_model
from src.models.common import RANDOM_STATE, fit_model, load_evaluation_splits, load_training_data, predict_probabilities
from src.models.dt import tune_decision_tree as dt
from src.models.lr import tune_logistic_regression as lr
from src.models.preprocessing import build_preprocessor
from src.models.rf import tune_random_forest as rf


RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "analysis"
BOOTSTRAP_SEED = 123
FIRST_STABILITY_CHECK = 50
MAX_REPETITIONS = 100
CHECKPOINT_INTERVAL = 10
STABILITY_TOLERANCE = 0.0005
DECOMPOSITION_TOLERANCE = 1e-12
METRICS = ("prediction_variance", "squared_bias_proxy", "average_brier_score")


def bootstrap_rows(fund_codes: np.ndarray, fund_rows: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Draw one cluster per original fund and retain every row of each draw."""
    n_funds = len(fund_rows)
    draws = rng.integers(n_funds, size=n_funds)
    rows = np.concatenate([fund_rows[fund] for fund in draws])
    multiplicities = np.bincount(draws, minlength=n_funds)
    if not np.array_equal(np.bincount(rows, minlength=len(fund_codes)), multiplicities[fund_codes]):
        raise ValueError("Bootstrap row multiplicities do not match the sampled funds.")
    return rows


def probability_metrics(probabilities: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Average the Brier decomposition over validation observations."""
    variance = probabilities.var(axis=0).mean()
    squared_bias = np.square(probabilities.mean(axis=0) - targets).mean()
    brier = np.square(probabilities - targets).mean()
    if not np.isclose(brier, variance + squared_bias, atol=DECOMPOSITION_TOLERANCE, rtol=0):
        raise ValueError("Average Brier score differs from variance plus squared bias proxy.")
    return np.array([variance, squared_bias, brier])


def main() -> None:
    started = perf_counter()
    training_data = load_training_data()
    configurations = {}
    for model_name, tuner in (("logistic_regression", lr), ("decision_tree", dt), ("random_forest", rf)):
        best, _ = tuner.load_best_configuration(training_data)
        configurations[model_name] = {field: str(best[field]) for field in tuner.CONFIG_FIELDS}

    X_train, y_train, X_validation, y_validation, train_ids = load_evaluation_splits(include_training_ids=True)
    if train_ids.isna().any():
        raise ValueError("Training SERIES_ID values must be non-null.")
    if not (X_train.index.equals(y_train.index) and X_train.index.equals(train_ids.index)
            and X_validation.index.equals(y_validation.index)):
        raise ValueError("Predictors, targets, or fund identifiers are misaligned.")
    original_validation = X_validation.copy(), y_validation.copy()
    validation_targets = y_validation.to_numpy()
    fund_codes, funds = pd.factorize(train_ids, sort=False)
    fund_rows = list(pd.Series(fund_codes).groupby(fund_codes, sort=True).indices.values())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    predictions = {model: np.empty((MAX_REPETITIONS, len(y_validation))) for model in configurations}
    history = {model: [] for model in configurations}
    convergence_rows = []

    for repetition in range(1, MAX_REPETITIONS + 1):
        rows = bootstrap_rows(fund_codes, fund_rows, rng)
        X_sample, y_sample = X_train.iloc[rows], y_train.iloc[rows]
        if not X_sample.index.equals(y_sample.index):
            raise ValueError("Bootstrap predictors and targets are misaligned.")
        transformed = {}
        for model_name, configuration in configurations.items():
            clip_ratios = configuration.get("clip_ratios") == "True"
            if clip_ratios not in transformed:
                preprocessor = build_preprocessor(clip_ratios=clip_ratios)
                X_fit = preprocessor.fit_transform(X_sample)
                X_score = preprocessor.transform(X_validation)
                if not X_fit.index.equals(y_sample.index) or not X_score.index.equals(y_validation.index):
                    raise ValueError("Preprocessing changed row alignment.")
                transformed[clip_ratios] = X_fit, X_score
            X_fit, X_score = transformed[clip_ratios]
            model = build_model(model_name, configuration)
            fit_model(model, X_fit, y_sample)
            probabilities = predict_probabilities(model, X_score)
            if (probabilities.shape != (len(y_validation),) or not np.isfinite(probabilities).all()
                    or ((probabilities < 0) | (probabilities > 1)).any()):
                raise ValueError(f"Invalid validation probabilities for {model_name} at bootstrap {repetition}.")
            predictions[model_name][repetition - 1] = probabilities
        print(f"Bootstrap {repetition}: {len(rows)} training rows, elapsed {perf_counter() - started:.1f}s", flush=True)

        if repetition % CHECKPOINT_INTERVAL:
            continue
        checkpoint_rows = []
        for model_name, probabilities in predictions.items():
            metrics = probability_metrics(probabilities[:repetition], validation_targets)
            checkpoints = history[model_name]
            changes = np.full(len(METRICS), np.nan)
            relative_changes = changes.copy()
            if checkpoints:
                previous = checkpoints[-1]
                changes = metrics - previous
                np.divide(changes, np.abs(previous), out=relative_changes, where=previous != 0)
            is_stable = None
            if repetition >= FIRST_STABILITY_CHECK:
                prior_changes = checkpoints[-1] - checkpoints[-2]
                is_stable = bool(np.all(np.abs(prior_changes) <= STABILITY_TOLERANCE)
                                 and np.all(np.abs(changes) <= STABILITY_TOLERANCE))
            checkpoints.append(metrics)
            checkpoint_rows.append({"model": model_name, "n_repetitions": repetition,
                                    **dict(zip(METRICS, metrics)),
                                    **{f"{name}_change": change for name, change in zip(METRICS, changes)},
                                    **{f"{name}_relative_change": change
                                       for name, change in zip(METRICS, relative_changes)},
                                    "is_stable": is_stable})
        convergence_rows.extend(checkpoint_rows)
        if all(row["is_stable"] for row in checkpoint_rows):
            break

    if not X_validation.equals(original_validation[0]) or not y_validation.equals(original_validation[1]):
        raise ValueError("The validation predictors or targets changed during resampling.")

    summary_rows = []
    for row in checkpoint_rows:
        model_name = row["model"]
        summary_rows.append({"model": model_name, "configuration": json.dumps(configurations[model_name]),
                             "bootstrap_seed": BOOTSTRAP_SEED, "estimator_seed": RANDOM_STATE,
                             "n_repetitions": row["n_repetitions"], "n_training_funds": len(funds),
                             "n_validation": len(y_validation), **{name: row[name] for name in METRICS},
                             "is_stable": row["is_stable"]})
    summary = pd.DataFrame(summary_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "bias_variance_summary.csv", index=False)
    pd.DataFrame(convergence_rows).to_csv(RESULTS_DIR / "bias_variance_convergence.csv", index=False)
    print(summary[["model", "n_repetitions", *METRICS, "is_stable"]].to_string(index=False))
    print(f"Saved bias–variance results in {perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
