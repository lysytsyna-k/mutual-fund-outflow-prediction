"""Tune logistic regression with training-only cross-validation."""

import argparse
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import pandas as pd
from .logistic_regression_common import build_regularized_model, fit_predict_probabilities, ranking_metrics
from src.preprocessing import DATASET_PATH, PREDICTOR_COLUMNS, SPLIT_COLUMN, build_logistic_preprocessor


C_VALUES = (0.1, 1.0, 10.0, 100.0)
FOLD_COUNT = 4
RESULTS_PATH = Path(__file__).resolve().parents[3] / "results" / "logistic_regression_cv.csv"
CHECKPOINT_VERSION = 2
OUTCOME_COLUMN = "next_net_outflow_rate"
OUTFLOW_QUANTILE = 0.90
CONFIG_FIELDS = ("regularization", "c", "clip_ratios", "class_weight")
KEY_FIELDS = ("fold", *CONFIG_FIELDS)
SCORE_FIELDS = ("average_precision", "roc_auc")
CSV_FIELDS = (*KEY_FIELDS, *SCORE_FIELDS, "run_id")


def chronological_folds(data: pd.DataFrame) -> list:
    """Split by reporting quarter using only available training outcomes."""
    report_dates = pd.to_datetime(data["REPORT_DATE"])
    quarters = report_dates.dt.to_period("Q")
    filing_dates = pd.to_datetime(data["FILING_DATE"])
    outcome_dates = pd.to_datetime(data["next_filing_date"])
    outflows = data[OUTCOME_COLUMN]
    folds = []
    for quarter in sorted(quarters.unique())[1:]:
        validation_rows = quarters == quarter
        first_validation_filing = filing_dates[validation_rows].min()
        training_rows = ((quarters < quarter) & (filing_dates < first_validation_filing) 
                         & (outcome_dates < first_validation_filing))
        training_outflows = outflows[training_rows]
        cutoff = training_outflows.quantile(OUTFLOW_QUANTILE)
        y_train = (training_outflows >= cutoff).astype(int)
        y_validation = (outflows[validation_rows] >= cutoff).astype(int)
        if y_train.nunique() == 2 and y_validation.nunique() == 2:
            folds.append((str(quarter), training_rows, validation_rows, y_train, y_validation))
    if len(folds) < FOLD_COUNT:
        raise ValueError(f"Expected {FOLD_COUNT} valid reporting-quarter folds but found {len(folds)}.")
    return folds[-FOLD_COUNT:]


def read_checkpoint(path: Path, run_id: str, planned: dict) -> dict:
    """Read saved scores for the current tuning run."""
    if not path.exists():
        return {}

    completed = {}
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(CSV_FIELDS):
            raise ValueError("Unexpected checkpoint columns. Use --restart to start a new run.")
        for row in reader:
            if None in row:
                raise ValueError("Unexpected checkpoint columns. Use --restart to start a new run.")
            key = tuple(row[field] for field in KEY_FIELDS)
            if row["run_id"] != run_id or key not in planned:
                raise ValueError("Training data or tuning settings changed. Use --restart to start a new run.")
            if key in completed:
                raise ValueError("Duplicate checkpoint entries. Use --restart to start a new run.")
            for field in SCORE_FIELDS:
                try:
                    score = float(row[field])
                except (TypeError, ValueError) as error:
                    raise ValueError("Incomplete checkpoint row. Use --restart to start a new run.") from error
                if not (0 <= score <= 1):
                    raise ValueError("Invalid checkpoint scores. Use --restart to start a new run.")
                row[field] = score
            completed[key] = row
    return completed


def write_checkpoint(path: Path, completed: dict) -> None:
    """Replace the checkpoint atomically after a model is scored."""
    temporary_file = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    temporary_path = Path(temporary_file.name)
    try:
        with temporary_file as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(completed.values())
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def rank_configurations(completed: dict, fold_count: int) -> pd.DataFrame:
    """Rank only configurations with all required fold scores."""
    scores = pd.DataFrame(completed.values(), columns=CSV_FIELDS)
    configurations = scores.groupby(list(CONFIG_FIELDS), as_index=False)
    results = configurations.agg(folds=("fold", "nunique"), mean_ap=("average_precision", "mean"),
                                 sd_ap=("average_precision", "std"), mean_roc_auc=("roc_auc", "mean"))
    complete_results = results.loc[results["folds"] == fold_count]
    return complete_results.sort_values("mean_ap", ascending=False, kind="stable")


def print_summary(completed: dict, fold_count: int) -> None:
    top = rank_configurations(completed, fold_count).head(10)
    summary = top.drop(columns="folds").rename(columns={"regularization": "Regularization",
                                                        "c": "C",
                                                        "clip_ratios": "Clipping",
                                                        "class_weight": "Class weight",
                                                        "mean_ap": "Mean AP",
                                                        "sd_ap": "SD AP",
                                                        "mean_roc_auc": "Mean ROC-AUC"})
    print(summary.to_string(index=False, float_format="{:.4f}".format))


def load_training_data() -> pd.DataFrame:
    """Read only the predictors and outcome fields needed for tuning."""
    columns = [*PREDICTOR_COLUMNS, OUTCOME_COLUMN, "REPORT_DATE", "FILING_DATE", "next_filing_date"]
    filters = [(SPLIT_COLUMN, "==", "Train")]
    data = pd.read_parquet(DATASET_PATH, columns=columns, filters=filters)
    finite_outcomes = data[OUTCOME_COLUMN].map(math.isfinite)
    if not finite_outcomes.all():
        raise ValueError("Training outcomes must have finite next-quarter outflow rates.")
    return data


def prepare_search(data: pd.DataFrame):
    """Plan the fold fits and fingerprint the inputs."""
    folds = chronological_folds(data)
    grid = list(product((False, True), ("L1", "L2"), C_VALUES, (None, "balanced")))
    fold_names = [fold[0] for fold in folds]
    settings = {"version": CHECKPOINT_VERSION,
                "folds": fold_names,
                "grid": grid,
                "outflow_quantile": OUTFLOW_QUANTILE,
                "models": {kind: build_regularized_model(kind, 1.0).get_params() for kind in ("L1", "L2")}}
    settings_bytes = json.dumps(settings, sort_keys=True).encode("utf-8")
    row_hashes = pd.util.hash_pandas_object(data, index=False).to_numpy()
    run_id = hashlib.sha256(settings_bytes + row_hashes.tobytes()).hexdigest()

    planned = {}
    for fold in fold_names:
        for config in grid:
            clipping, regularization, c_value, class_weight = config
            key = (fold, regularization, str(c_value), str(clipping), str(class_weight))
            planned[key] = config
    return folds, planned, run_id


def load_best_configuration(data: pd.DataFrame) -> tuple[pd.Series, list]:
    """Return the highest-AP configuration and its training folds."""
    folds, planned, run_id = prepare_search(data)
    completed = read_checkpoint(RESULTS_PATH, run_id, planned)
    if len(completed) != len(planned):
        raise ValueError("Tuning results are incomplete. Run python -m src.models.lr.tune_logistic_regression first.")
    return rank_configurations(completed, len(folds)).iloc[0], folds


def run_tuning(restart: bool = False) -> None:
    """Score the training-only grid and checkpoint every completed fold fit."""
    data = load_training_data()
    folds, planned, run_id = prepare_search(data)
    predictors = data[list(PREDICTOR_COLUMNS)].apply(pd.to_numeric, errors="raise")
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if restart:
        completed = {}
        write_checkpoint(RESULTS_PATH, completed)
    else:
        completed = read_checkpoint(RESULTS_PATH, run_id, planned)
    fold_count = len(folds)
    configuration_count = len(planned) // fold_count
    fold_names = ", ".join(fold[0] for fold in folds)
    print(f"{configuration_count} configurations across {fold_count} folds ({fold_names})")
    print(f"{len(completed)} of {len(planned)} fold fits already saved")

    for fold, training_rows, validation_rows, y_train, y_validation in folds:
        for clipping in (False, True):
            pending = []
            for key, config in planned.items():
                if key[0] == fold and config[0] == clipping and key not in completed:
                    pending.append((key, config))
            if not pending:
                continue
            print(f"{fold}, clipping={clipping}: {len(pending)} fits remaining", flush=True)
            preprocessor = build_logistic_preprocessor(clip_ratios=clipping)
            X_train = preprocessor.fit_transform(predictors.loc[training_rows])
            X_validation = preprocessor.transform(predictors.loc[validation_rows])
            for key, (_, regularization, c_value, class_weight) in pending:
                model = build_regularized_model(regularization, c_value, class_weight=class_weight)
                probabilities = fit_predict_probabilities(model, X_train, y_train, X_validation)
                scores = ranking_metrics(y_validation, probabilities)
                completed[key] = {"fold": fold, "regularization": regularization,
                                  "c": str(c_value), "clip_ratios": str(clipping),
                                  "class_weight": str(class_weight),
                                  "average_precision": scores["Average Precision"],
                                  "roc_auc": scores["ROC-AUC"], "run_id": run_id}
                write_checkpoint(RESULTS_PATH, completed)

    print_summary(completed, fold_count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    run_tuning(restart=args.restart)