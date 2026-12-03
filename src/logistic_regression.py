"""Train logistic regression models and compare regularization settings."""

import warnings
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from preprocessing import (build_logistic_preprocessor, load_modeling_dataset, split_modeling_dataset,)


C_VALUES = (0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0)
COMPARISON_C = 100.0
MAX_ITER = 1000
RANDOM_STATE = 42


def build_pipeline(model: LogisticRegression, *, clip_ratios: bool = False) -> Pipeline:
    """Pair a logistic regression estimator with the shared preprocessor."""
    return Pipeline([("preprocessing", build_logistic_preprocessor(clip_ratios=clip_ratios)),
                     ("logistic_regression", model)])


def build_regularized_model(regularization: str, c: float) -> LogisticRegression:
    """Build an estimator with the settings shared by the L1 and L2 sweeps."""
    return LogisticRegression(l1_ratio={"L1": 1.0, "L2": 0.0}[regularization], solver="liblinear",
                              C=c, max_iter=MAX_ITER, random_state=RANDOM_STATE)


def fit_and_evaluate( model: LogisticRegression | Pipeline, X_train: pd.DataFrame, y_train: pd.Series,
                     X_validation: pd.DataFrame, y_validation: pd.Series, *, configuration: str,
                     regularization: str) -> dict:
    """Fit on training data and summarize validation ranking metrics."""
    with warnings.catch_warnings():
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_train, y_train)
    probab = model.predict_proba(X_validation)
    positive_probab = probab[:, model.classes_ == 1].ravel()
    estimator = model.named_steps["logistic_regression"] if isinstance(model, Pipeline) else model

    return {"Configuration": configuration, "Regularization": regularization, "C": estimator.C,
            "Features": estimator.n_features_in_, "Nonzero coefficients": int((estimator.coef_[0] != 0).sum()),
            "Average Precision": average_precision_score(y_validation, positive_probab),
            "ROC-AUC": roc_auc_score(y_validation, positive_probab)}


def run_regularization_sweep(regularization: str, X_train: pd.DataFrame, y_train: pd.Series,
                             X_validation: pd.DataFrame, y_validation: pd.Series) -> tuple[list[dict], dict[float, Pipeline]]:
    """Evaluate each C and retain its fitted pipeline for follow-up comparisons."""
    results = []
    fitted_pipelines = {}
    for c in C_VALUES:
        pipeline = build_pipeline(build_regularized_model(regularization, c))
        results.append(fit_and_evaluate(
            pipeline, X_train, y_train, X_validation, y_validation,
            configuration="All features", regularization=regularization))
        fitted_pipelines[c] = pipeline
    return results, fitted_pipelines


def main() -> None:
    splits = split_modeling_dataset(load_modeling_dataset())
    X_train, y_train = splits["Train"]
    X_validation, y_validation = splits["Validation"]

    baseline = build_pipeline(LogisticRegression(max_iter=MAX_ITER))
    baseline_result = fit_and_evaluate(baseline, X_train, y_train, X_validation, y_validation,
                                       configuration="Original baseline", regularization="L2")
    baseline_predictions = baseline.predict(X_validation)
    baseline_result.update({"Precision": precision_score(y_validation, baseline_predictions, zero_division=0),
                            "Recall": recall_score(y_validation, baseline_predictions, zero_division=0),
                            "F1": f1_score(y_validation, baseline_predictions, zero_division=0)})
    print("\nOriginal L2 baseline validation metrics")
    print(pd.DataFrame([baseline_result]).to_string(index=False, float_format="{:.2f}".format))

    l1_results, l1_pipelines = run_regularization_sweep("L1", X_train, y_train, X_validation, y_validation)
    l2_results, _ = run_regularization_sweep("L2", X_train, y_train, X_validation, y_validation)
    sweep_results = pd.DataFrame(l1_results + l2_results)
    comparison = sweep_results.pivot(index="C", columns="Regularization", values=["Average Precision", "ROC-AUC"])
    print("\nL1 and L2 validation scores by C")
    print(comparison.to_string(float_format="{:.2f}".format))

    selection_pipeline = l1_pipelines[COMPARISON_C]
    selection_preprocessor = selection_pipeline.named_steps["preprocessing"]
    selection_model = selection_pipeline.named_steps["logistic_regression"]
    selected_columns = selection_preprocessor.get_feature_names_out()[selection_model.coef_[0] != 0]
    X_train_selected = selection_preprocessor.transform(X_train).loc[:, selected_columns]
    X_validation_selected = selection_preprocessor.transform(X_validation).loc[:, selected_columns]
    selected_l2_result = fit_and_evaluate(build_regularized_model("L2", COMPARISON_C),
                                          X_train_selected, y_train, X_validation_selected, y_validation,
                                          configuration="L1-selected features", regularization="L2")

    reference_results = sweep_results.loc[sweep_results["C"] == COMPARISON_C].to_dict("records")
    print(f"\nValidation comparison at C={COMPARISON_C:g}")
    print(pd.DataFrame([*reference_results, selected_l2_result]).to_string(index=False, float_format="{:.2f}".format))

if __name__ == "__main__":
    main()
