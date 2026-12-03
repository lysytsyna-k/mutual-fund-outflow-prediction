"""Build and score logistic regression models."""

import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from src.preprocessing import build_logistic_preprocessor


MAX_ITER = 1000
RANDOM_STATE = 42


def build_pipeline(model: LogisticRegression, clip_ratios: bool = False) -> Pipeline:
    """Pair the estimator with the shared preprocessor."""
    preprocessor = build_logistic_preprocessor(clip_ratios=clip_ratios)
    steps = [("preprocessing", preprocessor), ("logistic_regression", model)]
    return Pipeline(steps)


def build_regularized_model(regularization: str, c: float, class_weight: str | None = None) -> LogisticRegression:
    """Build a regularized logistic regression estimator."""
    l1_ratio = {"L1": 1.0, "L2": 0.0}[regularization]
    return LogisticRegression(l1_ratio=l1_ratio, solver="liblinear", C=c, max_iter=MAX_ITER,
                              random_state=RANDOM_STATE, class_weight=class_weight)


def fit_predict_probabilities(model: LogisticRegression | Pipeline, X_train: pd.DataFrame, y_train: pd.Series, X_score: pd.DataFrame) -> np.ndarray:
    """Fit on training rows and predict positive-class probabilities."""
    with warnings.catch_warnings():
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_score)
    positive_class = model.classes_ == 1
    return probabilities[:, positive_class].ravel()


def ranking_metrics(y: pd.Series, probabilities: np.ndarray) -> dict:
    """Calculate Average Precision and ROC-AUC."""
    return {"Average Precision": average_precision_score(y, probabilities), "ROC-AUC": roc_auc_score(y, probabilities)}
