"""Build logistic regression models."""

from sklearn.linear_model import LogisticRegression
from src.models.common import RANDOM_STATE


MAX_ITER = 1000


def build_regularized_model(regularization: str, c: float, class_weight: str | None = None) -> LogisticRegression:
    """Build a regularized logistic regression estimator."""
    l1_ratio = {"L1": 1.0, "L2": 0.0}[regularization]
    return LogisticRegression(l1_ratio=l1_ratio, solver="liblinear", C=c, max_iter=MAX_ITER,
                              random_state=RANDOM_STATE, class_weight=class_weight)
