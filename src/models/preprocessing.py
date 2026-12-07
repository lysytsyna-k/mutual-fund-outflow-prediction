"""Load modeling data, prepare chronological splits, and preprocess predictors with optional clipping, median imputation, and scaling."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "modeling_dataset.parquet"
TARGET_COLUMN = "large_outflow_next_quarter"
SPLIT_COLUMN = "split"
SPLIT_LABELS = ("Train", "Validation", "Test")

# Allowlist from feature_groups in Notebook 03. These features use current or historical data and exclude identifiers, outcomes, and audit fields.
PREDICTOR_COLUMNS = ("NET_ASSETS", "log_net_assets", "asset_growth_rate", "quarterly_sales",
                     "quarterly_redemptions", "quarterly_reinvestments", "current_sales_rate",
                     "current_redemption_rate", "current_reinvestment_rate", "net_outflow",
                     "current_outflow_rate", "prior_outflow_rate", "mean_outflow_rate_2q",
                     "mean_outflow_rate_3q", "outflow_rate_volatility_3q", "outflow_rate_change",
                     "redemption_rate_change", "sales_rate_change", "observed_outflow_streak",
                     "reporting_quarter", "available_report_count")

FINANCIAL_RATIO_COLUMNS = ("asset_growth_rate", "current_sales_rate", "current_redemption_rate",
                           "current_reinvestment_rate", "current_outflow_rate", "prior_outflow_rate",
                           "mean_outflow_rate_2q", "mean_outflow_rate_3q", "outflow_rate_volatility_3q",
                           "outflow_rate_change", "redemption_rate_change", "sales_rate_change")


class FinancialRatioClipper(TransformerMixin, BaseEstimator):
    """Clip financial ratios to quantiles learned from training predictors."""

    def __init__(self, lower_quantile=0.005, upper_quantile=0.995):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: pd.DataFrame, y=None):
        if not 0 <= self.lower_quantile < self.upper_quantile <= 1:
            raise ValueError("Quantiles must satisfy 0 <= lower_quantile < upper_quantile <= 1.")

        ratios = X.loc[:, list(FINANCIAL_RATIO_COLUMNS)].replace([float("-inf"), float("inf")], float("nan"))
        bounds = ratios.quantile([self.lower_quantile, self.upper_quantile])
        self.lower_bounds_ = bounds.iloc[0]
        self.upper_bounds_ = bounds.iloc[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["lower_bounds_", "upper_bounds_"])
        clipped = X.copy()
        columns = list(FINANCIAL_RATIO_COLUMNS)
        clipped[columns] = X[columns].clip(lower=self.lower_bounds_, upper=self.upper_bounds_, axis="columns")
        return clipped


def build_preprocessor(*, clip_ratios: bool = False) -> Pipeline:
    """Optionally clip ratios, impute and scale numeric predictors, and encode reporting quarter."""
    scaled_columns = [column for column in PREDICTOR_COLUMNS if column != "reporting_quarter"]
    numeric_pipeline = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())])
    quarter_encoder = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    columns = ColumnTransformer([("numeric", numeric_pipeline, scaled_columns), ("quarter", quarter_encoder, ["reporting_quarter"])],
                                 verbose_feature_names_out=False).set_output(transform="pandas")
    return Pipeline([("clip_ratios", FinancialRatioClipper() if clip_ratios else "passthrough"), ("columns", columns)])


def load_modeling_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Read the saved modeling dataset."""
    return pd.read_parquet(path)


def split_modeling_dataset(dataset: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Return numeric predictors and targets for each saved split label."""
    required_columns = {*PREDICTOR_COLUMNS, TARGET_COLUMN, SPLIT_COLUMN}
    missing_columns = required_columns.difference(dataset.columns)
    if missing_columns:
        raise ValueError(f"Missing modeling columns: {sorted(missing_columns)}")

    if not dataset[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError(f"{TARGET_COLUMN} must contain only 0 and 1.")

    assignments = dataset[SPLIT_COLUMN]
    saved_counts = assignments.value_counts(dropna=False).to_dict()
    if set(saved_counts) != set(SPLIT_LABELS):
        raise ValueError(f"Expected split labels {SPLIT_LABELS}; found {saved_counts}.")

    predictors = dataset[list(PREDICTOR_COLUMNS)].apply(pd.to_numeric, errors="raise")

    splits = {}
    for label in SPLIT_LABELS:
        rows = assignments.eq(label)
        X = predictors.loc[rows]
        y = dataset.loc[rows, TARGET_COLUMN]
        splits[label] = (X, y)
    return splits


def main() -> None:
    dataset = load_modeling_dataset()
    splits = split_modeling_dataset(dataset)
    X_train, _ = splits["Train"]
    preprocessor = build_preprocessor(clip_ratios=False).fit(X_train)
    X_validation, _ = splits["Validation"]
    train_transformed = preprocessor.transform(X_train)
    validation_transformed = preprocessor.transform(X_validation)
    if not train_transformed.columns.equals(validation_transformed.columns):
        raise ValueError("Training and validation have different transformed columns.")

    print("\nPreprocessing verification")
    for label, X, transformed in (("Train", X_train, train_transformed), ("Validation", X_validation, validation_transformed)):
        if not transformed.index.equals(X.index):
            raise ValueError(f"{label} observations changed during preprocessing.")
        if not np.isfinite(transformed.to_numpy()).all():
            raise ValueError(f"{label} contains missing or infinite values after preprocessing.")
        print(f"{label:<12} {len(transformed):} observations, {transformed.shape[1]} features, all values finite")

if __name__ == "__main__":
    main()
