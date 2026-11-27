"""Load modeling data, prepare chronological splits, and preprocess predictors with optional clipping, median imputation, and scaling."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "modeling_dataset.parquet"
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


def build_logistic_preprocessor(*, clip_ratios: bool = False) -> Pipeline:
    """Impute and scale numeric predictors and encode reporting quarter."""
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


def summarize_training_predictors(X_train: pd.DataFrame) -> pd.DataFrame:
    """Report missingness, infinities, and finite ranges for training predictors."""
    rows = []
    for predictor, values in X_train.items():
        numeric_values = values
        if pd.api.types.infer_dtype(values, skipna=True) == "decimal":
            numeric_values = pd.to_numeric(values)
        positive_infinity = numeric_values.eq(float("inf"))
        negative_infinity = numeric_values.eq(float("-inf"))
        row = {"Predictor": predictor, "Dtype": str(values.dtype), "Missing (%)": 100 * values.isna().mean(),
               "+Inf": positive_infinity.sum(), "-Inf": negative_infinity.sum(), "Min": float("nan"),
               "Median": float("nan"), "Max": float("nan"), "Extreme range": ""}
        if pd.api.types.is_numeric_dtype(numeric_values):
            finite = numeric_values[numeric_values.notna() & ~positive_infinity & ~negative_infinity]
            if not finite.empty:
                minimum, maximum = finite.min(), finite.max()
                quartiles = finite.quantile([0.25, 0.75])
                iqr = quartiles.loc[0.75] - quartiles.loc[0.25]
                row.update({"Min": minimum, "Median": finite.median(), "Max": maximum})
                if maximum - minimum > 100 * iqr:
                    row["Extreme range"] = "Yes"
        rows.append(row)
    return pd.DataFrame(rows).set_index("Predictor")


def check_extreme_training_ratios(training: pd.DataFrame) -> None:
    """Show the five largest absolute values and their calculation inputs."""
    ratio_inputs = {"asset_growth_rate": ["NET_ASSETS"], 
                    "current_outflow_rate": 
                    ["net_outflow", "quarterly_redemptions", "quarterly_sales", 
                     "quarterly_reinvestments"]}
    denominator = "previous_net_assets"
    for ratio, inputs in ratio_inputs.items():
        values = training[ratio]
        finite = values[values.abs().lt(float("inf"))]
        extreme_rows = finite.abs().nlargest(5).index
        previous_assets = pd.to_numeric(training.loc[finite.index, denominator])
        bottom_percentile = previous_assets.quantile(0.01)
        median = previous_assets.median()
        rows = training.loc[extreme_rows, ["SERIES_ID", "REPORT_DATE", ratio, denominator, *inputs]]
        extreme_denominators = previous_assets.loc[extreme_rows]
        small_count = extreme_denominators.le(bottom_percentile).sum()
        print(f"\n{ratio} | Top {len(rows)} by absolute value")
        print(rows.to_string(index=False, float_format="{:.6g}".format))
        print(f"Previous net assets among training rows with a finite ratio "
              f"(1st percentile ${bottom_percentile:,.2f}, median ${median:,.2f}).")
        print(f"{small_count} of {len(rows)} extreme rows are at or below the 1st percentile.")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extreme-ratios", action="store_true", help="Check the inputs to extreme training ratios.")
    mode.add_argument("--clip-ratios", action="store_true", help="Demonstrate optional financial ratio clipping.")
    args = parser.parse_args()
    dataset = load_modeling_dataset()
    splits = split_modeling_dataset(dataset)
    if args.extreme_ratios:
        X_train, _ = splits["Train"]
        check_extreme_training_ratios(dataset.loc[X_train.index])
        return

    if args.clip_ratios:
        X_train, _ = splits["Train"]
        clipper = FinancialRatioClipper().fit(X_train)
        for label, (X, _) in splits.items():
            clipped = clipper.transform(X)
            if label in ("Train", "Validation"):
                columns = list(FINANCIAL_RATIO_COLUMNS)
                changed = X[columns].notna() & X[columns].ne(clipped[columns])
                print(f"{label}: {changed.sum().sum():,} values clipped")
        return

    print(f"{'Split':<12} {'Observations':>12} {'Predictors':>10} {'Positive targets':>16}")
    for label, (X, y) in splits.items():
        display_label = "Training" if label == "Train" else label
        print(f"{display_label:<12} {len(y):>12} {X.shape[1]:>10} {y.eq(1).sum():>16,}")

    X_train, _ = splits["Train"]
    diagnostics = summarize_training_predictors(X_train)
    print("\nTraining predictor diagnostics")
    print(diagnostics.to_string(na_rep="-", formatters={"Missing (%)": "{:.2f}".format}, float_format="{:.6g}".format))

    preprocessor = build_logistic_preprocessor(clip_ratios=False).fit(X_train)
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
