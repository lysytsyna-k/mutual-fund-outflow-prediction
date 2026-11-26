"""Load the modeling dataset and prepare predictors and targets by saved split."""

from pathlib import Path
import pandas as pd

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


def load_modeling_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Read the saved modeling dataset."""
    return pd.read_parquet(path)


def split_modeling_dataset(dataset: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Return an (X, y) pair for each saved split label."""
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

    splits = {}
    for label in SPLIT_LABELS:
        rows = assignments.eq(label)
        X = dataset.loc[rows, list(PREDICTOR_COLUMNS)]
        y = dataset.loc[rows, TARGET_COLUMN]
        splits[label] = (X, y)
    return splits


def main() -> None:
    splits = split_modeling_dataset(load_modeling_dataset())
    print(f"{'Split':<12} {'Observations':>12} {'Predictors':>10} {'Positive targets':>16}")
    for label, (X, y) in splits.items():
        display_label = "Training" if label == "Train" else label
        print(f"{display_label:<12} {len(y):>12,} {X.shape[1]:>10} {y.eq(1).sum():>16,}")


if __name__ == "__main__":
    main()
