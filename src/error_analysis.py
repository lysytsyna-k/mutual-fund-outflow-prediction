"""Analyze classification errors across tuned models using validation predictions."""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]

PREDICTIONS_DIR = PROJECT_DIR / "results" / "predictions"
RESULTS_DIR = PROJECT_DIR / "results" / "error_analysis"

def load_predictions(model_name):
    # Construct path to saved predictions
    file_path = PREDICTIONS_DIR / f"{model_name}_validation_predictions.csv"

    # Load predictions into a DataFrame
    predictions = pd.read_csv(file_path)

    return predictions

def categorize_predictions(predictions):
    results = predictions.copy()

    actual = results["actual_label"]
    predicted = results["predicted_label"]

    results.loc[(actual == 1) & (predicted == 1), "outcome"] = "TP"
    results.loc[(actual == 0) & (predicted == 0), "outcome"] = "TN"
    results.loc[(actual == 0) & (predicted == 1), "outcome"] = "FP"
    results.loc[(actual == 1) & (predicted == 0), "outcome"] = "FN"

    return results

def plot_confusion_matrix(results, model_name):
    # Calculate confusion matrix
    matrix = confusion_matrix(
        results["actual_label"],
        results["predicted_label"],
        labels=[0, 1]
    )

    # Create visualization
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["No Large Outflow", "Large Outflow"]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display.plot(ax=ax, cmap="Blues", colorbar=False)

    # Format title
    model_title = model_name.replace("_", " ").title()
    ax.set_title(f"{model_title} - Validation Confusion Matrix")

    # Save visualization
    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / f"{model_name}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

def summarize_errors(results, model_name):
    # Count each classification outcome
    counts = results["outcome"].value_counts()

    tp = counts.get("TP", 0)
    tn = counts.get("TN", 0)
    fp = counts.get("FP", 0)
    fn = counts.get("FN", 0)

    total = len(results)

    # Summarize classification errors
    summary = {
        "model": model_name,
        "total_records": total,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "total_errors": fp + fn,
        "error_rate": (fp + fn) / total,
        "false_positive_rate": fp / (fp + tn),
        "false_negative_rate": fn / (fn + tp)
    }

    return summary

def summarize_error_features(results, model_name):
    # Select features to investigate
    features = [
        "NET_ASSETS",
        "asset_growth_rate",
        "current_outflow_rate",
        "current_redemption_rate",
        "prior_outflow_rate",
        "mean_outflow_rate_3q",
        "outflow_rate_volatility_3q",
        "observed_outflow_streak"
    ]

    # Calculate median feature values for each outcome
    summary = results.groupby("outcome")[features].median()

    # Transpose so each row represents a feature
    summary = summary.T

    # Arrange classification outcomes for comparison
    summary = summary.reindex(columns=["TN", "FP", "TP", "FN"])

    # Calculate differences between incorrect and correct predictions
    summary["FP_minus_TN"] = summary["FP"] - summary["TN"]
    summary["FN_minus_TP"] = summary["FN"] - summary["TP"]

    # Save results
    summary.index.name = "feature"

    summary.to_csv(
        RESULTS_DIR / f"{model_name}_error_feature_summary.csv"
    )

    return summary

def plot_error_features(results, model_name):
    # Select features and descriptive labels
    features = {
        "current_outflow_rate": "Current Outflow Rate",
        "current_redemption_rate": "Current Redemption Rate",
        "prior_outflow_rate": "Prior Outflow Rate",
        "NET_ASSETS": "Net Assets"
    }

    outcomes = ["TN", "FP", "TP", "FN"]

    # Create a 2x2 figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for ax, (feature, label) in zip(axes.flatten(), features.items()):

        # Extract feature values for each classification outcome
        groups = [
            results.loc[
                results["outcome"] == outcome, feature
            ].dropna()
            for outcome in outcomes
        ]

        # Create boxplot
        ax.boxplot(
            groups,
            tick_labels=outcomes,
            showfliers=False
        )

        ax.set_title(label)
        ax.set_xlabel("Classification Outcome")
        ax.set_ylabel(label)

    # Format figure title
    model_title = model_name.replace("_", " ").title()
    fig.suptitle(f"{model_title} - Feature Distributions by Outcome")

    # Save visualization
    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / f"{model_name}_error_feature_distributions.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

def summarize_missing_features(results, model_name):
    # Exclude non-feature columns
    excluded_columns = [
        "record_id",
        "actual_label",
        "predicted_label",
        "predicted_probability",
        "threshold",
        "outcome"
    ]

    features = results.columns.difference(excluded_columns)

    # Identify missing feature values
    missing = results[features].isna()

    # Calculate missing value proportions by outcome
    summary = missing.groupby(results["outcome"]).mean().T

    # Arrange classification outcomes
    summary = summary.reindex(columns=["TN", "FP", "TP", "FN"])

    # Calculate differences in missingness
    summary["FP_minus_TN"] = summary["FP"] - summary["TN"]
    summary["FN_minus_TP"] = summary["FN"] - summary["TP"]

    # Save results
    summary.index.name = "feature"

    summary.to_csv(
        RESULTS_DIR / f"{model_name}_missing_feature_summary.csv"
    )

    return summary

def compare_model_errors(model_results):
    # Create a DataFrame using the first model's record IDs and labels
    first_model = next(iter(model_results.values()))

    comparison = first_model[
        ["record_id", "actual_label"]
    ].copy()

    # Add classification outcomes for each model
    for model_name, results in model_results.items():

        outcomes = results[
            ["record_id", "actual_label", "outcome"]
        ].rename(columns={"outcome": model_name})

        comparison = comparison.merge(
            outcomes,
            on=["record_id", "actual_label"],
            how="left",
            validate="one_to_one"
        )

    model_names = list(model_results.keys())

    # Verify that all records have outcomes for every model
    if comparison[model_names].isna().any().any():
        raise ValueError("Prediction records do not align across models.")

    # Count how many models misclassified each record
    comparison["models_incorrect"] = (
        comparison[model_names].isin(["FP", "FN"]).sum(axis=1)
    )

    # Save record-level comparison
    comparison.to_csv(
        RESULTS_DIR / "cross_model_error_comparison.csv",
        index=False
    )

    # Summarize shared classification errors
    summary = (
        comparison["models_incorrect"]
        .value_counts()
        .reindex([0, 1, 2, 3], fill_value=0)
        .sort_index()
        .rename_axis("models_incorrect")
        .reset_index(name="record_count")
    )

    summary["proportion"] = (
        summary["record_count"] / len(comparison)
    )

    # Save summary
    summary.to_csv(
        RESULTS_DIR / "cross_model_error_summary.csv",
        index=False
    )

    return summary

def plot_cross_model_errors(summary):
    # Define descriptive labels
    labels = [
        "All Correct",
        "One Incorrect",
        "Two Incorrect",
        "All Incorrect"
    ]

    # Convert proportions to percentages
    percentages = summary["proportion"] * 100

    # Create bar chart
    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(labels, percentages)

    # Add percentage labels above bars
    ax.bar_label(bars, fmt="%.1f%%", padding=3)

    ax.set_xlabel("Classification Agreement")
    ax.set_ylabel("Percentage of Validation Records")
    ax.set_title("Classification Errors Across Models")
    ax.set_ylim(0, 100)

    # Save visualization
    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / "cross_model_error_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

def main() -> None:
    # Create output directory
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Define models
    models = [
        "random_forest",
        "decision_tree",
        "logistic_regression"
    ]

    error_summaries = []
    model_results = {}

    # Perform error analysis for each model
    for model_name in models:

        print(f"\nAnalyzing {model_name}...")

        predictions = load_predictions(model_name)
        results = categorize_predictions(predictions)

        # Store categorized predictions
        model_results[model_name] = results

        # Generate confusion matrix
        plot_confusion_matrix(results, model_name)

        # Summarize classification errors
        summary = summarize_errors(results, model_name)
        error_summaries.append(summary)

        # Analyze feature distributions
        summarize_error_features(results, model_name)
        plot_error_features(results, model_name)

        # Analyze missing feature values
        summarize_missing_features(results, model_name)

    # Save consolidated classification error summary
    error_summary = pd.DataFrame(error_summaries)

    error_summary.to_csv(
        RESULTS_DIR / "classification_error_summary.csv",
        index=False
    )

    # Compare errors across models
    cross_model_summary = compare_model_errors(model_results)
    plot_cross_model_errors(cross_model_summary)

    # Display results
    print("\nClassification Error Summary:")
    print(error_summary.to_string(
        index=False,
        float_format="{:.4f}".format
    ))

    print("\nCross-Model Error Summary:")
    print(cross_model_summary.to_string(
        index=False,
        float_format="{:.4f}".format
    ))

    print(f"\nError analysis results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()