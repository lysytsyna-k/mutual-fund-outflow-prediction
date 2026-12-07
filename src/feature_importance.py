"""Evaluate feature importance using permutation importance."""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

from src.models.common import (
    build_pipeline,
    load_evaluation_splits,
    load_training_data,
    RANDOM_STATE,
)

from src.models.rf.tune_random_forest import (
    build_random_forest,
    load_best_configuration as load_best_rf_configuration,
)

from src.models.dt.tune_decision_tree import (
    build_decision_tree,
    load_best_configuration as load_best_dt_configuration,
)

from src.models.lr.logistic_regression_common import (
    build_regularized_model,
)

from src.models.lr.tune_logistic_regression import (
    load_best_configuration as load_best_lr_configuration,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "feature_importance"

def train_random_forest(training_data, X_train, y_train):
    # Load optimal configuration
    best, _ = load_best_rf_configuration(training_data)

    # Extract hyperparameters
    n_estimators = int(best["n_estimators"])
    max_depth = None if best["max_depth"] == "None" else int(best["max_depth"])
    min_samples_leaf = int(best["min_samples_leaf"])
    max_features = best["max_features"]

    if max_features != "sqrt":
        max_features = float(max_features)

    class_weight = best["class_weight"]

    if class_weight == "None":
        class_weight = None

    # Construct Random Forest
    model = build_random_forest(
        n_estimators,
        max_depth,
        min_samples_leaf,
        max_features,
        class_weight
    )

    # Build preprocessing and modeling pipeline
    pipeline = build_pipeline(
        model,
        "random_forest",
        clip_ratios=False
    )

    # Train the pipeline
    print("Training Random Forest...")
    pipeline.fit(X_train, y_train)
    print("Training complete.")

    return pipeline

def train_decision_tree(training_data, X_train, y_train):
    # Load optimal configuration
    best, _ = load_best_dt_configuration(training_data)

    # Extract hyperparameters
    max_depth = int(best["max_depth"])
    min_samples_leaf = int(best["min_samples_leaf"])
    class_weight = best["class_weight"]

    if class_weight == "None":
        class_weight = None

    # Construct Decision Tree
    model = build_decision_tree(
        max_depth,
        min_samples_leaf,
        class_weight
    )

    # Build preprocessing and modeling pipeline
    pipeline = build_pipeline(
        model,
        "decision_tree",
        clip_ratios=False
    )

    # Train the pipeline
    print("Training Decision Tree...")
    pipeline.fit(X_train, y_train)
    print("Training complete.")

    return pipeline

def train_logistic_regression(training_data, X_train, y_train):
    # Load optimal configuration
    best, _ = load_best_lr_configuration(training_data)

    # Extract hyperparameters
    regularization = best["regularization"]
    c_value = float(best["c"])
    clipping = best["clip_ratios"] == "True"
    class_weight = best["class_weight"]

    if class_weight == "None":
        class_weight = None

    # Construct Logistic Regression
    model = build_regularized_model(
        regularization,
        c_value,
        class_weight=class_weight
    )

    # Build preprocessing and modeling pipeline
    pipeline = build_pipeline(
        model,
        "logistic_regression",
        clip_ratios=clipping
    )

    # Train the pipeline
    print("Training Logistic Regression...")
    pipeline.fit(X_train, y_train)
    print("Training complete.")

    return pipeline

def calculate_feature_importance(pipeline, X_validation, y_validation):
    print("Calculating permutation importance...")

    importance = permutation_importance(
        pipeline,
        X_validation,
        y_validation,
        scoring="average_precision",
        n_repeats=10,
        random_state=RANDOM_STATE
    )

    print("Permutation importance complete.")

    # Organize feature importance results
    results = pd.DataFrame({
        "feature": X_validation.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std
    })

    # Rank features by importance
    results = results.sort_values(
        by="importance_mean",
        ascending=False
    ).reset_index(drop=True)

    return results

def save_results(results, model_name):
    results.to_csv(
        RESULTS_DIR / f"{model_name}_feature_importance.csv",
        index=False
    )

    print(results.to_string(index=False))

def plot_feature_importance(results, model_name):
    plot_data = results.sort_values("importance_mean")

    plt.figure(figsize=(10, 8))

    plt.barh(
        plot_data["feature"],
        plot_data["importance_mean"],
        xerr=plot_data["importance_std"],
        capsize=3
    )

    plt.axvline(0, color="black", linewidth=0.8)

    plt.xlabel("Mean Decrease in Average Precision")
    plt.ylabel("Feature")

    model_title = model_name.replace("_", " ").title()
    plt.title(f"{model_title} - Permutation Feature Importance")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{model_name}_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

def plot_combined_feature_importance():
    # Load saved feature importance results
    rf = pd.read_csv(
        RESULTS_DIR / "random_forest_feature_importance.csv"
    )

    dt = pd.read_csv(
        RESULTS_DIR / "decision_tree_feature_importance.csv"
    )

    lr = pd.read_csv(
        RESULTS_DIR / "logistic_regression_feature_importance.csv"
    )

    # Select and rename importance columns
    rf = rf.set_index("feature")["importance_mean"]
    dt = dt.set_index("feature")["importance_mean"]
    lr = lr.set_index("feature")["importance_mean"]

    # Combine results into one DataFrame
    combined = pd.DataFrame({
        "Random Forest": rf,
        "Decision Tree": dt,
        "Logistic Regression": lr
    })

    # Rank features by average importance across models
    combined["mean_importance"] = combined.mean(axis=1)

    combined = combined.sort_values("mean_importance")

    combined = combined.drop(columns="mean_importance")

    # Save combined results
    combined.to_csv(
        RESULTS_DIR / "combined_feature_importance.csv"
    )

    # Plot combined feature importance
    # Select the top 10 features for visualization
    plot_data = combined.tail(10).copy()

    # Format feature names for readability
    plot_data.index = (
        plot_data.index
        .str.replace("_", " ")
        .str.capitalize()
    )

    # Plot combined feature importance
    ax = plot_data.plot.barh(figsize=(10, 5), width=0.8)

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean Decrease in Average Precision")
    ax.set_ylabel("Feature")
    ax.set_title("Top 10 Features by Mean Permutation Importance")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "combined_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

def main() -> None:
    # Create output directory
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    training_data = load_training_data()
    X_train, y_train, X_validation, y_validation = load_evaluation_splits()

    # Define models and their training functions
    models = {
        "random_forest": train_random_forest,
        "decision_tree": train_decision_tree,
        "logistic_regression": train_logistic_regression
    }

    # Evaluate feature importance for each model
    for model_name, train_function in models.items():

        pipeline = train_function(
            training_data,
            X_train,
            y_train
        )

        results = calculate_feature_importance(
            pipeline,
            X_validation,
            y_validation
        )

        save_results(results, model_name)
        plot_feature_importance(results, model_name)

    # Compare feature importance across models
    plot_combined_feature_importance()

if __name__ == "__main__":
    main()