"""Generate and save record-level validation predictions for tuned models."""

from pathlib import Path

import pandas as pd

from src.models.common import (
    load_training_data,
    load_evaluation_splits,
    classification_metrics,
)

from src.model_training import (
    train_random_forest,
    train_decision_tree,
    train_logistic_regression,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "predictions"

def generate_predictions(pipeline, X_validation, y_validation, threshold):
    # Generate probabilities for the positive class
    positive_class = pipeline.classes_ == 1
    probabilities = pipeline.predict_proba(X_validation)[:, positive_class].ravel()

    # Convert probabilities into binary predictions
    predictions = (probabilities >= threshold).astype(int)

    # Retain the original predictor values
    results = X_validation.copy()

    # Add a consistent record identifier
    results.insert(0, "record_id", X_validation.index)

    # Add prediction results
    results["actual_label"] = y_validation.to_numpy()
    results["predicted_label"] = predictions
    results["predicted_probability"] = probabilities
    results["threshold"] = threshold

    return results

def save_predictions(results, model_name):
    # Save record-level predictions
    output_path = RESULTS_DIR / f"{model_name}_validation_predictions.csv"
    results.to_csv(output_path, index=False)

    # Calculate evaluation metrics
    scores = classification_metrics(
        results["actual_label"],
        results["predicted_probability"].to_numpy(),
        results["threshold"].iloc[0]
    )

    # Display evaluation metrics
    summary = pd.DataFrame([scores])

    print(f"\n{model_name} validation results:")
    print(summary.to_string(index=False, float_format="{:.4f}".format))

    print(f"\nPredictions saved to: {output_path}")
    print(f"Records saved: {len(results)}")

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

    # Generate and save predictions for each model
    for model_name, train_function in models.items():

        # Train model and calculate classification threshold
        pipeline, threshold = train_function(
            training_data,
            X_train,
            y_train,
            calculate_threshold=True
        )

        # Generate record-level validation predictions
        results = generate_predictions(
            pipeline,
            X_validation,
            y_validation,
            threshold
        )

        # Save predictions and display evaluation metrics
        save_predictions(results, model_name)


if __name__ == "__main__":
    main()