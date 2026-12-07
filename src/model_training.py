"""Shared functions for building and training tuned classification models."""

from src.models.common import (
    build_pipeline,
    select_training_threshold,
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

def train_random_forest(training_data, X_train, y_train, calculate_threshold=False):
    # Load optimal configuration
    best, folds = load_best_rf_configuration(training_data)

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

    threshold = None

    if calculate_threshold:
        print("Calculating classification threshold...")
        threshold = select_training_threshold(
            pipeline, training_data, folds
        )

    # Train the pipeline
    print("Training Random Forest...")
    pipeline.fit(X_train, y_train)
    print("Training complete.")

    return pipeline, threshold

def train_decision_tree(training_data, X_train, y_train, calculate_threshold=False):
    # Load optimal configuration
    best, folds = load_best_dt_configuration(training_data)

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

    threshold = None

    if calculate_threshold:
        print("Calculating classification threshold...")
        threshold = select_training_threshold(
            pipeline, training_data, folds
        )

    # Train the pipeline
    print("Training Decision Tree...")
    pipeline.fit(X_train, y_train)
    print("Training complete.")

    return pipeline, threshold

def train_logistic_regression(training_data, X_train, y_train, calculate_threshold=False):
    # Load optimal configuration
    best, folds = load_best_lr_configuration(training_data)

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

    threshold = None

    if calculate_threshold:
        print("Calculating classification threshold...")
        threshold = select_training_threshold(
            pipeline, training_data, folds
        )

    # Train the pipeline
    print("Training Logistic Regression...")
    pipeline.fit(X_train, y_train)
    print("Training complete.")

    return pipeline, threshold