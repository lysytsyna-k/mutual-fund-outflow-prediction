"""Logistic Regression training."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from preprocessing import (build_logistic_preprocessor, load_modeling_dataset, split_modeling_dataset)


def main() -> None:
    dataset = load_modeling_dataset()
    splits = split_modeling_dataset(dataset)
    X_train, y_train = splits["Train"]
    X_validation, y_validation = splits["Validation"]
    preprocessor = build_logistic_preprocessor(clip_ratios=False)
    print(f"Train: {len(X_train)} observations")
    print(f"Validation: {len(X_validation)} observations")

    pipeline = Pipeline([("preprocessing", preprocessor), ("logistic_regression", LogisticRegression(max_iter=1000))])
    pipeline.fit(X_train, y_train)
    print(f"LR trained on {len(X_train): } observations.")

    validation_prob = pipeline.predict_proba(X_validation)
    positive_prob = validation_prob[:, pipeline.classes_ == 1].ravel()
    validation_pred = pipeline.predict(X_validation)
    print(f"First 5 positive-class probabilities: {positive_prob[:5]}")
    print(f"First 5 binary predictions: {validation_pred[:5]}")
    print(f"Predicted as positive: {(validation_pred == 1).sum()}")


if __name__ == "__main__":
    main()
