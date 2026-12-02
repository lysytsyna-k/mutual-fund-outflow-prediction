"""Logistic Regression training."""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score, roc_auc_score)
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
    print(f"LR trained on {len(X_train)} observations.")

    validation_prob = pipeline.predict_proba(X_validation)
    positive_prob = validation_prob[:, pipeline.classes_ == 1].ravel()
    validation_pred = pipeline.predict(X_validation)
    print(f"First 5 positive-class probabilities: {positive_prob[:5]}")
    print(f"First 5 binary predictions: {validation_pred[:5]}")
    print(f"Predicted as positive: {(validation_pred == 1).sum()}")

    avg_precision = average_precision_score(y_validation, positive_prob)
    roc_auc = roc_auc_score(y_validation, positive_prob)
    precision = precision_score(y_validation, validation_pred, zero_division=0)
    recall = recall_score(y_validation, validation_pred, zero_division=0)
    f1 = f1_score(y_validation, validation_pred, zero_division=0)
    print(f"Validation Average Precision: {avg_precision:.2f}")
    print(f"Validation ROC-AUC: {roc_auc:.2f}")
    print(f"Validation Precision: {precision:.2f}")
    print(f"Validation Recall: {recall:.2f}")
    print(f"Validation F1: {f1:.2f}")


if __name__ == "__main__":
    main()
