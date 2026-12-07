"""Set up a simple baseline to compare the models against."""

from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from src.models.preprocessing import load_modeling_dataset, split_modeling_dataset


def main() -> None:
    dataset = load_modeling_dataset()
    splits = split_modeling_dataset(dataset)
    X_train, y_train = splits["Train"]
    X_validation, y_validation = splits["Validation"]
    print(f"Train: {len(X_train):} observations, {y_train.mean():.2%} positive targets")
    print(f"Validation: {len(X_validation):} observations, {y_validation.mean():.2%} positive targets")

    classifier = DummyClassifier(strategy="prior") 
    classifier.fit(X_train, y_train)
    positive_probability = classifier.class_prior_[classifier.classes_ == 1].sum()
    print(f"Learned positive-class probability: {positive_probability:.2%}")

    validation_prob = classifier.predict_proba(X_validation)
    positive_prob = validation_prob[:, classifier.classes_ == 1].sum(axis=1)
    validation_pred = classifier.predict(X_validation)
    print(f"First 5 positive-class probabilities: {positive_prob[:5]}")
    print(f"First 5 binary predictions: {validation_pred[:5]}")
    print(f"Predicted as positive: {(validation_pred == 1).sum()}")

    # Evaluation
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
