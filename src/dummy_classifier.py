"""Set up a simple baseline to compare the models against."""

from sklearn.dummy import DummyClassifier
from preprocessing import load_modeling_dataset, split_modeling_dataset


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


if __name__ == "__main__":
    main()
