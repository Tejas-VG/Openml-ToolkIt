"""End-to-end classification example with a public scikit-learn dataset."""

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from openml_toolkit import (
    build_preprocessor, classification_report, split_features_target,
    train_test_split,
)


def main():
    dataset = load_breast_cancer(as_frame=True)
    X, y = split_features_target(dataset.frame, "target")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", LogisticRegression(max_iter=2000)),
    ])
    model.fit(X_train, y_train)
    metrics = classification_report(y_test, model.predict(X_test))
    for metric in ("accuracy", "precision", "recall", "f1"):
        print(f"{metric}: {metrics[metric]:.3f}")


if __name__ == "__main__":
    main()
