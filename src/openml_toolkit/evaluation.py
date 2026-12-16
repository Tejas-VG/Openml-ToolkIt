"""Evaluation helpers returning structured metric dictionaries."""

from sklearn.metrics import (
    accuracy_score, classification_report as _classification_report,
    confusion_matrix, f1_score, mean_absolute_error, mean_squared_error,
    precision_score, r2_score, recall_score,
)


def _validate_lengths(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        raise ValueError("y_true and y_pred must not be empty")


def classification_report(y_true, y_pred, *, average="weighted", zero_division=0):
    """Return common classification metrics and per-class metrics."""
    _validate_lengths(y_true, y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(
            y_true, y_pred, average=average, zero_division=zero_division
        )),
        "recall": float(recall_score(
            y_true, y_pred, average=average, zero_division=zero_division
        )),
        "f1": float(f1_score(
            y_true, y_pred, average=average, zero_division=zero_division
        )),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "per_class": _classification_report(
            y_true, y_pred, zero_division=zero_division, output_dict=True
        ),
    }


def regression_report(y_true, y_pred):
    """Return MAE, RMSE, and R-squared."""
    _validate_lengths(y_true, y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }
