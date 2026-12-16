"""Reproducible dataset splitting helpers."""

from sklearn.model_selection import train_test_split as _split


def train_test_split(X, y, *, test_size=0.2, random_state=42, stratify=None):
    """Split features and targets with reproducible defaults."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of samples")
    return _split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
