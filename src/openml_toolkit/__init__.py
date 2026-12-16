"""Utilities for practical tabular machine-learning workflows."""

from .data import dataset_overview, missing_value_report, split_features_target
from .evaluation import classification_report, regression_report
from .preprocessing import build_preprocessor
from .validation import train_test_split

__all__ = [
    "build_preprocessor", "classification_report", "dataset_overview",
    "missing_value_report", "regression_report", "split_features_target",
    "train_test_split",
]
__version__ = "0.1.0"
