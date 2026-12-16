"""Data inspection and target separation helpers."""

import pandas as pd


def _require_dataframe(data: pd.DataFrame) -> None:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty or data.shape[1] == 0:
        raise ValueError("data must contain at least one row and one column")


def missing_value_report(data: pd.DataFrame) -> pd.DataFrame:
    """Return null counts and percentages for every column."""
    _require_dataframe(data)
    counts = data.isna().sum()
    return pd.DataFrame({
        "missing_count": counts.astype("int64"),
        "missing_percent": (counts / len(data) * 100).round(2),
    })


def dataset_overview(data: pd.DataFrame) -> dict:
    """Summarize shape, duplicates, memory use, data types, and null counts."""
    _require_dataframe(data)
    return {
        "rows": int(data.shape[0]),
        "columns": int(data.shape[1]),
        "duplicate_rows": int(data.duplicated().sum()),
        "memory_usage_bytes": int(data.memory_usage(index=True, deep=True).sum()),
        "dtypes": {str(col): str(dtype) for col, dtype in data.dtypes.items()},
        "missing_values": {str(col): int(n) for col, n in data.isna().sum().items()},
    }


def split_features_target(data: pd.DataFrame, target: str) -> tuple:
    """Split a DataFrame into features and target without modifying the input."""
    _require_dataframe(data)
    if target not in data.columns:
        raise ValueError(f"target column {target!r} was not found")
    if data[target].isna().any():
        raise ValueError("target column contains missing values")
    if len(data.columns) < 2:
        raise ValueError("data must contain at least one feature column")
    return data.drop(columns=[target]).copy(), data[target].copy()
