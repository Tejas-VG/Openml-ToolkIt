import pandas as pd
import pytest

from openml_toolkit import dataset_overview, missing_value_report, split_features_target


def frame():
    return pd.DataFrame({
        "age": [20, None, 30], "city": ["A", "B", None], "label": [0, 1, 0]
    })


def test_missing_value_report():
    report = missing_value_report(frame())
    assert report.loc["age", "missing_count"] == 1
    assert report.loc["city", "missing_percent"] == pytest.approx(33.33, abs=0.01)


def test_dataset_overview():
    result = dataset_overview(frame())
    assert result["rows"] == 3
    assert result["columns"] == 3
    assert result["duplicate_rows"] == 0


def test_split_features_target_preserves_input():
    data = frame()
    X, y = split_features_target(data, "label")
    assert list(X.columns) == ["age", "city"]
    assert y.tolist() == [0, 1, 0]
    assert "label" in data.columns


def test_unknown_target_raises():
    with pytest.raises(ValueError, match="not found"):
        split_features_target(frame(), "unknown")
