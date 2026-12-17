import pandas as pd
import pytest

from openml_toolkit import build_preprocessor


def test_preprocessor_handles_mixed_data_and_missing_values():
    data = pd.DataFrame({"age": [20.0, None, 40.0], "city": ["A", "B", None]})
    result = build_preprocessor(data).fit_transform(data)
    assert result.shape[0] == 3
    assert result.shape[1] >= 3


def test_preprocessor_rejects_non_dataframe():
    with pytest.raises(TypeError):
        build_preprocessor([[1, 2], [3, 4]])


def test_preprocessor_preserves_columns_that_are_entirely_missing():
    data = pd.DataFrame({
        "empty_number": [float("nan"), float("nan"), float("nan")],
        "empty_category": [None, None, None],
    })

    result = build_preprocessor(data).fit_transform(data)

    # One numeric output and one one-hot category should remain available.
    assert result.shape == (3, 2)
    assert not pd.isna(result).any()
