import pytest

from openml_toolkit import classification_report, regression_report


def test_classification_report():
    result = classification_report([0, 1, 1], [0, 1, 0])
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["confusion_matrix"] == [[1, 0], [1, 1]]


def test_regression_report():
    result = regression_report([1, 2, 3], [1, 2, 4])
    assert result["mae"] == pytest.approx(1 / 3)
    assert result["rmse"] == pytest.approx((1 / 3) ** 0.5)
    assert result["r2"] == pytest.approx(0.5)


def test_unequal_lengths_raise():
    with pytest.raises(ValueError):
        classification_report([0, 1], [0])
