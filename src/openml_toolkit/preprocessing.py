"""Scikit-learn preprocessing pipeline construction."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    data: pd.DataFrame,
    *,
    scale_numeric: bool = True,
    numeric_strategy: str = "median",
    categorical_strategy: str = "most_frequent",
) -> ColumnTransformer:
    """Build a transformer for numeric and categorical columns.

    Fit only on training data, preferably as part of a scikit-learn Pipeline.
    Unknown categorical values at inference time are ignored.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty or data.shape[1] == 0:
        raise ValueError("data must contain rows and columns")
    if numeric_strategy not in {"mean", "median", "most_frequent", "constant"}:
        raise ValueError("unsupported numeric_strategy")
    if categorical_strategy not in {"most_frequent", "constant"}:
        raise ValueError("unsupported categorical_strategy")

    numeric = data.select_dtypes(include=["number"]).columns.tolist()
    categorical = [col for col in data.columns if col not in numeric]
    transformers = []

    if numeric:
        steps = [("imputer", SimpleImputer(strategy=numeric_strategy, keep_empty_features=True))]
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(steps), numeric))

    if categorical:
        category_steps = [
            ("imputer", SimpleImputer(
                strategy=categorical_strategy,
                fill_value="missing",
                keep_empty_features=True,
            )),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
        transformers.append(("categorical", Pipeline(category_steps), categorical))

    if not transformers:
        raise ValueError("no supported columns found")
    return ColumnTransformer(transformers=transformers, remainder="drop")
