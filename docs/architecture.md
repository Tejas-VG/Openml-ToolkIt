# Architecture

OpenML Toolkit is a small, composable Python package.

- `data.py`: DataFrame inspection and feature/target separation.
- `preprocessing.py`: scikit-learn transformers for numeric and categorical columns.
- `validation.py`: deterministic train/test splitting.
- `evaluation.py`: structured classification and regression metrics.

The package avoids global configuration and hidden state.

## Preventing data leakage

Split data before fitting imputers, scalers, encoders, or feature selectors. Put preprocessing inside a scikit-learn Pipeline so transformations are fitted only on each training fold, including during cross-validation.


## Entirely missing feature columns

The preprocessing builder configures imputers to retain columns that are missing in every training row. This avoids silently changing the transformed feature schema just because a feature has no observed training values. Such columns receive the imputer's documented constant fallback; consider removing them explicitly if they are not useful to the model.
