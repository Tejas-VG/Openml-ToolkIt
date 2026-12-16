# Architecture

OpenML Toolkit is a small, composable Python package.

- `data.py`: DataFrame inspection and feature/target separation.
- `preprocessing.py`: scikit-learn transformers for numeric and categorical columns.
- `validation.py`: deterministic train/test splitting.
- `evaluation.py`: structured classification and regression metrics.

The package avoids global configuration and hidden state.

## Preventing data leakage

Split data before fitting imputers, scalers, encoders, or feature selectors. Put preprocessing inside a scikit-learn Pipeline so transformations are fitted only on each training fold, including during cross-validation.
