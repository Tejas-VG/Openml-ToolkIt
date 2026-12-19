# OpenML Toolkit

A lightweight Python toolkit for practical tabular machine-learning workflows: dataset inspection, preprocessing, reproducible splitting, and model evaluation.

**Status:** early development (0.1.0). APIs may evolve.

## Features
- DataFrame overview and missing-value reports.
- Numeric and categorical preprocessing using scikit-learn.
- Reproducible train/test splitting.
- Structured classification and regression metrics.
- Unit tests and GitHub Actions CI.

## Install
Python 3.9+ is required.

```bash
python -m pip install -e ".[dev]"
```

## Quick start
```python
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from openml_toolkit import build_preprocessor, classification_report, split_features_target, train_test_split

df = pd.DataFrame({"age": [20, 30, 40, 50], "city": ["A", "B", "A", "C"], "target": [0, 0, 1, 1]})
X, y = split_features_target(df, "target")
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
model = Pipeline([("preprocess", build_preprocessor(X_train)), ("model", LogisticRegression())])
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))
```

## Development
```bash
python -m pip install -e ".[dev]"
pytest
ruff check .
ruff format --check .
python -m build
```

The build command verifies that both source and wheel distributions can be created from the project metadata.

## Project layout
- `src/openml_toolkit/`: package source
- `tests/`: unit tests
- `examples/`: end-to-end example
- `docs/`: design notes
- `.github/workflows/`: continuous integration

## Principles
1. Explicit inputs and predictable outputs.
2. Helpful validation errors.
3. Preprocessing compatible with scikit-learn Pipelines.
4. Never fit transformations on held-out test data.
5. Tests and documentation accompany behavior changes.

## Roadmap
- [x] Dataset overview and missing-value report
- [x] Preprocessing pipeline builder
- [x] Train/test split helper
- [x] Classification and regression metrics
- [ ] Feature selection and cross-validation helpers
- [ ] More examples and benchmarks

## Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md). Contributions should include tests and documentation where appropriate.

## License
MIT. See [LICENSE](LICENSE).

Maintained by [Tejas-VG](https://github.com/Tejas-VG).
