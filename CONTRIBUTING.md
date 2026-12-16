# Contributing

Thanks for your interest in OpenML Toolkit!

1. Search existing issues and pull requests before starting.
2. Open an issue for substantial features or behavior changes.
3. Keep pull requests focused and explain design trade-offs.
4. Add or update tests for bug fixes and new behavior.
5. Update documentation when public behavior changes.

## Local setup

```bash
git clone https://github.com/Tejas-VG/Openml-ToolkIt.git
cd Openml-ToolkIt
python -m venv .venv
python -m pip install -e ".[dev]"
```

## Checks

```bash
pytest
ruff check .
ruff format --check .
```

Never commit credentials, private data, virtual environments, or generated build files.
