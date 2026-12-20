# Diagnostic suite tests

From the repository root, run the tests with Python 3.12 or 3.13 and the
project's test dependencies.

```bash
uv run --no-dev --group test python -m pytest -q tests/testing_diagnose
```

The tests use small in-memory inputs and need no dataset download or GPU.
Backend-specific tests run when the corresponding optional dependency is
installed. The shared CI action runs these tests alongside `tests/probly`.
