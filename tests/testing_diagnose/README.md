Run from the repository root (the directory that contains `examples/`):

```bash
python -m pytest tests/probly_diagnose -q
```

The tests use tiny NumPy arrays and a deterministic `Representer`. They do not
train a model, download a dataset, or require a GPU. The project environment
must have the same `probly` package and its dependencies installed as the
application being tested.

Some regression tests intentionally document the current validation behavior.
In particular, the final test records that `(n, 1)` targets are currently
accepted rather than rejected or normalized. It does not claim that this shape
is safe for every metric; the metric-specific shape behavior still needs to be
verified against the selected `probly` implementation.
