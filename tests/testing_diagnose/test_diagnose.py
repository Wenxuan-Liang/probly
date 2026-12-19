"""End-to-end tests for diagnose() without training or plotting."""

from __future__ import annotations

import numpy as np
import pytest

from probly_diagnose.examples.diagnose import diagnose


def test_diagnose_runs_classification_accuracy(representer, dataset):
    results = diagnose(
        representer,
        dataset,
        metrics=["accuracy"],
        plot=False,
    )

    assert "accuracy" in results
    assert float(results["accuracy"]) == pytest.approx(1.0)


def test_diagnose_accepts_ece_alias(representer, dataset):
    results = diagnose(
        representer,
        dataset,
        metrics=["ece"],
        num_bins=3,
        plot=False,
    )

    assert "ece" in results
    assert np.isfinite(float(results["ece"]))


def test_diagnose_rejects_unknown_metric_before_calculation(representer, dataset):
    with pytest.raises(ValueError, match="Unknown metric 'not_a_metric'"):
        diagnose(
            representer,
            dataset,
            metrics=["not_a_metric"],
            plot=False,
        )


def test_diagnose_is_deterministic_for_fixed_representer(representer, dataset):
    first = diagnose(representer, dataset, metrics=["accuracy"], plot=False, seed=123)
    second = diagnose(representer, dataset, metrics=["accuracy"], plot=False, seed=123)

    assert float(first["accuracy"]) == pytest.approx(float(second["accuracy"]))


def test_diagnose_selects_compatible_defaults(representer, dataset):
    results = diagnose(representer, dataset, plot=False)

    # For an ordinary categorical prediction, accuracy and ECE are the
    # relevant defaults. Set-only metrics need a set representation instead.
    assert "accuracy" in results
    assert "ece" in results
