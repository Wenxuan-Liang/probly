"""Tests for the pre-computation metric compatibility check."""

from __future__ import annotations

import pytest

from probly_diagnose.examples.metrics import (
    build_metric_context,
    check_compatibility,
    get_available_metrics,
)


def test_accuracy_is_available_for_categorical_probabilities(categorical_representation, labels):
    context = build_metric_context(categorical_representation, labels)
    available, unavailable = get_available_metrics(context)

    assert "accuracy" in available
    assert "accuracy" not in unavailable


def test_compatibility_check_returns_inputs_for_requested_metric(categorical_representation, labels):
    context = build_metric_context(categorical_representation, labels)

    prepared = check_compatibility(["accuracy"], context)

    assert set(prepared) == {"accuracy"}
    args, kwargs = prepared["accuracy"]
    assert len(args) == 2
    assert kwargs == {}


def test_compatibility_check_reports_all_unknown_metrics(categorical_representation, labels):
    context = build_metric_context(categorical_representation, labels)

    with pytest.raises(ValueError) as error:
        check_compatibility(["not_a_metric", "also_not_a_metric"], context)

    message = str(error.value)
    assert "not_a_metric" in message
    assert "also_not_a_metric" in message


def test_compatibility_check_does_not_compute_any_metric(monkeypatch, categorical_representation, labels):
    """Compatibility validation must finish before metric functions execute."""
    import probly_diagnose.examples.metrics as metrics_module

    context = build_metric_context(categorical_representation, labels)

    def must_not_run(*args, **kwargs):
        raise AssertionError("A metric was computed during compatibility checking")

    monkeypatch.setattr(metrics_module, "calculate_metrics", must_not_run)
    prepared = check_compatibility(["accuracy"], context)

    assert "accuracy" in prepared
