"""Tests for metric-name handling, context construction, and metric results."""

from __future__ import annotations

import numpy as np
import pytest

from probly_diagnose.examples.metrics import (
    METRIC_REGISTRY,
    build_metric_context,
    calculate_metrics,
    check_extra_arguments,
    check_result,
    prepare_metric_inputs,
    resolve_metric_name,
)


def test_ece_alias_resolves_to_probly_metric_name():
    assert resolve_metric_name("ece") == "expected_calibration_error"


def test_metric_registry_contains_core_probly_metrics():
    assert "accuracy" in METRIC_REGISTRY
    assert "expected_calibration_error" in METRIC_REGISTRY


def test_build_metric_context_keeps_original_representation_and_labels(categorical_representation, labels):
    context = build_metric_context(categorical_representation, labels, num_bins=7)

    assert context["y_pred"] is categorical_representation
    assert context["y_prob"] is categorical_representation
    assert context["y_true"] is labels
    assert context["num_bins"] == 7
    assert context["prediction"] is not None
    assert context["prediction_error"] is None


def test_build_metric_context_derives_binary_positive_class_scores(categorical_representation, labels):
    context = build_metric_context(categorical_representation, labels)

    np.testing.assert_allclose(
        context["y_score"],
        categorical_representation.probabilities[..., 1],
    )


def test_prepare_metric_inputs_uses_metric_signature(labels):
    context = {
        "y_pred": np.array([0, 1]),
        "y_true": labels[:2],
    }
    args, kwargs = prepare_metric_inputs("accuracy", context)

    assert len(args) == 2
    assert kwargs == {}
    np.testing.assert_array_equal(args[0], context["y_pred"])
    np.testing.assert_array_equal(args[1], context["y_true"])


def test_check_extra_arguments_rejects_reserved_metric_inputs():
    with pytest.raises(TypeError, match="Reserved arguments"):
        check_extra_arguments({"y_true": np.array([0, 1])})


def test_check_extra_arguments_rejects_unknown_argument_with_hint():
    with pytest.raises(TypeError, match=r"Unknown argument 'num_bin'.*num_bins"):
        check_extra_arguments({"num_bin": 5})


def test_check_result_warns_for_nan_metric_result():
    with pytest.warns(UserWarning, match="returned NaN"):
        check_result("test_metric", np.array([np.nan]))


def test_check_result_warns_for_none_metric_result():
    with pytest.warns(UserWarning, match="returned None"):
        check_result("test_metric", None)


def test_calculate_metrics_returns_named_results():
    prepared = {"accuracy": ((np.array([0, 1]), np.array([0, 1])), {})}

    results = calculate_metrics(prepared)

    assert set(results) == {"accuracy"}
    assert float(results["accuracy"]) == pytest.approx(1.0)
