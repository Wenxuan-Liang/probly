"""Regression tests for edge cases raised during code review."""

from __future__ import annotations

import numpy as np
import pytest

from probly.representation.conformal_set import create_onehot_conformal_set
from probly_diagnose.examples.metrics import build_metric_context, check_compatibility
from probly_diagnose.examples.validation import validate_representation


def test_onehot_conformal_set_has_no_categorical_probability_view(labels):
    sets = np.array(
        [
            [True, False],
            [False, True],
            [True, True],
            [False, True],
        ],
        dtype=bool,
    )
    conformal_set = create_onehot_conformal_set(sets)

    context = build_metric_context(conformal_set, labels)

    assert context["prediction"] is None
    assert context["prediction_error"] == "Conformal sets contain no class probabilities."


def test_conformal_coverage_is_compatible_without_probability_conversion(labels):
    sets = np.array(
        [
            [True, False],
            [False, True],
            [True, True],
            [False, True],
        ],
        dtype=bool,
    )
    conformal_set = create_onehot_conformal_set(sets)
    context = build_metric_context(conformal_set, labels)

    prepared = check_compatibility(["coverage"], context)

    assert "coverage" in prepared


def test_conformal_set_validation_checks_sample_count(labels):
    sets = np.array([[True, False], [False, True]], dtype=bool)
    conformal_set = create_onehot_conformal_set(sets)

    with pytest.raises(ValueError, match="4 labels for 2 predictions"):
        validate_representation(conformal_set, None, labels)


@pytest.mark.xfail(
    strict=False,
    reason="Current validation checks only len(y); it does not reject (n, 1) targets.",
)
def test_column_vector_targets_should_be_rejected_for_classification(labels):
    """Avoid silent broadcasting/shape-dependent metric results for (n, 1)."""
    sets = np.array(
        [[True, False], [False, True], [True, True], [False, True]],
        dtype=bool,
    )
    conformal_set = create_onehot_conformal_set(sets)
    column_targets = labels.reshape(-1, 1)

    with pytest.raises(ValueError, match="y_test must be one-dimensional"):
        validate_representation(conformal_set, None, column_targets)
