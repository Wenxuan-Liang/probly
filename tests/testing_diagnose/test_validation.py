"""Tests for input, backend, and representation validation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from probly.representer import Representer
from probly_diagnose.examples.validation import (
    check_backends,
    validate_inputs,
    validate_representation,
)


class MinimalRepresenter(Representer):
    def __init__(self):
        super().__init__(predictor=object())

    def represent(self, X):
        return X


def prediction(values):
    """Small stand-in for the prediction view used by validation."""
    return SimpleNamespace(probabilities=np.asarray(values))


def test_validate_inputs_accepts_representer_and_metric_names():
    validate_inputs(MinimalRepresenter(), ["accuracy", "ece"], 10)


def test_validate_inputs_rejects_non_representer():
    with pytest.raises(TypeError, match="representer.*Representer"):
        validate_inputs(object(), ["accuracy"], 10)


def test_validate_inputs_rejects_metrics_as_string():
    with pytest.raises(TypeError, match="list of metric names"):
        validate_inputs(MinimalRepresenter(), "accuracy", 10)


def test_validate_inputs_rejects_non_string_metric_name():
    with pytest.raises(TypeError, match="Every metric name must be a string"):
        validate_inputs(MinimalRepresenter(), ["accuracy", 123], 10)


def test_validate_inputs_rejects_duplicate_names_after_alias_resolution():
    with pytest.raises(ValueError, match="Duplicate metric names"):
        validate_inputs(
            MinimalRepresenter(),
            ["ece", "expected_calibration_error"],
            10,
        )


def test_validate_representation_rejects_empty_labels():
    pred = prediction([[0.8, 0.2], [0.3, 0.7]])
    with pytest.raises(ValueError, match="dataset is empty"):
        validate_representation(object(), pred, np.array([], dtype=int))


def test_validate_representation_rejects_nan_model_output():
    pred = prediction([[0.8, 0.2], [np.nan, 0.7]])
    with pytest.raises(ValueError, match="contains NaN"):
        validate_representation(object(), pred, np.array([0, 1]))


def test_validate_representation_rejects_prediction_label_count_mismatch():
    pred = prediction([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4]])
    with pytest.raises(ValueError, match="2 labels for 3 predictions"):
        validate_representation(object(), pred, np.array([0, 1]))


def test_validate_representation_rejects_y_score_count_mismatch():
    pred = prediction([[0.8, 0.2], [0.3, 0.7]])
    with pytest.raises(ValueError, match="1 scores in 'y_score'.*2 predictions"):
        validate_representation(object(), pred, np.array([0, 1]), y_score=np.array([0.2]))


def test_validate_representation_rejects_out_of_range_class_label():
    pred = prediction([[0.8, 0.2], [0.3, 0.7]])
    with pytest.raises(ValueError, match="integers from 0 to 1"):
        validate_representation(object(), pred, np.array([0, 2]))


def test_validate_representation_warns_when_test_data_has_one_class():
    pred = prediction([[0.8, 0.2], [0.7, 0.3]])
    with pytest.warns(UserWarning, match="Only one class"):
        validate_representation(object(), pred, np.array([0, 0]))


def test_check_backends_accepts_numpy_prediction_and_labels():
    pred = prediction([[0.8, 0.2], [0.3, 0.7]])
    check_backends(pred, np.array([0, 1]))


def test_check_backends_skips_missing_categorical_prediction():
    # Important for interval conformal sets, which have no categorical
    # probability prediction.
    check_backends(None, np.array([0.1, 0.2]))


@pytest.mark.xfail(
    strict=False,
    reason="Current validate_inputs() does not yet validate num_bins.",
)
@pytest.mark.parametrize("num_bins", [0, -1])
def test_validate_inputs_should_reject_non_positive_num_bins(num_bins):
    with pytest.raises(ValueError, match="num_bins must be a positive integer"):
        validate_inputs(MinimalRepresenter(), ["accuracy"], num_bins)
