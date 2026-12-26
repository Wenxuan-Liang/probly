"""Shared, tiny fixtures for probly_diagnose tests.

These fixtures deliberately use in-memory arrays. They do not download data,
train a model, or require a GPU.
"""

from __future__ import annotations

import numpy as np
import pytest

from probly.representation.distribution import create_categorical_distribution
from probly.representer import Representer


class StaticRepresenter(Representer):
    """A deterministic Representer that returns a prepared representation."""

    def __init__(self, representation):
        # Representer only stores the predictor; this test double overrides
        # represent(), so no real predictor is needed.
        super().__init__(predictor=object())
        self._representation = representation

    def represent(self, X):
        # X is accepted to match the normal Representer interface.
        return self._representation


@pytest.fixture
def probabilities():
    """Four samples, two classes; every predicted class is correct."""
    return np.array(
        [
            [0.90, 0.10],
            [0.20, 0.80],
            [0.75, 0.25],
            [0.10, 0.90],
        ],
        dtype=float,
    )


@pytest.fixture
def labels():
    return np.array([0, 1, 0, 1], dtype=int)


@pytest.fixture
def categorical_representation(probabilities):
    return create_categorical_distribution(probabilities)


@pytest.fixture
def representer(categorical_representation):
    return StaticRepresenter(categorical_representation)


@pytest.fixture
def dataset(labels):
    # diagnose() expects (X_test, y_test). X is only passed to represent().
    X_test = np.arange(len(labels), dtype=float).reshape(-1, 1)
    return X_test, labels
