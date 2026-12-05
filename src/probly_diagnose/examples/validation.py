import warnings
from collections.abc import Sequence
import numpy as np
from probly.representation.distribution import CategoricalDistribution, GaussianDistribution
from probly.representer import Representer
from .metrics import resolve_metric_name
from .utils import backend_name, to_numpy

def validate_inputs(representer, metrics, num_bins):
    if not isinstance(representer, Representer):
        raise TypeError(
            f"'representer' must be a probly.representer.Representer, "
            f"not '{type(representer).__name__}'."
        )
    

    if metrics is not None:
        if not isinstance(metrics, Sequence) or isinstance(metrics, str):
            raise TypeError("'metrics' must be a list of metric names.")
        if not all(isinstance(name, str) for name in metrics):
            raise TypeError("Every metric name must be a string.")
        resolved = [resolve_metric_name(name) for name in metrics]
        if len(resolved) != len(set(resolved)):
            raise ValueError("Duplicate metric names are not allowed.")

    if not isinstance(num_bins, int) or num_bins < 1:
        raise ValueError("'num_bins' must be a positive integer.")


def check_backends(prediction: CategoricalDistribution | None, y_test):
    """Predictions and labels need the same backend and device."""
    if prediction is None:
        return

    probabilities = prediction.probabilities
    predicted, actual = backend_name(probabilities), backend_name(y_test)

    if predicted and actual and predicted != actual:
        raise TypeError(
            f"Backend mismatch: predictions are {predicted}, labels are {actual}."
        )
    if predicted == actual == "torch" and probabilities.device != y_test.device:
        raise ValueError(
            f"Device mismatch: predictions on {probabilities.device}, "
            f"labels on {y_test.device}. Move y_test with y_test.to(...)."
        )

def validate_representation(representation, prediction, y_test):
    """Check that representation and labels fit a classification task."""
    if isinstance(representation, GaussianDistribution):
        raise TypeError("Gaussian representations (regression) are not supported.")

    y = to_numpy(y_test)

    if y.size == 0:
        raise ValueError("The dataset is empty.")
    if y.ndim == 2 and y.shape[1] == 1:
        raise ValueError("y_test has shape (n, 1). Use y_test.reshape(-1).")
    if prediction is None:
        return

    shape = prediction.probabilities.shape
    if shape[0] != len(y):
        raise ValueError(f"{shape[0]} predictions, but {len(y)} labels.")

    if y.ndim == 1:  # class labels
        if not np.isin(y, np.arange(shape[-1])).all():
            raise ValueError(f"Labels must be integers from 0 to {shape[-1] - 1}.")
        if len(np.unique(y)) < 2:
            warnings.warn("Only one class in y_test: ROC, FPR and FNR are not meaningful.")