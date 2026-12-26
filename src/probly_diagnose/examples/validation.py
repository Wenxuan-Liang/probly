import warnings
from collections.abc import Sequence

import numpy as np

from probly.representation.conformal_set import IntervalConformalSet
from probly.representation.distribution import CategoricalDistribution
from probly.representer import Representer

from .metrics import resolve_metric_name
from .utils import backend_name, to_numpy

def validate_inputs(representer, metrics, num_bins=15):
    """Validate the representer, metric selection, and bin count.

    Args:
        representer: Representer instance used to generate predictions.
        metrics: Sequence of metric names, or None for defaults.
        num_bins: Positive integer specifying the number of bins.

    Raises:
        TypeError: If the representer, metric names, or bin count
            have invalid types.
        ValueError: If the bin count is less than one or metric names
            contain duplicates after resolving aliases.
    """
    if not isinstance(representer, Representer):
        raise TypeError(
            f"'representer' must be a probly.representer.Representer, "
            f"not '{type(representer).__name__}'."
        )
    
    if isinstance(num_bins, bool) or not isinstance(num_bins, int):
        raise TypeError(f"'num_bins' must be an int, not '{type(num_bins).__name__}'.")
    if num_bins < 1:
        raise ValueError(f"'num_bins' must be at least 1, got {num_bins}.")
    

    if metrics is not None:
        if not isinstance(metrics, Sequence) or isinstance(metrics, str):
            raise TypeError("'metrics' must be a list of metric names.")
        if not all(isinstance(name, str) for name in metrics):
            raise TypeError("Every metric name must be a string.")
        resolved = [resolve_metric_name(name) for name in metrics]
        if len(resolved) != len(set(resolved)):
            raise ValueError("Duplicate metric names are not allowed.")

   


def check_backends(prediction: CategoricalDistribution | None, y_test):
    """Predictions and labels need the same backend and device."""
    if prediction is None:
        return

    probabilities = prediction.probabilities
    predicted, actual = backend_name(probabilities), backend_name(y_test)

  
    if predicted == actual == "torch" and probabilities.device != y_test.device:
        raise ValueError(
            f"Device mismatch: predictions on {probabilities.device}, "
            f"labels on {y_test.device}. Move y_test with y_test.to(...)."
        )

def validate_representation(representation, prediction, y_test, y_score=None):
    """Check that representation and labels fit a classification task."""
    is_distribution = isinstance(y_test, CategoricalDistribution)
    y = to_numpy(y_test.probabilities if is_distribution else y_test)

    if y.size == 0:
        raise ValueError("The dataset is empty.")

    if not is_distribution and y.ndim != 1:
        raise ValueError(f"Labels must be 1D, got shape {y.shape}.")

    if prediction is not None:
        outputs = prediction.probabilities
    else:  # conformal sets
        outputs = getattr(representation, "tensor", getattr(representation, "array", None))

    values = None
    n_predictions = None
    if outputs is not None:
        values = to_numpy(outputs)
        if np.isnan(values).any():
            raise ValueError("The model output contains NaN. Check X_test and the model.")
        n_predictions = len(values)
    else:
        # Some conformal types expose neither .tensor nor .array.
        try:
            n_predictions = len(representation)
        except TypeError:
            # This type has no length, so the prediction count remains unknown.
            pass  

    if n_predictions is not None:
        if len(y) != n_predictions:
            raise ValueError(f"Got {len(y)} labels for {n_predictions} predictions.")
        if y_score is not None and len(y_score) != n_predictions:
            raise ValueError(f"Got {len(y_score)} scores in 'y_score' for {n_predictions} predictions.")

    # Regression and distribution targets do not use class-index labels.
    if is_distribution or isinstance(representation, IntervalConformalSet):
        return

    # Infer the class count from predictions or one-hot conformal sets.
    if prediction is not None:
        num_classes = prediction.probabilities.shape[-1]
    elif values is not None and values.ndim == 2:
        num_classes = values.shape[-1]
    else:
        return

    if not np.isin(y, np.arange(num_classes)).all():
        raise ValueError(f"Labels must be integers from 0 to {num_classes - 1}.")
    if len(np.unique(y)) < 2:
        warnings.warn("Only one class in y_test: ROC, FPR and FNR are not meaningful.")