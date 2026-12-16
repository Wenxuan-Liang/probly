import warnings
from collections.abc import Sequence
import numpy as np
from probly.representation.distribution import CategoricalDistribution
from probly.representer import Representer
from .metrics import resolve_metric_name
from .utils import backend_name, to_numpy

def validate_inputs(representer, metrics,num_bins=15):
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

    # probly does not check NaN or, for ROC-AUC and coverage, the number of labels.
    if prediction is not None:
        outputs = prediction.probabilities
    else:  # conformal sets
        outputs = getattr(representation, "tensor", getattr(representation, "array", None))

    if outputs is not None:
        values = to_numpy(outputs)
        if np.isnan(values).any():
            raise ValueError("The model output contains NaN. Check X_test and the model.")
        if y.ndim > 0 and len(y) != len(values):
            raise ValueError(f"Got {len(y)} labels for {len(values)} predictions.")
        if y_score is not None and len(y_score) != len(values):
            raise ValueError(f"Got {len(y_score)} scores in 'y_score' for {len(values)} predictions.")

    if prediction is None:
        return

    shape = prediction.probabilities.shape

    if y.ndim == 1:  # class labels
        if not np.isin(y, np.arange(shape[-1])).all():
            raise ValueError(f"Labels must be integers from 0 to {shape[-1] - 1}.")
        if len(np.unique(y)) < 2:
            warnings.warn("Only one class in y_test: ROC, FPR and FNR are not meaningful.")