from difflib import get_close_matches
import importlib
from inspect import Parameter, signature
import warnings

import numpy as np

import probly.metrics as pm
from probly.decider import categorical_from_mean
from probly.representation.conformal_set import ConformalSet
from probly.representation.distribution import CategoricalDistribution

from .utils import to_numpy

# Register backend metrics eagerly, otherwise the compatibility check
# may wrongly reject torch/jax sets.
for _mod in ("probly.metrics.numpy", "probly.metrics.torch", "probly.metrics.jax"):
    try:
        importlib.import_module(_mod)
    except ImportError:
        pass



# Collect all public metrics from probly automatically.
METRIC_REGISTRY = {
    name: fn
    for name in pm.__all__
    if hasattr(fn := getattr(pm, name), "dispatch_on")
}

METRIC_ALIASES = {"ece": "expected_calibration_error"}

# These metrics expect class labels (0/1) instead of probabilities.
# The dispatch does not reveal this.
LABEL_METRICS = {"false_positive_rate", "false_negative_rate"}

# These metrics need a target distribution instead of class labels.
DISTRIBUTION_TARGET_METRICS = {"convex_hull_coverage"}

# Preferred defaults. Only compatible metrics are used.
DEFAULT_METRICS = ["accuracy", "coverage", "ece", "efficiency"]


def resolve_metric_name(name):
    """Resolve a metric alias, leaving other names unchanged.

    Args:
        name: Metric name or alias.

    Returns:
        The mapped metric name, or the original name if no alias exists.
    """
    return METRIC_ALIASES.get(name, name)


def has_registered_implementation(function, args, kwargs):
    """Check the flextype dispatch without running the metric."""
    if not args:
        return False

    dispatch_value = function.dispatch_on(*args, **kwargs)

    try:
        implementation = function.dispatch(
            type(dispatch_value),
            registry_meta_lookup=dispatch_value,
        )
    except RuntimeError:  # ambiguous dispatch
        return False

    return implementation is not function.dispatch(object)


def to_prediction(representation) -> tuple[CategoricalDistribution | None, str | None]:
    """Return (prediction view, None) or (None, reason)."""
    if isinstance(representation, ConformalSet):
        return None, "Conformal sets contain no class probabilities."
    try:
        return categorical_from_mean(representation), None
    except (NotImplementedError, TypeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def build_metric_context(representation, y_test, num_bins=15, **extra):
    """Collect all values a metric may need as an argument."""
    context = {
        "y_pred": representation,
        "y_prob": representation,
        "y_true": y_test,
        "num_bins": num_bins,
        **extra,
    }

    prediction, error = to_prediction(representation)

    # Binary case: derive y_score from the same representation.
    if context.get("y_score") is None and prediction is not None:
        probabilities = prediction.probabilities
        if probabilities.shape[-1] == 2:
            context["y_score"] = probabilities[..., 1]

    context["prediction"] = prediction
    context["prediction_error"] = error
    return context


def prepare_metric_inputs(name, context):
    """Build args and kwargs from the metric signature."""
    args, kwargs = [], {}

    for parameter in signature(METRIC_REGISTRY[name]).parameters.values():
        if parameter.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
            continue

        value = context.get(parameter.name)

        if value is None:
            if parameter.default is Parameter.empty:
                raise ValueError(f"Missing required argument '{parameter.name}'.") 
            value = parameter.default

        if parameter.kind == Parameter.KEYWORD_ONLY:
            kwargs[parameter.name] = value
        else:
            args.append(value)

    return tuple(args), kwargs


def candidate_contexts(name, context):
    """Yield the original context first, then a converted one."""
    prediction = context["prediction"]

    
    if name in LABEL_METRICS:
        if prediction is None or prediction.probabilities.shape[-1] != 2:
            raise ValueError("Needs binary class predictions.")
        labels = prediction.probabilities.argmax(-1)
        yield {**context, "y_pred": labels}
        return          

    yield context

    if prediction is not None:
        yield {**context, "y_pred": prediction, "y_prob": prediction}


def find_metric_inputs(name, context):
    """Find compatible inputs for a registered metric.

    Args:
        name: Registered metric name.
        context: Dictionary containing prediction and target data.

    Returns:
        A pair containing positional arguments and keyword arguments
        for the metric.

    Raises:
        ValueError: If the inputs are invalid or no compatible
            implementation is found.
    """
    if name in DISTRIBUTION_TARGET_METRICS and not isinstance(
        context["y_true"], CategoricalDistribution
    ):
        raise ValueError(
            "Needs a target distribution (CategoricalDistribution) instead of class labels."
        )
    function = METRIC_REGISTRY[name]
    error = context["prediction_error"]
    reason = f" Conversion failed: {error}" if error else ""

    try:
        for candidate in candidate_contexts(name, context):
            args, kwargs = prepare_metric_inputs(name, candidate)
            if has_registered_implementation(function, args, kwargs):
                return args, kwargs
    except ValueError as exc:
        raise ValueError(f"{exc}{reason}") from exc

    raise ValueError(f"No compatible implementation.{reason}") 


def get_available_metrics(context):
    """Identify compatible metrics and reasons for incompatibility.

    Args:
        context: Dictionary containing prediction and target data.

    Returns:
        A pair of dictionaries: available metrics mapped to their
        prepared input arguments, and unavailable metrics mapped
        to error messages.
    """
    available, unavailable = {}, {}

    for name in METRIC_REGISTRY:
        try:
            available[name] = find_metric_inputs(name, context)
        except (ValueError, TypeError, NotImplementedError) as exc:
            unavailable[name] = str(exc)

    return available, unavailable


def check_compatibility(metrics, context):
    """Check all selected metrics before computing them."""
    available, unavailable = get_available_metrics(context)
    errors, prepared_inputs = [], {}

    for requested in metrics:
        name = resolve_metric_name(requested)

        if name not in METRIC_REGISTRY:
            errors.append(
                f"Unknown metric '{requested}'. Available metrics: {sorted(METRIC_REGISTRY)}"
            )
        elif name not in available:
            errors.append(f"Metric '{requested}': {unavailable[name]}")
        else:
            prepared_inputs[requested] = available[name]

    if errors:
        raise ValueError(
            "Metric compatibility check failed.\n"
            f"Representation: {type(context['y_pred']).__name__}\n- "
            + "\n- ".join(errors)
            + f"\nAvailable metrics: {list(available)}"
        )

    return prepared_inputs


def check_result(name, value):
    """Warn if probly returns nothing or NaN."""
    if value is None:
        warnings.warn(f"Metric '{name}' returned None.")
        return

    if isinstance(value, tuple):  # e.g. roc_curve
        for part in value:
            check_result(name, part)
        return

    if np.isnan(to_numpy(value)).any():
        warnings.warn(f"Metric '{name}' returned NaN.")


def calculate_metrics(prepared_inputs):
    """Calculate metrics using prepared inputs and check their results.

    Args:
        prepared_inputs: Dictionary mapping requested metric names to
            pairs of positional arguments and keyword arguments.

    Returns:
        A dictionary mapping requested metric names to computed results.
    """
    results = {}

    for requested, (args, kwargs) in prepared_inputs.items():
        function = METRIC_REGISTRY[resolve_metric_name(requested)]
        results[requested] = function(*args, **kwargs)
        check_result(requested, results[requested])

    return results


def check_extra_arguments(metric_inputs):
    """Check extra argument names against registered metric parameters.

    Args:
        metric_inputs: Dictionary of extra keyword arguments for metrics.

    Raises:
        TypeError: If an argument name is reserved or is not accepted
            by any registered metric.
    """
    reserved = {"y_pred", "y_prob", "y_true"} & set(metric_inputs)
    if reserved:
        raise TypeError(f"Reserved arguments: {sorted(reserved)}")

    valid = {
        parameter
        for function in METRIC_REGISTRY.values()
        for parameter in signature(function).parameters
    }
    for name in metric_inputs:
        if name not in valid:
            suggestions = get_close_matches(name, list(valid), n=1)
            hint = f" Did you mean '{suggestions[0]}'?" if suggestions else ""
            raise TypeError(f"Unknown argument '{name}'.{hint}")