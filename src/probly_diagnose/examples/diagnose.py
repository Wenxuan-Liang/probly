"""Diagnostics for probly representers."""

from contextlib import nullcontext
from difflib import get_close_matches
from inspect import Parameter, signature
import warnings

import matplotlib.pyplot as plt
import numpy as np

import probly.metrics as pm

from probly.decider import categorical_from_mean
from probly.representation.distribution import CategoricalDistribution, GaussianDistribution
# Register the torch metrics eagerly, otherwise the compatibility check
# may wrongly reject torch sets.
try:
    import probly.metrics.torch  # noqa: F401
except ImportError:
    pass  # torch is not installed


# Collect all public metrics from probly automatically.
METRIC_REGISTRY = {
    name: getattr(pm, name)
    for name in pm.__all__
    if callable(getattr(pm, name))
}

METRIC_ALIASES = {"ece": "expected_calibration_error"}

# These metrics expect class labels (0/1) instead of probabilities.
# The dispatch does not reveal this.
LABEL_METRICS = {"false_positive_rate", "false_negative_rate"}

# These metrics need a target distribution instead of class labels.
DISTRIBUTION_TARGET_METRICS = {"convex_hull_coverage"}

# Preferred defaults. Only compatible metrics are used.
DEFAULT_METRICS = ["accuracy", "ece", "coverage", "efficiency"]


def resolve_metric_name(name):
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


def validate_representation(representation, categorical, y_test):
    """Check that representation and labels fit a classification task."""
    if isinstance(representation, GaussianDistribution):
        raise TypeError("Gaussian representations (regression) are not supported.")

    y = to_numpy(y_test)

    if y.size == 0:
        raise ValueError("The dataset is empty.")
    if y.ndim == 2 and y.shape[1] == 1:
        raise ValueError("y_test has shape (n, 1). Use y_test.reshape(-1).")
    if categorical is None:
        return

    shape = categorical.probabilities.shape
    if shape[0] != len(y):
        raise ValueError(f"{shape[0]} predictions, but {len(y)} labels.")

    if y.ndim == 1:  # class labels
        if not np.isin(y, np.arange(shape[-1])).all():
            raise ValueError(f"Labels must be integers from 0 to {shape[-1] - 1}.")
        if len(np.unique(y)) < 2:
            warnings.warn("Only one class in y_test: ROC, FPR and FNR are not meaningful.")


def to_categorical(representation):
    """Return (categorical view, None) or (None, reason)."""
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

    categorical, error = to_categorical(representation)

    # Binary case: derive y_score from the same representation.
    if context.get("y_score") is None and categorical is not None:
        probabilities = categorical.probabilities
        if probabilities.shape[-1] == 2:
            context["y_score"] = probabilities[..., 1]

    context["categorical"] = categorical
    context["categorical_error"] = error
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
    categorical = context["categorical"]

    if name in DISTRIBUTION_TARGET_METRICS and not isinstance(context["y_true"], CategoricalDistribution):
        raise ValueError("Needs a target distribution as y_true, not class labels.")

    if name in LABEL_METRICS:
        if categorical is None or categorical.probabilities.shape[-1] != 2:
            raise ValueError("Needs binary class predictions.")
        labels = categorical.probabilities.argmax(-1)
        yield {**context, "y_pred": labels}
        return

    yield context

    if categorical is not None:
        yield {**context, "y_pred": categorical, "y_prob": categorical}


def find_metric_inputs(name, context):
    function = METRIC_REGISTRY[name]
    error = context["categorical_error"]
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
            suggestions = get_close_matches(
                requested,
                list(METRIC_REGISTRY) + list(METRIC_ALIASES),
                n=3,
                cutoff=0.5,
            )
            hint = f" Did you mean: {suggestions}?" if suggestions else ""
            errors.append(f"Unknown metric '{requested}'.{hint}")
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
    results = {}

    for requested, (args, kwargs) in prepared_inputs.items():
        function = METRIC_REGISTRY[resolve_metric_name(requested)]
        try:
            results[requested] = function(*args, **kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Metric '{requested}' failed: {type(exc).__name__}: {exc}"
            ) from exc
        check_result(requested, results[requested])

    return results


def to_numpy(value):
    """Convert to NumPy, only for plots and checks, not for metrics."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if str(value.dtype) == "torch.bfloat16":
            value = value.float()
    return np.asarray(value)


def plot_results_figure(
    results,
    probabilities,
    y_test,
    num_bins=15,
):
    """Plot supported metric visualizations."""

    if "ece" in results:

        probabilities = to_numpy(probabilities)
        y_test = to_numpy(y_test).reshape(-1)

        confidence = probabilities.max(axis=1)

        predicted_classes = probabilities.argmax(axis=1)

        correct = (predicted_classes == y_test)

        bins = np.linspace(0, 1, num_bins + 1)

        bin_ids = np.minimum((confidence * num_bins).astype(int), num_bins - 1)

        mean_confidence = []
        mean_accuracy = []

        for i in range(num_bins):

            mask = bin_ids == i

            if np.any(mask):

                mean_confidence.append(
                    confidence[mask].mean()
                )

                mean_accuracy.append(
                    correct[mask].mean()
                )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

        ax1.plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
        ax1.plot(mean_confidence, mean_accuracy, "o-", label="Model Calibration")
        ax1.set_xlabel("Mean Confidence")
        ax1.set_ylabel("Accuracy")
        ax1.set_title(f"Reliability Diagram (ECE {to_numpy(results['ece']).item():.3f})")
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2.hist(confidence[correct], bins=bins, alpha=0.6, label="correct")
        ax2.hist(confidence[~correct], bins=bins, alpha=0.6, label="wrong")
        ax2.set_xlabel("Confidence")
        ax2.set_ylabel("Number of data points")
        ax2.set_title("Correct vs. wrong predictions")
        ax2.legend()

        plt.tight_layout()
        plt.show()


def check_extra_arguments(metric_inputs):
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


def no_grad():
    try:
        import torch
    except ImportError:
        return nullcontext()
    return torch.no_grad()


def set_seed(seed):
    """Seed the global random generators of NumPy and torch."""
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


def run_representer(representer, X_test):
    try:
        with no_grad():
            return representer.represent(X_test)
    except Exception as exc:
        raise RuntimeError(
            f"{type(representer).__name__}.represent failed for input of type "
            f"{type(X_test).__name__}: {type(exc).__name__}: {exc}"
        ) from exc


def validate_inputs(representer, metrics, num_bins):
    if not callable(getattr(representer, "represent", None)):
        raise TypeError(
            f"Unknown representer type '{type(representer).__name__}': "
            "it has no 'represent' method."
        )

    if metrics is not None:
        if not isinstance(metrics, (list, tuple)):
            raise TypeError("'metrics' must be a list of metric names.")
        if not all(isinstance(name, str) for name in metrics):
            raise TypeError("Every metric name must be a string.")
        resolved = [resolve_metric_name(name) for name in metrics]
        if len(resolved) != len(set(resolved)):
            raise ValueError("Duplicate metric names are not allowed.")

    if not isinstance(num_bins, int) or num_bins < 1:
        raise ValueError("'num_bins' must be a positive integer.")





def backend_name(value):
    root = type(value).__module__.split(".")[0]
    return root if root in {"torch", "numpy", "jax", "jaxlib"} else None






def check_backends(categorical, y_test):
    """Predictions and labels need the same backend and device."""
    if categorical is None:
        return

    probabilities = categorical.probabilities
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


def plot_safely(results, categorical, y_test, num_bins):
    """A plotting error must not discard the results."""
    try:
        # The plots use the short name "ece".
        plot_results = {
            "ece" if resolve_metric_name(n) == "expected_calibration_error" else n: v
            for n, v in results.items()
        }
        if categorical is None:
            plot_results.pop("ece", None)

        plot_results_figure(
            plot_results,
            None if categorical is None else categorical.probabilities,
            y_test,
            num_bins,
        )
    except Exception as exc:
        plt.close("all")
        warnings.warn(f"Plotting failed: {type(exc).__name__}: {exc}")


def diagnose(representer, dataset, metrics=None, num_bins=15, plot=True,
              seed=None, **metric_inputs):
    """Run diagnostics for a probly representer.

    Args:
        representer: Object with a method represent(X).
        dataset: Tuple (X_test, y_test), or a list or DataLoader of (X, y) batches.
        metrics: List of metric names. Empty or None: default metrics.
        num_bins: Number of bins for the ECE.
        plot: Whether to show plots.
        batch_size: Split a tuple into batches. None: all at once.
        seed: Seed for reproducible sampling. None: no seeding.
        **metric_inputs: Additional metric arguments, e.g. x and y for auc.

    Returns:
        Dictionary mapping metric name to result.
    """
    validate_inputs(representer, metrics, num_bins)
    check_extra_arguments(metric_inputs)

    if seed is not None:
        set_seed(seed)

    X_test, y_test = dataset
    representation = run_representer(representer, X_test)
    context = build_metric_context(representation, y_test, num_bins, **metric_inputs)
    check_backends(context["categorical"], y_test)
    validate_representation(representation, context["categorical"], y_test)

    if not metrics:
        available, _ = get_available_metrics(context)
        metrics = [m for m in DEFAULT_METRICS if resolve_metric_name(m) in available]
        if not metrics:
            raise ValueError(
                "No default metric fits this representation. "
                f"Available metrics: {list(available)}"
            )

    prepared_inputs = check_compatibility(metrics, context)
    results = calculate_metrics(prepared_inputs)

    if plot:
        plot_safely(results, context["categorical"], y_test, num_bins)

    return results
