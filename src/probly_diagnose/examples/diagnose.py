from .metrics import (
    DEFAULT_METRICS,
    build_metric_context,
    calculate_metrics,
    check_compatibility,
    check_extra_arguments,
    get_available_metrics,
    resolve_metric_name,
)
from .plotting import plot_safely
from .utils import run_representer, set_seed
from .validation import check_backends, validate_inputs, validate_representation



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
