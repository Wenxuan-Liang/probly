from collections.abc import Sequence
from typing import Any

from probly.representation import Representation
from probly.representation.distribution import CategoricalDistribution
from probly.representer import Representer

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
from .utils import Dataset, run_representer, set_seed
from .validation import check_backends, validate_inputs, validate_representation



def diagnose[R: Representation](
    representer: Representer[..., ..., Any, R],
    dataset: Dataset,
    metrics: Sequence[str] | None = None,
    num_bins: int = 15,
    *,
    plot: bool = True,
    seed: int | None = None,
    **metric_inputs: object,
) -> dict[str, Any]:

    validate_inputs(representer, metrics, num_bins)
    check_extra_arguments(metric_inputs)

    if seed is not None:
        set_seed(seed)

    X_test, y_test = dataset
    representation: R = run_representer(representer, X_test)
    context = build_metric_context(representation, y_test, num_bins, **metric_inputs)

    prediction: CategoricalDistribution | None  = context["prediction"]
    
    check_backends(prediction, y_test)
    validate_representation(representation, prediction, y_test, metric_inputs.get("y_score"))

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
               plot_safely(results, prediction, y_test, num_bins, representation=representation)
    return results
