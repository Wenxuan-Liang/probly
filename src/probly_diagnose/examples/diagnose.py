from collections.abc import Sequence
from typing import Any

import numpy as np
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
from .plotting import format_results_table, plot_safely
from .utils import Dataset, run_representer, set_seed, to_numpy
from .validation import check_backends, validate_inputs, validate_representation



class DiagnoseResult(dict[str, Any]):
    """Metric dictionary carrying diagnostic context for plotting and tables."""

    def __init__(
        self,
        metrics: dict[str, Any],
        *,
        representation_type: str,
        num_bins: int = 15,
        representation: Any = None,
        probabilities: np.ndarray | None = None,
        y_true: Any = None,
        sort_alphabetically: bool = True,
    ) -> None:
        super().__init__(metrics)
        self.representation_type = representation_type
        self.num_bins = num_bins
        self.representation = representation
        self.probabilities = probabilities
        self.y_true = y_true
        self.sort_alphabetically = sort_alphabetically

    @property
    def metrics(self) -> dict[str, Any]:
        """Return a plain dict copy of the computed metrics."""
        return dict(self)
    
    def format_table(self) -> str:
        """Format computed metrics as a bordered plain-text table."""
        return format_results_table(
            self,
            sort_alphabetically=self.sort_alphabetically,
        )
    def __str__(self) -> str:
        return self.format_table()


def diagnose[R: Representation](
    representer: Representer[..., ..., Any, R],
    dataset: Dataset,
    metrics: Sequence[str] | None = None,
    num_bins: int = 15,
    *,
    plot: bool = True,
    table: bool = True,
    seed: int | None = None,
    **metric_inputs: object,
) -> DiagnoseResult:

    validate_inputs(representer, metrics, num_bins)
    check_extra_arguments(metric_inputs)

    if seed is not None:
        set_seed(seed)

    X_test, y_test = dataset
    representation: R = run_representer(representer, X_test)
    context = build_metric_context(representation, y_test, num_bins, **metric_inputs)

    prediction: CategoricalDistribution | None = context["prediction"]

    check_backends(prediction, y_test)
    validate_representation(representation, prediction, y_test, metric_inputs.get("y_score"))

    sort_alphabetically = not metrics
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

    result = DiagnoseResult(
        results,
        representation_type=type(representation).__name__,
        num_bins=num_bins,
        representation=representation,
        probabilities=None if prediction is None else to_numpy(prediction.probabilities),
        y_true=y_test if isinstance(y_test, CategoricalDistribution) else to_numpy(y_test),
        sort_alphabetically=sort_alphabetically,
    )

    if table:
        print(result.format_table())

    if plot:
        plot_safely(result)

    return result