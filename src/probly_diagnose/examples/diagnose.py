"""Entry point for the diagnostic suite."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from probly.representation import Representation
from probly.representation.distribution import CategoricalDistribution

from .metrics import (
    DEFAULT_METRICS,
    build_metric_context,
    calculate_metrics,
    check_compatibility,
    check_extra_arguments,
    get_available_metrics,
    resolve_metric_name,
)
from .ood import OODResult, OODScore, _check_batches, _compare_ood
from .plotting import format_results_table, plot_safely
from .utils import Dataset, run_representer, set_seed, to_numpy
from .validation import check_backends, validate_inputs, validate_representation

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

    from probly.representer import Representer


class DiagnoseResult(dict[str, Any]):
    """Metric dictionary carrying diagnostic context for plotting and tables."""

    def __init__(
        self,
        metrics: dict[str, Any],
        *,
        representation_type: str,
        num_bins: int = 15,
        representation: object | None = None,
        probabilities: np.ndarray | None = None,
        y_true: object | None = None,
        sort_alphabetically: bool = True,
        ood: OODResult | None = None,
    ) -> None:
        """Attach the prediction context and optional OOD comparison."""
        super().__init__(metrics)
        self.representation_type = representation_type
        self.num_bins = num_bins
        self.representation = representation
        self.probabilities = probabilities
        self.y_true = y_true
        self.sort_alphabetically = sort_alphabetically
        self.ood = ood

    @property
    def metrics(self) -> dict[str, Any]:
        """Return a plain dict copy of the computed metrics."""
        return dict(self)

    def format_table(self) -> str:
        """Format computed metrics as a bordered plain-text table."""
        table = format_results_table(
            self,
            sort_alphabetically=self.sort_alphabetically,
        )
        return table if self.ood is None else f"{table}\n\n{self.ood}"

    def __str__(self) -> str:
        """Render the report as a table."""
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
    x_ood: object | None = None,
    ood_score: OODScore = "auto",
    **metric_inputs: object,
) -> DiagnoseResult:
    """Evaluate labeled ID data and optionally compare it with a separate OOD batch.

    Args:
        representer: Fitted model returning a probly representation.
        dataset: In-distribution inputs and their targets.
        metrics: Metric names for the labeled dataset. Defaults depend on the representation.
        num_bins: Number of calibration bins.
        plot: Display diagnostic figures.
        table: Print a summary of the checks.
        seed: Optional random seed for inference.
        x_ood: Optional unlabeled OOD inputs with the same preprocessing as the ID inputs.
        ood_score: Uncertainty score for the additional detection task, as in check_ood.
        **metric_inputs: Additional inputs for the labeled dataset's metrics.

    Returns:
        ID metric dictionary with the optional OOD comparison in the ood attribute.
    """
    validate_inputs(representer, metrics, num_bins)
    check_extra_arguments(metric_inputs)

    if seed is not None:
        set_seed(seed)

    x_test, y_test = dataset
    if x_ood is None and ood_score != "auto":
        msg = "Provide x_ood to evaluate an ood_score."
        raise ValueError(msg)
    sizes = _check_batches(x_test, x_ood) if x_ood is not None else None
    representation: R = run_representer(representer, x_test)
    context = build_metric_context(representation, y_test, num_bins, **metric_inputs)

    prediction: CategoricalDistribution | None = context["prediction"]

    check_backends(prediction, y_test)
    validate_representation(representation, prediction, y_test, metric_inputs.get("y_score"))

    sort_alphabetically = not metrics
    if not metrics:
        available, _ = get_available_metrics(context)
        metrics = [m for m in DEFAULT_METRICS if resolve_metric_name(m) in available]
        if not metrics:
            msg = f"No default metric fits this representation. Available metrics: {list(available)}"
            raise ValueError(msg)

    prepared_inputs = check_compatibility(metrics, context)
    results = calculate_metrics(prepared_inputs)

    ood = None
    if sizes is not None:
        ood = _compare_ood(representer, representation, sizes[0], x_ood, sizes[1], ood_score)

    result = DiagnoseResult(
        results,
        representation_type=type(representation).__name__,
        num_bins=num_bins,
        representation=representation,
        probabilities=None if prediction is None else to_numpy(prediction.probabilities),
        y_true=y_test if isinstance(y_test, CategoricalDistribution) else to_numpy(y_test),
        sort_alphabetically=sort_alphabetically,
        ood=ood,
    )

    if table:
        print(result.format_table())  # noqa: T201

    if plot:
        plot_safely(result)

    return result
