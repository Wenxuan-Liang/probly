"""Table formatting and plot dispatch for probly_diagnose."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
import warnings

import matplotlib.pyplot as plt
import numpy as np

from probly import plot as pplot
from probly.plot import diagnostics
from probly.metrics import auc
from probly.representation.conformal_set import IntervalConformalSet

from .metrics import resolve_metric_name
from .utils import to_numpy

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .diagnose import DiagnoseResult


_METRIC_GROUPS: dict[str, str] = {
    "accuracy": "comparison",
    "auc": "curve",
    "average_interval_width": "set_interval",
    "average_precision_score": "curve",
    "classwise_ece": "calibration",
    "convex_hull_coverage": "set_interval",
    "coverage": "set_interval",
    "efficiency": "set_interval",
    "expected_calibration_error": "calibration",
    "false_negative_rate": "comparison",
    "false_positive_rate": "comparison",
    "precision_recall_curve": "curve",
    "roc_auc_score": "curve",
    "roc_curve": "curve",
}


# --- Table helpers ---


def _canonical(results: dict[str, Any]) -> dict[str, Any]:
    """Normalize metric keys while preserving insertion order."""
    return {resolve_metric_name(k): v for k, v in results.items()}


def _to_float(value: Any) -> float | None:
    """Return a finite scalar, or None for missing, non-finite or non-scalar values."""
    if value is None:
        return None
    arr = np.asarray(to_numpy(value), dtype=float)
    return float(arr.reshape(-1)[0]) if arr.size == 1 and np.isfinite(arr).all() else None


def _extract_xy(value: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the first two arrays of a curve result, or None for other values."""
    if not isinstance(value, tuple) or len(value) < 2:
        return None
    x = np.asarray(to_numpy(value[0]), dtype=float).reshape(-1)
    y = np.asarray(to_numpy(value[1]), dtype=float).reshape(-1)
    return (x, y) if x.size > 0 and x.size == y.size else None


# --- Text table ---


def format_results_table(
    results: dict[str, Any],
    *,
    sort_alphabetically: bool = True,
) -> str:
    """Format computed metrics as a bordered plain-text table."""
    canonical_items = _canonical(results).items()
    ordered_items = sorted(canonical_items) if sort_alphabetically else list(canonical_items)

    rows: list[tuple[str, str, str]] = []
    for canonical, value in ordered_items:
        xy = _extract_xy(value)
        if xy is not None:
            val_str = f"curve ({xy[0].size} pts)"
        else:
            scalar = _to_float(value)
            val_str = f"{scalar:.4f}" if scalar is not None else "N/A"
        rows.append((
            canonical,
            val_str,
            _METRIC_GROUPS.get(canonical, "other"),
        ))

    headers = ("Metric", "Value", "Group")
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h)
        for i, h in enumerate(headers)
    ]
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def _row(cells: tuple[str, ...]) -> str:
        return "|" + "|".join(f" {c:<{w}} " for c, w in zip(cells, widths, strict=True)) + "|"

    return "\n".join([border, _row(headers), border, *(_row(r) for r in rows), border])


# --- Plot dispatch ---


def _data(result: DiagnoseResult) -> tuple[np.ndarray, np.ndarray]:
    """Return probabilities and labels, the plot functions validate them."""
    if result.probabilities is None or result.y_true is None:
        msg = "Needs class probabilities and labels."
        raise ValueError(msg)
    return result.probabilities, result.y_true


def _efficiency_label(representation: Any) -> str:
    """Describe what probly's efficiency means for this representation."""
    if isinstance(representation, IntervalConformalSet):
        return "Mean Interval Width (lower is better)"
    # For these credal sets probly returns 1 - mean(upper - lower).
    width_based = ("ConvexCredalSet", "DistanceBasedCredalSet", "ProbabilityIntervalsCredalSet")
    if type(representation).__name__.endswith(width_based):
        return "1 - Mean Width (higher is better)"
    return "Mean Set Size (lower is better)"


def _plot_metric(result: DiagnoseResult, name: str, value: Any, config: pplot.PlotConfig) -> list[Figure]:
    """Create the figures for one metric."""
    if value is None:
        msg = "Metric returned None."
        raise ValueError(msg)

    if name in ("roc_curve", "precision_recall_curve"):
        xy = _extract_xy(value)
        if xy is None:
            msg = "Curve has no usable points."
            raise ValueError(msg)
        first, second = xy
        metrics = _canonical(result)
        if name == "roc_curve":
            auroc = _to_float(metrics.get("roc_auc_score"))
            if auroc is None:
                auroc = float(to_numpy(auc(first, second)))
            return [pplot.plot_roc_curve(first, second, auroc=auroc, config=config)]
        precision, recall = first, second
        aupr = _to_float(metrics.get("average_precision_score"))
        if aupr is None:
            aupr = float(to_numpy(auc(recall, precision)))
        return [pplot.plot_pr_curve(recall, precision, aupr=aupr, config=config)]

    number = to_numpy(value)

    if name == "expected_calibration_error":
        probs, labels = _data(result)
        return [
            diagnostics.plot_ece(probs, labels, ece=number, num_bins=result.num_bins, config=config),
            diagnostics.plot_confidence_histogram(probs, labels, num_bins=result.num_bins, config=config),
        ]
    if name == "classwise_ece":
        probs, labels = _data(result)
        return [diagnostics.plot_classwise_ece(probs, labels, classwise_ece=number, num_bins=result.num_bins, config=config)]
    if name == "accuracy":
        figures = [diagnostics.plot_accuracy(number, config=config)]
        if result.probabilities is not None and result.probabilities.ndim == 2:
            figures.append(diagnostics.plot_confusion_matrix(*_data(result), config=config))
        return figures
    if name == "efficiency":
        label = _efficiency_label(result.representation)
        return [diagnostics.plot_efficiency(number, ylabel=label, config=config)]

    plotter = getattr(diagnostics, f"plot_{name}", None)
    if plotter is None:
        msg = "No plot function available."
        raise ValueError(msg)
    return [plotter(number, config=config)]


def plot_results_figure(result: DiagnoseResult, config: pplot.PlotConfig | None = None) -> list[Figure]:
    """Create the figures for all computed metrics, without showing them.

    A metric that cannot be plotted raises a warning and is skipped.
    """
    config = config or pplot.PlotConfig()
    metrics = _canonical(result)
    names = sorted(metrics) if result.sort_alphabetically else list(metrics)
    figures: list[Figure] = []

    # rc_context keeps probly's style from leaking into the user's own figures.
    with plt.rc_context():
        pplot.use_probly_style()
        for name in names:
            open_before = set(plt.get_fignums())
            try:
                figures.extend(_plot_metric(result, name, metrics[name], config))
            except Exception as exc:  # plotting must never discard results
                for number in set(plt.get_fignums()) - open_before:
                    plt.close(number)
                warnings.warn(f"Plotting '{name}' failed: {type(exc).__name__}: {exc}", stacklevel=2)
    return figures


# Public name exported by the package.
plot_results = plot_results_figure


def plot_safely(result: DiagnoseResult, config: pplot.PlotConfig | None = None) -> None:
    """Create and show all figures without ever discarding the metric results."""
    open_before = set(plt.get_fignums())
    try:
        figures = plot_results_figure(result, config=config)
        if figures:
            plt.show()
    except Exception as exc:  # plotting must never discard results
        for number in set(plt.get_fignums()) - open_before:
            plt.close(number)
        warnings.warn(f"Plotting failed: {type(exc).__name__}: {exc}", stacklevel=2)