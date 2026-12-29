"""Plotting utilities for diagnostic metrics, one function per metric.

All functions take plain NumPy arrays or scalars. They draw on ``ax`` if given,
otherwise on a new figure, and return the figure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from .config import PlotConfig
from .ood import _resolve_axes
from .utils import _plot_line_with_outline

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure, SubFigure


# --- Helpers ---


def _scalar(value: object) -> float:
    """Convert a metric value to float and reject non-scalar values."""
    array = np.asarray(value, dtype=float)
    if array.size != 1:
        msg = f"Expected a scalar metric value, got shape {array.shape}."
        raise ValueError(msg)
    return float(array.reshape(-1)[0])


def _check_inputs(y_prob: np.ndarray, y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate probabilities of shape (n, k) and labels of shape (n,)."""
    probs = np.asarray(y_prob, dtype=float)
    labels = np.asarray(y_true)
    if probs.ndim != 2 or labels.shape != (probs.shape[0],) or labels.size == 0:
        msg = f"Expected y_prob (n, k) and y_true (n,), got {probs.shape} and {labels.shape}."
        raise ValueError(msg)
    if not np.isfinite(probs).all():
        msg = "y_prob contains NaN or infinite values."
        raise ValueError(msg)
    if not np.isin(labels, np.arange(probs.shape[1])).all():
        msg = f"y_true must contain integers from 0 to {probs.shape[1] - 1}."
        raise ValueError(msg)
    return probs, labels.astype(int)


def _bin_ids(scores: np.ndarray, num_bins: int) -> np.ndarray:
    """Equal-width bin index of every score, matching ``probly.metrics``."""
    return np.clip((scores * num_bins).astype(int), 0, num_bins - 1)


def _bin_means(scores: np.ndarray, hits: np.ndarray, num_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean score and mean hit rate for every non-empty equal-width bin."""
    bin_ids = _bin_ids(scores, num_bins)
    counts = np.bincount(bin_ids, minlength=num_bins)
    used = counts > 0
    mean_score = np.bincount(bin_ids, weights=scores, minlength=num_bins)[used] / counts[used]
    mean_hit = np.bincount(bin_ids, weights=hits, minlength=num_bins)[used] / counts[used]
    return mean_score, mean_hit


def _grid(ax: Axes, config: PlotConfig, axis: str = "both") -> None:
    ax.grid(True, axis=axis, linestyle=config.grid_linestyle, alpha=config.grid_alpha, color=config.color_gridline)
    ax.set_axisbelow(True)


def _plot_scalar(
    value: object,
    *,
    name: str,
    title: str,
    ylabel: str,
    color: str | None = None,
    bounded: bool = True,
    target: float | None = None,
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    """Plot one scalar metric as a single bar."""
    config = config or PlotConfig()
    number = _scalar(value)
    fig, ax = _resolve_axes(ax, config)

    if np.isfinite(number):
        bars = ax.bar([name], [number], width=0.5, color=color or config.color(0))
        ax.bar_label(bars, fmt="%.3f", padding=3)
    else:
        ax.set_xticks([0], [name])
        ax.text(0.5, 0.5, "not defined (NaN)", transform=ax.transAxes, ha="center")

    if target is not None:
        ax.axhline(target, linestyle="--", color=config.color_neutral, label=f"Target = {target:.3f}")
        ax.legend(loc="upper right")

    ax.set_xlim(-0.75, 0.75)
    if bounded:
        ax.set_ylim(0.0, 1.12)
    else:
        ax.margins(y=0.18)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _grid(ax, config, axis="y")
    return fig


# --- Classification ---


def plot_accuracy(
    accuracy: float, *, title: str = "Accuracy", ax: Axes | None = None, config: PlotConfig | None = None
) -> Figure | SubFigure:
    """Plot the top-1 accuracy."""
    return _plot_scalar(accuracy, name="Accuracy", title=title, ylabel="Fraction Correct", ax=ax, config=config)


def plot_false_positive_rate(
    fpr: float, *, title: str = "False Positive Rate", ax: Axes | None = None, config: PlotConfig | None = None
) -> Figure | SubFigure:
    """Plot the false positive rate (lower is better)."""
    config = config or PlotConfig()
    return _plot_scalar(
        fpr, name="FPR", title=title, ylabel="Rate", color=config.color_positive, ax=ax, config=config
    )


def plot_false_negative_rate(
    fnr: float, *, title: str = "False Negative Rate", ax: Axes | None = None, config: PlotConfig | None = None
) -> Figure | SubFigure:
    """Plot the false negative rate (lower is better)."""
    config = config or PlotConfig()
    return _plot_scalar(
        fnr, name="FNR", title=title, ylabel="Rate", color=config.color_positive, ax=ax, config=config
    )


# --- Calibration ---


def plot_ece(
    y_prob: np.ndarray,
    y_true: np.ndarray,
    *,
    ece: float | None = None,
    num_bins: int = 15,
    title: str = "Reliability Diagram",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    """Plot the reliability diagram belonging to the expected calibration error."""
    config = config or PlotConfig()
    probs, labels = _check_inputs(y_prob, y_true)
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    mean_conf, mean_acc = _bin_means(confidence, correct, num_bins)

    fig, ax = _resolve_axes(ax, config)
    ax.plot([0, 1], [0, 1], linestyle="--", color=config.color_neutral, label="Perfect Calibration")
    _plot_line_with_outline(
        ax, mean_conf, mean_acc, color=config.color(0), linewidth=config.line_width, marker="o", label="Model"
    )
    ax.fill_between(
        mean_conf, mean_acc, mean_conf, color=config.color_positive, alpha=config.fill_alpha, label="Gap"
    )
    ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.05), xlabel="Mean Confidence", ylabel="Accuracy")
    ax.set_title(title if ece is None else f"{title} (ECE = {_scalar(ece):.3f})")
    ax.legend(loc="upper left")
    _grid(ax, config)
    return fig


def plot_classwise_ece(
    y_prob: np.ndarray,
    y_true: np.ndarray,
    *,
    classwise_ece: float | None = None,
    num_bins: int = 15,
    title: str = "Classwise ECE",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    """Plot the calibration error of every class.

    The mean of the bars is the classwise ECE.
    """
    config = config or PlotConfig()
    probs, labels = _check_inputs(y_prob, y_true)
    num_classes = probs.shape[1]
    errors = np.zeros(num_classes)
    for index in range(num_classes):
        mean_prob, frequency = _bin_means(probs[:, index], labels == index, num_bins)
        counts = np.bincount(_bin_ids(probs[:, index], num_bins), minlength=num_bins)
        errors[index] = np.sum(counts[counts > 0] / labels.size * np.abs(frequency - mean_prob))

    fig, ax = _resolve_axes(ax, config)
    positions = np.arange(num_classes)
    bars = ax.bar(positions, errors, color=config.color(0))
    if num_classes <= 12:
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_xticks(positions)
    ax.margins(y=0.18)
    ax.set(xlabel="Class", ylabel="Calibration Error")
    ax.set_title(title if classwise_ece is None else f"{title} (mean = {_scalar(classwise_ece):.3f})")
    _grid(ax, config, axis="y")
    return fig


# --- Ranking scores (curves themselves: see plot_roc_curve and plot_pr_curve) ---


def plot_auc(
    auc: float, *, title: str = "Area Under Curve", ax: Axes | None = None, config: PlotConfig | None = None
) -> Figure | SubFigure:
    """Plot a generic area under a curve (not necessarily bounded by 1)."""
    return _plot_scalar(auc, name="AUC", title=title, ylabel="Area", bounded=False, ax=ax, config=config)


def plot_roc_auc_score(
    auroc: float, *, title: str = "AUROC", ax: Axes | None = None, config: PlotConfig | None = None
) -> Figure | SubFigure:
    """Plot the area under the ROC curve."""
    return _plot_scalar(auroc, name="AUROC", title=title, ylabel="Score", ax=ax, config=config)


def plot_average_precision_score(
    average_precision: float,
    *,
    title: str = "Average Precision",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    """Plot the average precision."""
    return _plot_scalar(average_precision, name="AP", title=title, ylabel="Score", ax=ax, config=config)


# --- Predicted sets ---


def plot_coverage(
    coverage: float,
    *,
    target: float | None = None,
    title: str = "Coverage",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    """Plot the empirical coverage, optionally against a target level."""
    return _plot_scalar(
        coverage, name="Coverage", title=title, ylabel="Fraction Covered", target=target, ax=ax, config=config
    )


def plot_convex_hull_coverage(
    coverage: float,
    *,
    title: str = "Convex Hull Coverage",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    """Plot the convex hull coverage."""
    return _plot_scalar(coverage, name="Coverage", title=title, ylabel="Fraction Covered", ax=ax, config=config)


def plot_efficiency(
    efficiency: float,
    *,
    ylabel: str = "Efficiency",
    title: str = "Efficiency",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    """Plot the efficiency of predicted sets.

    The meaning depends on the set type, so pass a matching ``ylabel``. It is a set size or
    interval width (lower is better) or ``1 - mean width`` (higher is better).
    """
    config = config or PlotConfig()
    return _plot_scalar(
        efficiency,
        name="Efficiency",
        title=title,
        ylabel=ylabel,
        color=config.color(5),
        bounded=False,
        ax=ax,
        config=config,
    )


def plot_average_interval_width(
    width: float,
    *,
    title: str = "Average Interval Width",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    """Plot the mean interval width (lower is better)."""
    config = config or PlotConfig()
    return _plot_scalar(
        width,
        name="Width",
        title=title,
        ylabel="Mean Width",
        color=config.color(5),
        bounded=False,
        ax=ax,
        config=config,
    )


# --- Additional views without a metric of their own ---


def plot_confidence_histogram(
    y_prob: np.ndarray,
    y_true: np.ndarray,
    *,
    num_bins: int = 15,
    title: str = "Confidence Distribution",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    """Plot the confidence of correct and wrong predictions."""
    config = config or PlotConfig()
    probs, labels = _check_inputs(y_prob, y_true)
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    bins = np.linspace(0.0, 1.0, num_bins + 1)

    fig, ax = _resolve_axes(ax, config)
    for mask, color, label in ((correct, config.color_negative, "Correct"), (~correct, config.color_positive, "Wrong")):
        if mask.any():
            ax.hist(confidence[mask], bins=bins, alpha=config.histogram_alpha, color=color, label=label)
    ax.set(xlim=(0.0, 1.0), xlabel="Confidence", ylabel="Number of Samples", title=title)
    ax.legend(loc="upper left")
    _grid(ax, config)
    return fig


def plot_confusion_matrix(
    y_prob: np.ndarray,
    y_true: np.ndarray,
    *,
    title: str = "Confusion Matrix",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    """Plot the confusion matrix of the argmax predictions."""
    config = config or PlotConfig()
    probs, labels = _check_inputs(y_prob, y_true)
    num_classes = probs.shape[1]
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(matrix, (labels, probs.argmax(axis=1)), 1)

    fig, ax = _resolve_axes(ax, config)
    cmap = LinearSegmentedColormap.from_list("probly_blues", ["#ffffff", config.color(0)])
    image = ax.imshow(matrix, cmap=cmap)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(num_classes)
    ax.set(xticks=ticks, yticks=ticks, xlabel="Predicted", ylabel="True", title=title)
    if num_classes <= 20:
        threshold = matrix.max() * 0.55
        for (row, column), count in np.ndenumerate(matrix):
            color = "white" if count > threshold else "black"
            ax.text(column, row, str(count), ha="center", va="center", color=color, fontsize=8)
    return fig