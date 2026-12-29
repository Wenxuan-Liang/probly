from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .config import PlotConfig, use_probly_style
from .ood import _resolve_axes, plot_pr_curve, plot_roc_curve
from .utils import _plot_line_with_outline

if TYPE_CHECKING:
    from collections.abc import Sequence
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure, SubFigure


def _apply_grid(ax: Axes, config: PlotConfig, axis: str = "both") -> None:
    ax.grid(
        True,
        axis=axis,
        linestyle=config.grid_linestyle,
        alpha=config.grid_alpha,
        color=config.color_gridline,
    )
    ax.set_axisbelow(True)


def _scalar_bar_figure(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    ylabel: str,
    title: str,
    ylim: tuple[float, float] | None = (0.0, 1.12),
    colors: str | list[str] | None = None,
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    cfg = config or PlotConfig()
    use_probly_style()
    fig, target_ax = _resolve_axes(ax, cfg)
    bar_colors = colors if colors is not None else [cfg.color(i) for i in range(len(labels))]

    bars = target_ax.bar(list(labels), list(values), color=bar_colors, alpha=cfg.histogram_alpha)
    target_ax.bar_label(bars, fmt="%.3f", padding=3)
    target_ax.tick_params(axis="x", rotation=12)
    if ylim is not None:
        target_ax.set_ylim(*ylim)
    else:
        target_ax.margins(y=0.18)
    target_ax.set_ylabel(ylabel)
    target_ax.set_title(title)
    _apply_grid(target_ax, cfg, axis="y")
    return fig


def plot_ece(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    *,
    num_bins: int = 15,
    ece: float | None = None,
    title: str = "Reliability Diagram",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    cfg = config or PlotConfig()
    use_probly_style()
    fig, target_ax = _resolve_axes(ax, cfg)

    probs = np.asarray(probabilities, dtype=float)
    labels = np.asarray(y_true)
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    bin_ids = np.clip((confidence * num_bins).astype(int), 0, num_bins - 1)

    conf_vals, acc_vals = [], []
    for idx in range(num_bins):
        mask = bin_ids == idx
        if np.any(mask):
            conf_vals.append(float(confidence[mask].mean()))
            acc_vals.append(float(correct[mask].mean()))

    target_ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color=cfg.color_neutral, label="Perfect")
    if conf_vals:
        conf_arr = np.asarray(conf_vals)
        acc_arr = np.asarray(acc_vals)
        _plot_line_with_outline(
            target_ax,
            conf_arr,
            acc_arr,
            linewidth=cfg.line_width,
            color=cfg.color(0),
            marker="o",
            label="Model",
            zorder=3,
        )
        target_ax.fill_between(
            conf_arr,
            acc_arr,
            conf_arr,
            color=cfg.color_positive,
            alpha=cfg.fill_alpha,
            label="Gap",
        )

    header = f"{title} (ECE = {ece:.3f})" if ece is not None else title
    target_ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.05), xlabel="Mean Confidence", ylabel="Accuracy", title=header)
    target_ax.legend(loc="upper left")
    _apply_grid(target_ax, cfg)
    return fig


def plot_classwise_ece(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    *,
    num_bins: int = 15,
    classwise_ece: float | None = None,
    title: str = "Classwise ECE",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    cfg = config or PlotConfig()
    probs = np.asarray(probabilities, dtype=float)
    labels = np.asarray(y_true)
    num_classes = probs.shape[1]
    edges = np.linspace(0.0, 1.0, num_bins + 1)

    per_class = np.zeros(num_classes, dtype=float)
    for c in range(num_classes):
        p_c = probs[:, c]
        y_c = (labels == c).astype(float)
        bin_ids = np.minimum((p_c * num_bins).astype(int), num_bins - 1)
        for b in range(num_bins):
            mask = bin_ids == b
            if mask.any():
                per_class[c] += mask.mean() * abs(y_c[mask].mean() - p_c[mask].mean())

    header = f"{title} ({classwise_ece:.3f})" if classwise_ece is not None else title
    upper = max(float(per_class.max()) * 1.2, 0.05) if per_class.size else 0.05
    return _scalar_bar_figure(
        [f"Class {c}" for c in range(num_classes)],
        per_class,
        ylabel="Calibration Error",
        title=header,
        ylim=(0.0, upper),
        ax=ax,
        config=cfg,
    )


# Skalar-Metriken direkt Ã¼ber _scalar_bar_figure (kein separater Wrapper-Ballast)
def plot_accuracy(value: float, *, title: str = "Accuracy", ax: Axes | None = None, config: PlotConfig | None = None) -> Figure | SubFigure:
    return _scalar_bar_figure(["Accuracy"], [float(value)], ylabel="Score", title=title, ax=ax, config=config)


def plot_false_positive_rate(value: float, *, title: str = "False Positive Rate", ax: Axes | None = None, config: PlotConfig | None = None) -> Figure | SubFigure:
    return _scalar_bar_figure(["FPR"], [float(value)], ylabel="Rate", title=title, ax=ax, config=config)


def plot_false_negative_rate(value: float, *, title: str = "False Negative Rate", ax: Axes | None = None, config: PlotConfig | None = None) -> Figure | SubFigure:
    return _scalar_bar_figure(["FNR"], [float(value)], ylabel="Rate", title=title, ax=ax, config=config)


def plot_roc_auc_score(value: float, *, title: str = "ROC AUC", ax: Axes | None = None, config: PlotConfig | None = None) -> Figure | SubFigure:
    return _scalar_bar_figure(["ROC AUC"], [float(value)], ylabel="Score", title=title, ax=ax, config=config)


def plot_auc(value: float, *, title: str = "AUC", ax: Axes | None = None, config: PlotConfig | None = None) -> Figure | SubFigure:
    return _scalar_bar_figure(["AUC"], [float(value)], ylabel="Score", title=title, ax=ax, config=config)


def plot_average_precision_score(value: float, *, title: str = "Average Precision", ax: Axes | None = None, config: PlotConfig | None = None) -> Figure | SubFigure:
    return _scalar_bar_figure(["AP"], [float(value)], ylabel="Score", title=title, ax=ax, config=config)


def plot_coverage(value: float, *, title: str = "Coverage", ax: Axes | None = None, config: PlotConfig | None = None) -> Figure | SubFigure:
    return _scalar_bar_figure(["Coverage"], [float(value)], ylabel="Coverage", title=title, ax=ax, config=config)


def plot_convex_hull_coverage(value: float, *, title: str = "Convex Hull Coverage", ax: Axes | None = None, config: PlotConfig | None = None) -> Figure | SubFigure:
    return _scalar_bar_figure(["Convex Hull Coverage"], [float(value)], ylabel="Coverage", title=title, ax=ax, config=config)


def plot_average_interval_width(value: float, *, title: str = "Average Interval Width", ax: Axes | None = None, config: PlotConfig | None = None) -> Figure | SubFigure:
    cfg = config or PlotConfig()
    return _scalar_bar_figure(["Interval Width"], [float(value)], ylabel="Width", title=title, ylim=None, colors=cfg.color(5), ax=ax, config=cfg)


def plot_efficiency(value: float, *, label: str = "Efficiency", title: str = "Efficiency", ax: Axes | None = None, config: PlotConfig | None = None) -> Figure | SubFigure:
    cfg = config or PlotConfig()
    return _scalar_bar_figure([label], [float(value)], ylabel="Value", title=title, ylim=None, colors=cfg.color(5), ax=ax, config=cfg)


__all__ = [
    "plot_accuracy",
    "plot_auc",
    "plot_average_interval_width",
    "plot_average_precision_score",
    "plot_classwise_ece",
    "plot_convex_hull_coverage",
    "plot_coverage",
    "plot_ece",
    "plot_efficiency",
    "plot_false_negative_rate",
    "plot_false_positive_rate",
    "plot_pr_curve",
    "plot_roc_auc_score",
    "plot_roc_curve",
]