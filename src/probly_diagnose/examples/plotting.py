"""Plotting utilities and table formatting for probly_diagnose aligned with probly.plot."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal
import warnings

from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np

from probly.plot import PlotConfig, plot_pr_curve, plot_roc_curve, use_probly_style
from probly.representation.conformal_set import IntervalConformalSet
from probly.representation.credal_set import CredalSet

from .metrics import resolve_metric_name
from .ood_plot import plot_ood
from .utils import to_numpy

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes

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


# --- Small shared helpers ---


def _canonical(results: dict[str, Any]) -> dict[str, Any]:
    """Normalize metric keys while preserving insertion order."""
    return {resolve_metric_name(k): v for k, v in results.items()}


def _ordered_keys(
    metrics: dict[str, Any],
    candidates: Sequence[str],
    *,
    sort_alphabetically: bool,
) -> list[str]:
    """Return matching keys sorted alphabetically (defaults) or in user order."""
    if sort_alphabetically:
        return sorted(k for k in candidates if k in metrics)
    allowed = set(candidates)
    return [k for k in metrics if k in allowed]


def _ordered_groups(metrics: dict[str, Any], *, sort_alphabetically: bool) -> list[str]:
    """Return active plot groups in alphabetical order or order of first metric appearance."""
    all_groups = ("calibration", "comparison", "curve", "set_interval")
    if sort_alphabetically:
        return list(all_groups)
    seen: list[str] = []
    for key in metrics:
        group = _METRIC_GROUPS.get(key)
        if group is not None and group not in seen:
            seen.append(group)
    return seen


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    arr = np.asarray(to_numpy(value), dtype=float).reshape(-1)
    return float(arr[0]) if arr.size > 0 and np.isfinite(arr[0]) else None


def _extract_xy(value: object) -> tuple[np.ndarray, np.ndarray] | None:
    if value is None:
        return None
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        x = np.asarray(to_numpy(value[0]), dtype=float).reshape(-1)
        y = np.asarray(to_numpy(value[1]), dtype=float).reshape(-1)
        return (x, y) if x.size > 0 and x.size == y.size else None
    arr = np.asarray(to_numpy(value), dtype=float)
    if arr.ndim == 2 and arr.shape[0] == 2:
        return arr[0].reshape(-1), arr[1].reshape(-1)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr[:, 0].reshape(-1), arr[:, 1].reshape(-1)
    return None


def _probs_and_labels(result: DiagnoseResult) -> tuple[np.ndarray, np.ndarray] | None:
    """Return finite 2D probabilities and matching 1D integer labels, or None."""
    if result.probabilities is None or result.y_true is None:
        return None
    probs = np.asarray(to_numpy(result.probabilities), dtype=float)
    try:
        labels = np.asarray(to_numpy(result.y_true), dtype=int)
    except (TypeError, ValueError):
        return None
    if probs.ndim != 2 or probs.shape[1] == 0 or labels.ndim != 1 or labels.shape[0] != probs.shape[0]:
        return None
    mask = np.isfinite(probs).all(axis=1)
    return (probs[mask], labels[mask]) if np.any(mask) else None


def _format_label(key: str) -> str:
    return key.replace("_", " ").title()


def _apply_style() -> None:
    use_probly_style()


def _get_axes(ax: Axes | None, config: PlotConfig) -> Axes:
    if ax is not None:
        return ax
    _apply_style()
    _, new_ax = plt.subplots(figsize=config.figure_size, dpi=config.dpi)
    return new_ax


def _style_grid(ax: Axes, config: PlotConfig, axis: Literal["both", "x", "y"] = "both") -> None:
    ax.grid(
        True,
        axis=axis,
        linestyle=config.grid_linestyle,
        alpha=config.grid_alpha,
        color=config.color_gridline,
    )
    ax.set_axisbelow(True)


def _plot_bars(
    ax: Axes,
    values: dict[str, float],
    config: PlotConfig,
    *,
    colors: str | list[str],
    ylabel: str,
    title: str,
    ylim: tuple[float, float] | None = (0.0, 1.12),
) -> None:
    bars = ax.bar(list(values), list(values.values()), color=colors, alpha=0.85)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.tick_params(axis="x", rotation=12)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.margins(y=0.18)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _style_grid(ax, config, axis="y")


# --- Text Table ---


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
        rows.append(
            (
                canonical,
                val_str,
                _METRIC_GROUPS.get(canonical, "other"),
            )
        )

    headers = ("Metric", "Value", "Group")
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def _row(cells: tuple[str, ...]) -> str:
        return "|" + "|".join(f" {c:<{w}} " for c, w in zip(cells, widths, strict=True)) + "|"

    return "\n".join([border, _row(headers), border, *(_row(r) for r in rows), border])


# --- Group 1: Calibration ---


def plot_reliability(
    result: DiagnoseResult,
    *,
    title: str = "Reliability Diagram",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Axes:
    """Plot the reliability diagram onto a new or existing axes."""
    data = _probs_and_labels(result)
    if data is None:
        msg = (
            "Cannot plot reliability diagram: result contains no finite 2D class probabilities "
            "with matching 1D integer labels."
        )
        raise ValueError(msg)

    cfg = config or PlotConfig()
    ax = _get_axes(ax, cfg)
    probs, labels = data
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    bin_ids = np.clip((confidence * result.num_bins).astype(int), 0, result.num_bins - 1)

    masks = [m for i in range(result.num_bins) if np.any(m := (bin_ids == i))]
    conf_arr = np.asarray([float(confidence[m].mean()) for m in masks])
    acc_arr = np.asarray([float(correct[m].mean()) for m in masks])

    ax.plot([0, 1], [0, 1], linestyle="--", color=cfg.color_neutral, label="Perfect Calibration")
    if conf_arr.size > 0:
        ax.plot(conf_arr, acc_arr, color="white", linewidth=cfg.line_width + 2.0, label="_nolegend_", zorder=2)
        ax.plot(
            conf_arr,
            acc_arr,
            color=cfg.color(0),
            linewidth=cfg.line_width,
            marker="o",
            label="Model Calibration",
            zorder=3,
        )
        ax.fill_between(
            conf_arr, acc_arr, conf_arr, color=cfg.color_positive, alpha=cfg.fill_alpha, label="Calibration Gap"
        )

    metrics = _canonical(result)
    ece_val = _to_float(metrics.get("expected_calibration_error"))
    cw_val = _to_float(metrics.get("classwise_ece"))

    ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.05), xlabel="Mean Confidence", ylabel="Accuracy")
    ax.set_title(f"{title} (ECE = {ece_val:.3f})" if ece_val is not None else title)
    if cw_val is not None:
        ax.text(0.97, 0.04, f"Classwise ECE = {cw_val:.3f}", transform=ax.transAxes, ha="right")
    ax.legend(loc="upper left")
    _style_grid(ax, cfg)
    return ax


def plot_confidence_histogram(
    result: DiagnoseResult,
    *,
    title: str = "Confidence Distribution",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Axes:
    """Plot the confidence histogram (correct vs. wrong) onto a new or existing axes."""
    data = _probs_and_labels(result)
    if data is None:
        msg = (
            "Cannot plot confidence histogram: result contains no finite 2D class probabilities "
            "with matching 1D integer labels."
        )
        raise ValueError(msg)

    cfg = config or PlotConfig()
    ax = _get_axes(ax, cfg)
    probs, labels = data
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    bins = np.linspace(0.0, 1.0, result.num_bins + 1).tolist()

    if np.any(correct):
        ax.hist(confidence[correct], bins=bins, alpha=cfg.histogram_alpha, color=cfg.color_negative, label="Correct")
    if np.any(~correct):
        ax.hist(confidence[~correct], bins=bins, alpha=cfg.histogram_alpha, color=cfg.color_positive, label="Wrong")

    ax.set(xlim=(0.0, 1.0), xlabel="Confidence", ylabel="Number of Samples", title=title)
    ax.legend(loc="upper left")
    _style_grid(ax, cfg)
    return ax


def _plot_calibration_group(result: DiagnoseResult, config: PlotConfig) -> None:
    """Plot reliability diagram and confidence distribution side by side."""
    metrics = _canonical(result)
    if "expected_calibration_error" not in metrics and "classwise_ece" not in metrics:
        return
    if _probs_and_labels(result) is None:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=config.dpi)
    plot_reliability(result, ax=ax1, config=config)
    plot_confidence_histogram(result, ax=ax2, config=config)
    fig.tight_layout()
    plt.show()


# --- Group 2: Curves ---


def plot_pr(
    result: DiagnoseResult,
    *,
    title: str | None = None,
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Axes:
    """Plot the Precision-Recall curve via probly.plot.plot_pr_curve."""
    metrics = _canonical(result)
    pr_xy = _extract_xy(metrics.get("precision_recall_curve"))
    if pr_xy is None:
        msg = "Cannot plot PR curve: 'precision_recall_curve' was not computed in this DiagnoseResult."
        raise ValueError(msg)

    cfg = config or PlotConfig()
    ax = _get_axes(ax, cfg)
    p_vals, r_vals = pr_xy
    ap_score = _to_float(metrics.get("average_precision_score"))
    score = ap_score if ap_score is not None else _to_float(metrics.get("auc"))
    if score is not None:
        plot_pr_curve(recall=r_vals, precision=p_vals, aupr=score, ax=ax, config=cfg)
    else:
        ax.plot(r_vals, p_vals, color="white", linewidth=cfg.line_width + 2.0, label="_nolegend_", zorder=2)
        ax.plot(r_vals, p_vals, color=cfg.color(0), linewidth=cfg.line_width, label="PR", zorder=3)
        ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.05), xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve")
        ax.legend(loc="lower left")
        _style_grid(ax, cfg)
    if title is not None:
        ax.set_title(title)
    return ax


def plot_roc(
    result: DiagnoseResult,
    *,
    title: str | None = None,
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Axes:
    """Plot the ROC curve via probly.plot.plot_roc_curve."""
    metrics = _canonical(result)
    roc_xy = _extract_xy(metrics.get("roc_curve"))
    if roc_xy is None:
        msg = "Cannot plot ROC curve: 'roc_curve' was not computed in this DiagnoseResult."
        raise ValueError(msg)

    cfg = config or PlotConfig()
    ax = _get_axes(ax, cfg)
    fpr, tpr = roc_xy
    roc_auc = _to_float(metrics.get("roc_auc_score"))
    score = roc_auc if roc_auc is not None else _to_float(metrics.get("auc"))
    if score is not None:
        plot_roc_curve(fpr=fpr, tpr=tpr, auroc=score, ax=ax, config=cfg)
    else:
        ax.plot(fpr, tpr, color="white", linewidth=cfg.line_width + 2.0, label="_nolegend_", zorder=2)
        ax.plot(fpr, tpr, color=cfg.color(0), linewidth=cfg.line_width, label="ROC", zorder=3)
        ax.plot([0, 1], [0, 1], linestyle="--", color=cfg.color_neutral, label="Random")
        ax.set(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.05),
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title="ROC Curve",
        )
        ax.legend(loc="lower right")
        _style_grid(ax, cfg)
    if title is not None:
        ax.set_title(title)
    return ax


def _plot_curve_group(result: DiagnoseResult, config: PlotConfig) -> None:
    """Plot PR and ROC curves (or scalar AUC/AP fallback)."""
    metrics = _canonical(result)
    curve_dispatch = {"precision_recall_curve": plot_pr, "roc_curve": plot_roc}
    curve_keys = [
        k
        for k in _ordered_keys(metrics, tuple(curve_dispatch), sort_alphabetically=result.sort_alphabetically)
        if _extract_xy(metrics.get(k)) is not None
    ]

    if curve_keys:
        fig, axes = plt.subplots(
            1, len(curve_keys), figsize=(5.8 * len(curve_keys), 4.4), dpi=config.dpi, squeeze=False
        )
        for ax, key in zip(axes[0], curve_keys, strict=True):
            curve_dispatch[key](result, ax=ax, config=config)
        fig.tight_layout()
        plt.show()
        return

    scalar_keys = _ordered_keys(
        metrics,
        ("auc", "average_precision_score", "roc_auc_score"),
        sort_alphabetically=result.sort_alphabetically,
    )
    scalars = {_format_label(k): v for k in scalar_keys if (v := _to_float(metrics.get(k))) is not None}
    if not scalars:
        return

    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=config.dpi)
    _plot_bars(
        ax,
        scalars,
        config,
        colors=[config.color(i) for i in range(len(scalars))],
        ylabel="Score",
        title="AUC / AP Summary",
    )
    fig.tight_layout()
    plt.show()


# --- Group 3: Sets & Intervals ---


def _efficiency_label(representation: object) -> str:
    if isinstance(representation, CredalSet):
        return "Efficiency\n(higher is better)"
    if isinstance(representation, IntervalConformalSet):
        return "Mean Interval Width\n(lower is better)"
    return "Mean Set Size\n(lower is better)"


def _plot_set_interval_group(result: DiagnoseResult, config: PlotConfig) -> None:
    """Plot coverage and interval width/efficiency metrics."""
    metrics = _canonical(result)
    rate_keys = _ordered_keys(
        metrics, ("convex_hull_coverage", "coverage"), sort_alphabetically=result.sort_alphabetically
    )
    size_keys = _ordered_keys(
        metrics, ("average_interval_width", "efficiency"), sort_alphabetically=result.sort_alphabetically
    )

    rates = {_format_label(k): v for k in rate_keys if (v := _to_float(metrics.get(k))) is not None}
    sizes = {
        (_efficiency_label(result.representation) if k == "efficiency" else _format_label(k)): v
        for k in size_keys
        if (v := _to_float(metrics.get(k))) is not None
    }

    if result.sort_alphabetically:
        panel_order = ["rates", "size"]
    else:
        panel_order = []
        for key in metrics:
            kind = (
                "rates"
                if key in ("coverage", "convex_hull_coverage")
                else "size"
                if key in ("average_interval_width", "efficiency")
                else None
            )
            if kind is not None and kind not in panel_order:
                panel_order.append(kind)

    panel_data = {"rates": rates, "size": sizes}
    panels = [(kind, panel_data[kind]) for kind in panel_order if panel_data[kind]]
    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(5.8 * len(panels), 4.4), dpi=config.dpi, squeeze=False)
    for ax, (kind, vals) in zip(axes[0], panels, strict=True):
        if kind == "rates":
            _plot_bars(ax, vals, config, colors=config.color(0), ylabel="Score / Coverage", title="Coverage Metrics")
        else:
            _plot_bars(ax, vals, config, colors=config.color(5), ylabel="Value", title="Width & Efficiency", ylim=None)
    fig.tight_layout()
    plt.show()


# --- Group 4: Comparison / Classification ---


def plot_confusion_matrix(
    result: DiagnoseResult,
    *,
    title: str = "Confusion Matrix",
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Axes:
    """Plot the confusion matrix onto a new or existing axes."""
    data = _probs_and_labels(result)
    if data is None or data[0].shape[1] < 2:
        msg = (
            "Cannot plot confusion matrix: result needs finite 2D probabilities (at least 2 classes) "
            "and matching 1D integer labels."
        )
        raise ValueError(msg)

    cfg = config or PlotConfig()
    ax = _get_axes(ax, cfg)
    probs, labels = data
    preds = probs.argmax(axis=1)
    num_classes = probs.shape[1]
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(labels, preds, strict=True):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    cmap = LinearSegmentedColormap.from_list("probly_blues", ["#ffffff", cfg.color(0)])
    im = ax.imshow(cm, cmap=cmap, aspect="equal")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(num_classes)
    ax.set(xticks=ticks, yticks=ticks, xlabel="Predicted", ylabel="True", title=title)
    thresh = cm.max() * 0.55 if cm.size > 0 else 0.5
    fontsize = 9 if num_classes <= 6 else 8
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=fontsize,
            )
    return ax


def _plot_comparison_group(result: DiagnoseResult, config: PlotConfig) -> None:
    """Plot classification/error rates alongside a confusion matrix."""
    metrics = _canonical(result)
    comp_keys = _ordered_keys(
        metrics,
        ("accuracy", "false_negative_rate", "false_positive_rate"),
        sort_alphabetically=result.sort_alphabetically,
    )
    present = {k: v for k in comp_keys if (v := _to_float(metrics.get(k))) is not None}
    if not present:
        return

    data = _probs_and_labels(result)
    can_plot_cm = data is not None and data[0].shape[1] > 1
    if can_plot_cm:
        fig, (ax_bar, ax_cm) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=config.dpi)
    else:
        fig, ax_bar = plt.subplots(figsize=(6.2, 4.4), dpi=config.dpi)
        ax_cm = None

    color_map = {
        "accuracy": config.color(0),
        "false_negative_rate": config.color_positive,
        "false_positive_rate": config.color(3),
    }
    _plot_bars(
        ax_bar,
        {_format_label(k): v for k, v in present.items()},
        config,
        colors=[color_map.get(k, config.color(0)) for k in present],
        ylabel="Rate / Score",
        title="Classification & Error Rates",
    )
    if can_plot_cm and ax_cm is not None:
        plot_confusion_matrix(result, ax=ax_cm, config=config)

    fig.tight_layout()
    plt.show()


# --- Orchestration ---


def plot_results_figure(result: DiagnoseResult, config: PlotConfig | None = None) -> None:
    """Plot active diagnostic groups alphabetically (defaults) or in user metric order."""
    _apply_style()
    plot_config = config or PlotConfig()
    group_dispatch = {
        "calibration": _plot_calibration_group,
        "comparison": _plot_comparison_group,
        "curve": _plot_curve_group,
        "set_interval": _plot_set_interval_group,
    }
    for group in _ordered_groups(_canonical(result), sort_alphabetically=result.sort_alphabetically):
        group_dispatch[group](result, plot_config)
    if result.ood is not None:
        plot_ood(result.ood, config=plot_config)
        plt.show()


def plot_safely(result: DiagnoseResult, config: PlotConfig | None = None) -> None:
    """Plot diagnostic figures without discarding results on expected render/data errors."""
    try:
        plot_results_figure(result, config=config)
    except ValueError as exc:
        plt.close("all")
        warnings.warn(f"Plotting failed: {type(exc).__name__}: {exc}", stacklevel=2)
