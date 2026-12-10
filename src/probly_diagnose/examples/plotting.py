"""Plotting utilities for probly_diagnose aligned with probly.plot."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
import warnings

from matplotlib.colors import LinearSegmentedColormap
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

from probly.plot import PlotConfig, plot_pr_curve, plot_roc_curve, use_probly_style

from .metrics import resolve_metric_name
from .utils import to_numpy

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def _to_float_or_none(value: Any) -> float | None:
    """Convert a scalar-like metric value to float, or return None if invalid."""
    if value is None:
        return None
    arr = np.asarray(to_numpy(value), dtype=float).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr[0]):
        return None
    return float(arr[0])


def _to_int_labels_or_none(y_test: Any) -> np.ndarray | None:
    """Convert 1D integer class labels to a NumPy array, or return None for non-label targets."""
    if y_test is None:
        return None
    try:
        arr = np.asarray(to_numpy(y_test), dtype=int)
    except (TypeError, ValueError):
        return None
    return arr.reshape(-1) if arr.ndim == 1 else None


def _extract_xy(value: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract (x, y) coordinate arrays from a tuple/list or a 2D array."""
    if value is None:
        return None
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        x = np.asarray(to_numpy(value[0]), dtype=float).reshape(-1)
        y = np.asarray(to_numpy(value[1]), dtype=float).reshape(-1)
        if x.size > 0 and y.size > 0 and x.size == y.size:
            return x, y
        return None

    arr = np.asarray(to_numpy(value), dtype=float)
    if arr.ndim == 2 and arr.shape[0] == 2:
        return arr[0].reshape(-1), arr[1].reshape(-1)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr[:, 0].reshape(-1), arr[:, 1].reshape(-1)
    return None


def _sort_alphabetically(items: Any) -> Any:
    """Sort a dict by keys, a list of strings, or (name, action) pairs alphabetically."""
    if isinstance(items, dict):
        return dict(sorted(items.items(), key=lambda x: str(x[0])))
    return sorted(items, key=lambda x: str(x[0]) if isinstance(x, tuple) else str(x))


def _format_metric_label(key: str) -> str:
    """Format a snake_case metric key into a readable title-cased axis label."""
    return key.replace("_", " ").title()


def _apply_grid(ax: Axes, config: PlotConfig, axis: str = "both") -> None:
    """Apply probly's standard dashed grid styling to an axes."""
    ax.grid(
        True,
        axis=axis,
        linestyle=config.grid_linestyle,
        alpha=config.grid_alpha,
        color=config.color_gridline,
    )
    ax.set_axisbelow(True)


def _plot_line_with_outline(
    ax: Axes,
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
    *,
    color: str,
    linewidth: float,
    outline_delta: float = 2.0,
    marker: str | None = None,
    label: str | None = None,
) -> None:
    """Plot a line with a white outline matching probly.plot's curve styling."""
    ax.plot(
        x,
        y,
        color="white",
        linewidth=linewidth + outline_delta,
        label="_nolegend_",
        zorder=2,
    )
    ax.plot(
        x,
        y,
        color=color,
        linewidth=linewidth,
        marker=marker,
        label=label,
        zorder=3,
    )


def _plot_calibration_group(
    results: dict[str, Any],
    probabilities: Any,
    y_test: Any,
    num_bins: int,
    config: PlotConfig,
) -> None:
    """Plot reliability diagram (ECE) and classwise ECE bar chart in alphabetical order."""
    has_ece = "ece" in results
    has_classwise = "classwise_ece" in results and results["classwise_ece"] is not None

    if not has_ece and not has_classwise:
        return

    probs_arr = np.asarray(to_numpy(probabilities), dtype=float) if probabilities is not None else None
    y_arr = _to_int_labels_or_none(y_test)
    ece_val = _to_float_or_none(results.get("ece"))

    can_plot_reliability = (
        has_ece
        and probs_arr is not None
        and probs_arr.ndim == 2
        and probs_arr.shape[1] > 0
        and y_arr is not None
        and y_arr.shape[0] == probs_arr.shape[0]
    )

    for metric in _sort_alphabetically(["ece", "classwise_ece"]):
        if metric == "ece" and can_plot_reliability and probs_arr is not None and y_arr is not None:
            valid_mask = np.isfinite(probs_arr).all(axis=1)
            if not np.any(valid_mask):
                continue

            valid_probs = probs_arr[valid_mask]
            valid_y = y_arr[valid_mask]
            confidence = valid_probs.max(axis=1)
            predicted_classes = valid_probs.argmax(axis=1)
            correct = predicted_classes == valid_y

            bins = np.linspace(0.0, 1.0, num_bins + 1)
            bin_ids = np.clip((confidence * num_bins).astype(int), 0, num_bins - 1)

            mean_confidence: list[float] = []
            mean_accuracy: list[float] = []
            for i in range(num_bins):
                mask = bin_ids == i
                if np.any(mask):
                    mean_confidence.append(float(confidence[mask].mean()))
                    mean_accuracy.append(float(correct[mask].mean()))

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=config.dpi)

            ax1.plot(
                [0, 1],
                [0, 1],
                linestyle="--",
                color=config.color_neutral,
                label="Perfect Calibration",
            )
            if len(mean_confidence) > 0:
                conf_arr = np.asarray(mean_confidence)
                acc_arr = np.asarray(mean_accuracy)
                _plot_line_with_outline(
                    ax1,
                    conf_arr,
                    acc_arr,
                    color=config.color(0),
                    linewidth=config.line_width,
                    marker="o",
                    label="Model Calibration",
                )
                ax1.fill_between(
                    conf_arr,
                    acc_arr,
                    conf_arr,
                    color=config.color_positive,
                    alpha=config.fill_alpha,
                    label="Calibration Gap",
                )
            ax1.set_xlim(0.0, 1.0)
            ax1.set_ylim(0.0, 1.05)
            ax1.set_xlabel("Mean Confidence")
            ax1.set_ylabel("Accuracy")
            title = "Reliability Diagram"
            if ece_val is not None:
                title += f" (ECE = {ece_val:.3f})"
            ax1.set_title(title)
            ax1.legend(loc="upper left")
            _apply_grid(ax1, config)

            if np.any(correct):
                ax2.hist(
                    confidence[correct],
                    bins=bins,
                    alpha=config.histogram_alpha,
                    color=config.color_negative,
                    label="Correct",
                )
            if np.any(~correct):
                ax2.hist(
                    confidence[~correct],
                    bins=bins,
                    alpha=config.histogram_alpha,
                    color=config.color_positive,
                    label="Wrong",
                )
            ax2.set_xlim(0.0, 1.0)
            ax2.set_xlabel("Confidence")
            ax2.set_ylabel("Number of Samples")
            ax2.set_title("Confidence Distribution")
            if np.any(correct) or np.any(~correct):
                ax2.legend(loc="upper left")
            _apply_grid(ax2, config)

            fig.tight_layout()
            plt.show()

        elif metric == "classwise_ece" and has_classwise:
            raw_cw = results["classwise_ece"]
            if isinstance(raw_cw, dict):
                labels = [str(k) for k in raw_cw]
                vals = np.asarray(
                    [_to_float_or_none(v) if _to_float_or_none(v) is not None else np.nan for v in raw_cw.values()],
                    dtype=float,
                )
            else:
                vals = np.asarray(to_numpy(raw_cw), dtype=float).reshape(-1)
                labels = ["Classwise ECE"] if vals.size == 1 else [f"Class {i}" for i in range(vals.size)]

            if vals.size > 0:
                order = np.argsort(np.nan_to_num(vals, nan=-np.inf))
                sorted_labels = [labels[i] for i in order]
                sorted_vals = vals[order]

                fig, ax = plt.subplots(
                    figsize=(7.5, max(3.2, 0.45 * len(sorted_labels) + 1.5)),
                    dpi=config.dpi,
                )
                y_pos = np.arange(len(sorted_labels))
                bars = ax.barh(y_pos, sorted_vals, color=config.color(0), alpha=0.85)
                ax.bar_label(bars, fmt="%.3f", padding=3)
                ax.set_xlim(0.0, 1.05)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(sorted_labels)
                ax.set_xlabel("Classwise ECE")
                ax.set_title("Classwise ECE")
                _apply_grid(ax, config, axis="x")
                if ece_val is not None:
                    ax.axvline(
                        ece_val,
                        linestyle="--",
                        linewidth=config.line_width,
                        color=config.color_positive,
                        label=f"Overall ECE ({ece_val:.3f})",
                    )
                    ax.legend(loc="lower right")
                fig.tight_layout()
                plt.show()


def _plot_curve_group(results: dict[str, Any], config: PlotConfig) -> None:
    """Plot PR and ROC curves (or scalar AUC/AP fallback) without empty subplots."""
    roc_xy = _extract_xy(results.get("roc_curve"))
    pr_xy = _extract_xy(results.get("precision_recall_curve"))
    roc_auc = _to_float_or_none(results.get("roc_auc_score"))
    ap_score = _to_float_or_none(results.get("average_precision_score"))
    generic_auc = _to_float_or_none(results.get("auc"))

    if roc_xy is None and pr_xy is None and roc_auc is None and ap_score is None and generic_auc is None:
        return

    if roc_xy is None and pr_xy is None:
        scalar_items = {
            k: v
            for k, v in [
                ("roc_auc_score", roc_auc),
                ("average_precision_score", ap_score),
                ("auc", generic_auc),
            ]
            if v is not None
        }
        scalar_items = _sort_alphabetically(scalar_items)
        display_labels = [_format_metric_label(k) for k in scalar_items]
        bar_colors = [config.color(i) for i in range(len(scalar_items))]
        fig, ax = plt.subplots(1, 1, figsize=(6.2, 4.4), dpi=config.dpi)
        bars = ax.bar(display_labels, list(scalar_items.values()), color=bar_colors, alpha=0.85)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.tick_params(axis="x", rotation=12)
        ax.set_ylim(0.0, 1.12)
        ax.set_ylabel("Score")
        ax.set_title("AUC / AP Summary")
        _apply_grid(ax, config, axis="y")
        fig.tight_layout()
        plt.show()
        return

    panels: list[str] = []
    if pr_xy is not None:
        panels.append("pr")
    if roc_xy is not None:
        panels.append("roc")

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(5.8 * len(panels), 4.4),
        dpi=config.dpi,
        squeeze=False,
    )

    for ax, panel in zip(axes[0], panels, strict=True):
        if panel == "pr" and pr_xy is not None:
            p_vals, r_vals = pr_xy
            score = ap_score if ap_score is not None else generic_auc
            if score is not None:
                plot_pr_curve(recall=r_vals, precision=p_vals, aupr=score, ax=ax, config=config)
            else:
                _plot_line_with_outline(
                    ax,
                    r_vals,
                    p_vals,
                    color=config.color(0),
                    linewidth=config.line_width,
                    label="PR",
                )
                ax.set_xlim(0.0, 1.0)
                ax.set_ylim(0.0, 1.05)
                ax.set_xlabel("Recall")
                ax.set_ylabel("Precision")
                ax.set_title("Precision-Recall Curve")
                ax.legend(loc="lower left")
                _apply_grid(ax, config)
        elif panel == "roc" and roc_xy is not None:
            fpr, tpr = roc_xy
            score = roc_auc if roc_auc is not None else generic_auc
            if score is not None:
                plot_roc_curve(fpr=fpr, tpr=tpr, auroc=score, ax=ax, config=config)
            else:
                _plot_line_with_outline(
                    ax,
                    fpr,
                    tpr,
                    color=config.color(0),
                    linewidth=config.line_width,
                    label="ROC",
                )
                ax.plot(
                    [0, 1],
                    [0, 1],
                    linestyle="--",
                    color=config.color_neutral,
                    label="Random",
                )
                ax.set_xlim(0.0, 1.0)
                ax.set_ylim(0.0, 1.05)
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title("ROC Curve")
                ax.legend(loc="lower right")
                _apply_grid(ax, config)

    fig.tight_layout()
    plt.show()


def _plot_set_interval_group(results: dict[str, Any], config: PlotConfig) -> None:
    """Plot coverage and interval size/efficiency metrics without empty subplots."""
    keys = ["coverage", "convex_hull_coverage", "average_interval_width", "efficiency"]
    present = {k: _to_float_or_none(results.get(k)) for k in keys}
    present = {k: v for k, v in present.items() if v is not None}

    if not present:
        return

    rate_keys = _sort_alphabetically([k for k in ["coverage", "convex_hull_coverage"] if k in present])
    size_keys = _sort_alphabetically([k for k in ["average_interval_width", "efficiency"] if k in present])

    panels: list[str] = []
    if rate_keys:
        panels.append("rates")
    if size_keys:
        panels.append("size")

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(5.8 * len(panels), 4.4),
        dpi=config.dpi,
        squeeze=False,
    )

    for ax, panel in zip(axes[0], panels, strict=True):
        if panel == "rates":
            rate_labels = [_format_metric_label(k) for k in rate_keys]
            bars_rates = ax.bar(
                rate_labels,
                [present[k] for k in rate_keys],
                color=config.color(0),
                alpha=0.85,
            )
            ax.bar_label(bars_rates, fmt="%.3f", padding=3)
            ax.tick_params(axis="x", rotation=12)
            ax.set_ylim(0.0, 1.12)
            ax.set_ylabel("Score / Coverage")
            ax.set_title("Coverage Metrics")
            _apply_grid(ax, config, axis="y")
        else:
            size_labels = [_format_metric_label(k) for k in size_keys]
            bars_size = ax.bar(
                size_labels,
                [present[k] for k in size_keys],
                color=config.color(5),
                alpha=0.85,
            )
            ax.bar_label(bars_size, fmt="%.3f", padding=3)
            ax.tick_params(axis="x", rotation=12)
            ax.margins(y=0.18)
            ax.set_ylabel("Value")
            ax.set_title("Width & Efficiency")
            _apply_grid(ax, config, axis="y")

    fig.tight_layout()
    plt.show()


def _plot_comparison_group(
    results: dict[str, Any],
    probabilities: Any,
    y_test: Any,
    config: PlotConfig,
) -> None:
    """Plot requested classification/error rates alongside a confusion matrix."""
    comp_keys = ["accuracy", "false_positive_rate", "false_negative_rate"]
    present = {k: _to_float_or_none(results.get(k)) for k in comp_keys}
    present = _sort_alphabetically({k: v for k, v in present.items() if v is not None})

    if not present:
        return

    probs_arr = np.asarray(to_numpy(probabilities), dtype=float) if probabilities is not None else None
    y_arr = _to_int_labels_or_none(y_test)
    valid_cm = (
        np.isfinite(probs_arr).all(axis=1)
        if probs_arr is not None and probs_arr.ndim == 2
        else None
    )

    can_plot_cm = (
        probs_arr is not None
        and probs_arr.ndim == 2
        and probs_arr.shape[1] > 1
        and y_arr is not None
        and y_arr.shape[0] == probs_arr.shape[0]
        and valid_cm is not None
        and bool(np.any(valid_cm))
    )

    if can_plot_cm:
        fig, (ax_bar, ax_cm) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=config.dpi)
    else:
        fig, ax_bar = plt.subplots(1, 1, figsize=(6.2, 4.4), dpi=config.dpi)
        ax_cm = None

    metric_color_map = {
        "accuracy": config.color(0),
        "false_negative_rate": config.color_positive,
        "false_positive_rate": config.color(3),
    }
    display_labels = [_format_metric_label(k) for k in present]
    bar_colors = [metric_color_map.get(k, config.color(0)) for k in present]
    bars = ax_bar.bar(display_labels, list(present.values()), color=bar_colors, alpha=0.85)
    ax_bar.bar_label(bars, fmt="%.3f", padding=3)
    ax_bar.tick_params(axis="x", rotation=12)
    ax_bar.set_ylim(0.0, 1.12)
    ax_bar.set_ylabel("Rate / Score")
    ax_bar.set_title("Classification & Error Rates")
    _apply_grid(ax_bar, config, axis="y")

    if (
        can_plot_cm
        and ax_cm is not None
        and probs_arr is not None
        and y_arr is not None
        and valid_cm is not None
    ):
        preds = probs_arr[valid_cm].argmax(axis=1)
        true_labels = y_arr[valid_cm]
        num_classes = probs_arr.shape[1]
        cm = np.zeros((num_classes, num_classes), dtype=int)
        for t, p in zip(true_labels, preds, strict=True):
            if 0 <= t < num_classes and 0 <= p < num_classes:
                cm[t, p] += 1

        probly_cmap = LinearSegmentedColormap.from_list("probly_blues", ["#ffffff", config.color(0)])
        im = ax_cm.imshow(cm, cmap=probly_cmap, aspect="equal")
        fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
        ticks = np.arange(num_classes)
        ax_cm.set_xticks(ticks)
        ax_cm.set_yticks(ticks)
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("True")
        ax_cm.set_title("Confusion Matrix")
        thresh = cm.max() * 0.55 if cm.size > 0 else 0.5
        cell_fontsize = 9 if num_classes <= 6 else 8
        for i in range(num_classes):
            for j in range(num_classes):
                ax_cm.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=cell_fontsize,
                )

    fig.tight_layout()
    plt.show()


def plot_results_figure(
    results: dict[str, Any],
    probabilities: Any,
    y_test: Any,
    num_bins: int = 15,
    config: PlotConfig | None = None,
) -> None:
    """Plot supported metric visualizations across all four metric groups."""
    use_probly_style()
    if not any(f.name == "Fira Sans" for f in fm.fontManager.ttflist):
        plt.rcParams["font.weight"] = 400
        plt.rcParams["axes.labelweight"] = 700

    plot_config = config or PlotConfig()
    sorted_results = _sort_alphabetically(results)
    for _, plot_fn in _sort_alphabetically([
        ("calibration", lambda: _plot_calibration_group(sorted_results, probabilities, y_test, num_bins, plot_config)),
        ("comparison", lambda: _plot_comparison_group(sorted_results, probabilities, y_test, plot_config)),
        ("curve", lambda: _plot_curve_group(sorted_results, plot_config)),
        ("set_interval", lambda: _plot_set_interval_group(sorted_results, plot_config)),
    ]):
        plot_fn()


def plot_safely(
    results: dict[str, Any],
    prediction: Any,
    y_test: Any,
    num_bins: int,
    config: PlotConfig | None = None,
) -> None:
    """Plot diagnostic figures while ensuring plotting errors never discard results."""
    try:
        plot_results = {
            "ece" if resolve_metric_name(n) == "expected_calibration_error" else resolve_metric_name(n): v
            for n, v in results.items()
        }
        if prediction is None:
            plot_results.pop("ece", None)

        plot_results_figure(
            plot_results,
            None if prediction is None else prediction.probabilities,
            y_test,
            num_bins,
            config=config,
        )
    except Exception as exc:
        plt.close("all")
        warnings.warn(f"Plotting failed: {type(exc).__name__}: {exc}", stacklevel=2)