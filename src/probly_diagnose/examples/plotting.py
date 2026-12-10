from __future__ import annotations

from typing import Any
import warnings

import matplotlib.pyplot as plt
import numpy as np

from .metrics import resolve_metric_name
from .utils import to_numpy


def _to_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    arr = np.asarray(to_numpy(value), dtype=float).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr[0]):
        return None
    return float(arr[0])


def _extract_xy(value: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """Extrahiert (x, y) aus Tuple/Liste oder (2, N)-/ (N, 2)-Array."""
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



def _plot_calibration_group(
    results: dict[str, Any],
    probabilities: Any,
    y_test: Any,
    num_bins: int,
) -> None:
    """Plot reliability diagram (ECE) and classwise ECE bar chart in alphabetical order."""
    has_ece = "ece" in results
    has_classwise = "classwise_ece" in results and results["classwise_ece"] is not None

    if not has_ece and not has_classwise:
        return

    probs_arr = np.asarray(to_numpy(probabilities), dtype=float) if probabilities is not None else None
    y_arr = np.asarray(to_numpy(y_test), dtype=float).reshape(-1) if y_test is not None else None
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
        if metric == "ece" and can_plot_reliability:
            confidence = probs_arr.max(axis=1)
            predicted_classes = probs_arr.argmax(axis=1)
            correct = predicted_classes == y_arr

            bins = np.linspace(0.0, 1.0, num_bins + 1)
            bin_ids = np.minimum((confidence * num_bins).astype(int), num_bins - 1)

            mean_confidence: list[float] = []
            mean_accuracy: list[float] = []
            for i in range(num_bins):
                mask = bin_ids == i
                if np.any(mask):
                    mean_confidence.append(float(confidence[mask].mean()))
                    mean_accuracy.append(float(correct[mask].mean()))

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

            ax1.plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
            ax1.plot(mean_confidence, mean_accuracy, "o-", label="Model Calibration")
            if len(mean_confidence) > 0:
                conf_arr = np.asarray(mean_confidence)
                acc_arr = np.asarray(mean_accuracy)
                ax1.fill_between(
                    conf_arr,
                    acc_arr,
                    conf_arr,
                    color="tab:red",
                    alpha=0.15,
                    label="Calibration Gap",
                )
            ax1.set_xlabel("Mean Confidence")
            ax1.set_ylabel("Accuracy")
            title = "Reliability Diagram"
            if ece_val is not None:
                title += f" (ECE {ece_val:.3f})"
            ax1.set_title(title)
            ax1.legend()
            ax1.grid(alpha=0.3)

            ax2.hist(confidence[correct], bins=bins, alpha=0.6, label="correct")
            ax2.hist(confidence[~correct], bins=bins, alpha=0.6, label="wrong")
            ax2.set_xlabel("Confidence")
            ax2.set_ylabel("Number of data points")
            ax2.set_title("Correct vs. wrong predictions")
            ax2.legend()
            ax2.grid(alpha=0.3)

            fig.tight_layout()
            plt.show()

        elif metric == "classwise_ece" and has_classwise:
            raw_cw = results["classwise_ece"]
            if isinstance(raw_cw, dict):
                labels = [str(k) for k in raw_cw.keys()]
                vals = np.asarray(
                    [_to_float_or_none(v) if _to_float_or_none(v) is not None else np.nan for v in raw_cw.values()],
                    dtype=float,
                )
            else:
                vals = np.asarray(to_numpy(raw_cw), dtype=float).reshape(-1)
                labels = [f"Class {i}" for i in range(vals.size)]

            if vals.size > 0:
                order = np.argsort(np.nan_to_num(vals, nan=-np.inf))
                sorted_labels = [labels[i] for i in order]
                sorted_vals = vals[order]

                fig, ax = plt.subplots(figsize=(7, max(3.5, 0.4 * len(sorted_labels) + 1.5)))
                y_pos = np.arange(len(sorted_labels))
                ax.barh(y_pos, sorted_vals, alpha=0.85)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(sorted_labels)
                ax.set_xlabel("Classwise ECE")
                ax.set_title("Classwise ECE")
                ax.grid(axis="x", alpha=0.3)
                if ece_val is not None:
                    ax.axvline(ece_val, linestyle="--", color="tab:red", label=f"ECE ({ece_val:.3f})")
                    ax.legend()
                fig.tight_layout()
                plt.show()


def _plot_curve_group(results: dict[str, Any]) -> None:
    """Gruppe 1: roc_curve, roc_auc_score, precision_recall_curve, average_precision_score, auc."""
    roc_xy = _extract_xy(results.get("roc_curve"))
    pr_xy = _extract_xy(results.get("precision_recall_curve"))
    roc_auc = _to_float_or_none(results.get("roc_auc_score"))
    ap_score = _to_float_or_none(results.get("average_precision_score"))
    generic_auc = _to_float_or_none(results.get("auc"))

    if roc_xy is None and pr_xy is None and roc_auc is None and ap_score is None and generic_auc is None:
        return

    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(11, 4.2))

    if roc_xy is not None:
        fpr, tpr = roc_xy
        score = roc_auc if roc_auc is not None else generic_auc
        lbl = f"ROC (AUC={score:.3f})" if score is not None else "ROC"
        ax_roc.plot(fpr, tpr, linewidth=2.0, label=lbl)
        ax_roc.plot([0, 1], [0, 1], "--", color="gray", label="Random")
        ax_roc.set_xlim(0.0, 1.0)
        ax_roc.set_ylim(0.0, 1.02)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title("ROC Curve")
        ax_roc.legend(loc="lower right")
        ax_roc.grid(alpha=0.3)
    else:
        ax_roc.axis("off")
        ax_roc.set_title("ROC Curve (no curve data)")

    if pr_xy is not None:
        p_vals, r_vals = pr_xy
        score = ap_score if ap_score is not None else generic_auc
        lbl = f"PR (AP={score:.3f})" if score is not None else "PR"
        ax_pr.plot(r_vals, p_vals, linewidth=2.0, label=lbl)
        ax_pr.set_xlim(0.0, 1.0)
        ax_pr.set_ylim(0.0, 1.02)
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title("Precision-Recall Curve")
        ax_pr.legend(loc="lower left")
        ax_pr.grid(alpha=0.3)
    else:
        ax_pr.axis("off")
        ax_pr.set_title("Precision-Recall Curve (no curve data)")

    # Falls nur skalare AUC/AP-Werte ohne Kurvenpunkte vorliegen, als Übersicht ergänzen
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
        ax_pr.axis("on")
        ax_pr.bar(list(scalar_items.keys()), list(scalar_items.values()), alpha=0.85)
        ax_pr.set_ylim(0.0, 1.05)
        ax_pr.set_title("AUC / AP Summary")
        ax_pr.grid(axis="y", alpha=0.3)
        ax_roc.set_title("")

    fig.tight_layout()
    plt.show()


def _plot_set_interval_group(results: dict[str, Any]) -> None:
    """Gruppe 3: coverage, average_interval_width, convex_hull_coverage, efficiency."""
    keys = ["coverage", "convex_hull_coverage", "average_interval_width", "efficiency"]
    present = {k: _to_float_or_none(results.get(k)) for k in keys}
    present = {k: v for k, v in present.items() if v is not None}

    if not present:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax_rates, ax_size = axes

    rate_keys = _sort_alphabetically([k for k in ["coverage", "convex_hull_coverage"] if k in present])
    size_keys = _sort_alphabetically([k for k in ["average_interval_width", "efficiency"] if k in present])

    if rate_keys:
        ax_rates.bar(rate_keys, [present[k] for k in rate_keys], alpha=0.85)
        ax_rates.set_ylim(0.0, 1.05)
        ax_rates.set_ylabel("Score / Coverage")
        ax_rates.set_title("Coverage Metrics")
        ax_rates.grid(axis="y", alpha=0.3)
    else:
        ax_rates.axis("off")

    if size_keys:
        ax_size.bar(size_keys, [present[k] for k in size_keys], color="tab:teal", alpha=0.85)
        ax_size.set_ylabel("Value")
        ax_size.set_title("Width & Efficiency")
        ax_size.grid(axis="y", alpha=0.3)
    else:
        ax_size.axis("off")

    fig.tight_layout()
    plt.show()


def _plot_comparison_group(
    results: dict[str, Any],
    probabilities: Any,
    y_test: Any,
) -> None:
    """Gruppe 4: accuracy, false_positive_rate, false_negative_rate (+ Confusion Matrix)."""
    comp_keys = ["accuracy", "false_positive_rate", "false_negative_rate"]
    present = {k: _to_float_or_none(results.get(k)) for k in comp_keys}
    present = _sort_alphabetically({k: v for k, v in present.items() if v is not None})

    probs_arr = np.asarray(to_numpy(probabilities), dtype=float) if probabilities is not None else None
    y_arr = np.asarray(to_numpy(y_test), dtype=int).reshape(-1) if y_test is not None else None

    can_plot_cm = (
        probs_arr is not None
        and probs_arr.ndim == 2
        and probs_arr.shape[1] > 1
        and y_arr is not None
        and y_arr.shape[0] == probs_arr.shape[0]
    )

    if not present and not can_plot_cm:
        return

    fig, (ax_bar, ax_cm) = plt.subplots(1, 2, figsize=(11, 4.2))

    if present:
        ax_bar.bar(list(present.keys()), list(present.values()), alpha=0.85)
        ax_bar.set_ylim(0.0, 1.05)
        ax_bar.set_ylabel("Rate / Score")
        ax_bar.set_title("Classification & Error Rates")
        ax_bar.grid(axis="y", alpha=0.3)
    else:
        ax_bar.axis("off")

    if can_plot_cm:
        preds = probs_arr.argmax(axis=1)
        num_classes = probs_arr.shape[1]
        cm = np.zeros((num_classes, num_classes), dtype=int)
        for t, p in zip(y_arr, preds):
            if 0 <= t < num_classes and 0 <= p < num_classes:
                cm[t, p] += 1

        im = ax_cm.imshow(cm, cmap="Blues", aspect="auto")
        fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
        ticks = np.arange(num_classes)
        ax_cm.set_xticks(ticks)
        ax_cm.set_yticks(ticks)
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("True")
        ax_cm.set_title("Confusion Matrix")
        thresh = cm.max() * 0.55 if cm.size > 0 else 0.5
        for i in range(num_classes):
            for j in range(num_classes):
                ax_cm.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8,
                )
    else:
        ax_cm.axis("off")

    fig.tight_layout()
    plt.show()


def plot_results_figure(
    results,
    probabilities,
    y_test,
    num_bins=15,
):
    """Plot supported metric visualizations across all four metric groups."""
    results = _sort_alphabetically(results)
    for _, plot_fn in _sort_alphabetically([
        ("calibration", lambda: _plot_calibration_group(results, probabilities, y_test, num_bins)),
        ("comparison", lambda: _plot_comparison_group(results, probabilities, y_test)),
        ("curve", lambda: _plot_curve_group(results)),
        ("set_interval", lambda: _plot_set_interval_group(results)),
    ]):
        plot_fn()


def plot_safely(results, prediction, y_test, num_bins):
    """A plotting error must not discard the results."""
    try:
        # The plots use the short name "ece".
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
        )
    except Exception as exc:
        plt.close("all")
        warnings.warn(f"Plotting failed: {type(exc).__name__}: {exc}")