import warnings

import matplotlib.pyplot as plt
import numpy as np

from .metrics import resolve_metric_name
from .utils import to_numpy
from typing import Any


def _plot_calibration(
    confidence: np.ndarray,
    correct: np.ndarray,
    label: str,
    score: float,
    num_bins: int = 15,
    hist_labels: tuple[str, str] = ("correct", "wrong"),
) -> None:
    """Plot a reliability diagram alongside a confidence histogram."""
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    bin_ids = np.minimum((confidence * num_bins).astype(int), num_bins - 1)

    valid_masks = [m for i in range(num_bins) if np.any(m := (bin_ids == i))]
    mean_confidence = [confidence[m].mean() for m in valid_masks]
    mean_accuracy = [correct[m].mean() for m in valid_masks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
    ax1.plot(mean_confidence, mean_accuracy, "o-", label="Model Calibration")
    ax1.set_xlabel("Mean Confidence")
    ax1.set_ylabel("Accuracy")
    ax1.set_title(f"Reliability Diagram ({label} {score:.3f})")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.hist(confidence[correct], bins=bins, alpha=0.6, label=hist_labels[0])
    ax2.hist(confidence[~correct], bins=bins, alpha=0.6, label=hist_labels[1])
    ax2.set_xlabel("Confidence")
    ax2.set_ylabel("Number of data points")
    ax2.set_title("Correct vs. wrong predictions")
    ax2.legend()

    plt.tight_layout()
    plt.show()


def plot_results_figure(
    results: dict[str, Any],
    probabilities: Any,
    y_test: Any,
    num_bins: int = 15,
) -> None:
    """Plot supported metric visualizations grouped and sorted alphabetically."""
    plot_groups = {
        "calibration": ("ece", "classwise_ece"),
    }

    calibration_metrics = sorted(
        m for m in plot_groups["calibration"] if m in results
    )
    if not calibration_metrics:
        return

    probs = to_numpy(probabilities)
    targets = to_numpy(y_test).reshape(-1)

    for metric in calibration_metrics:
        score = float(to_numpy(results[metric]).item())
        if metric == "ece":
            _plot_calibration(
                confidence=probs.max(axis=1),
                correct=(probs.argmax(axis=1) == targets),
                label="ECE",
                score=score,
                num_bins=num_bins,
            )
        elif metric == "classwise_ece":
            one_hot_targets = targets[:, None] == np.arange(probs.shape[1])
            _plot_calibration(
                confidence=probs.ravel(),
                correct=one_hot_targets.ravel(),
                label="Classwise ECE",
                score=score,
                num_bins=num_bins,
                hist_labels=("true class", "other classes"),
            )



def plot_safely(results, prediction, y_test, num_bins):
    """A plotting error must not discard the results."""
    try:
        # The plots use the short name "ece".
        plot_results = {
            "ece" if resolve_metric_name(n) == "expected_calibration_error" else n: v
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