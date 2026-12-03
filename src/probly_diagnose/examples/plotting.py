import warnings

import matplotlib.pyplot as plt
import numpy as np

from .metrics import resolve_metric_name
from .utils import to_numpy

def plot_results_figure(
    results,
    probabilities,
    y_test,
    num_bins=15,
):
    """Plot supported metric visualizations."""

    if "ece" in results:

        probabilities = to_numpy(probabilities)
        y_test = to_numpy(y_test).reshape(-1)

        confidence = probabilities.max(axis=1)

        predicted_classes = probabilities.argmax(axis=1)

        correct = (predicted_classes == y_test)

        bins = np.linspace(0, 1, num_bins + 1)

        bin_ids = np.minimum((confidence * num_bins).astype(int), num_bins - 1)

        mean_confidence = []
        mean_accuracy = []

        for i in range(num_bins):

            mask = bin_ids == i

            if np.any(mask):

                mean_confidence.append(
                    confidence[mask].mean()
                )

                mean_accuracy.append(
                    correct[mask].mean()
                )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

        ax1.plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
        ax1.plot(mean_confidence, mean_accuracy, "o-", label="Model Calibration")
        ax1.set_xlabel("Mean Confidence")
        ax1.set_ylabel("Accuracy")
        ax1.set_title(f"Reliability Diagram (ECE {to_numpy(results['ece']).item():.3f})")
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2.hist(confidence[correct], bins=bins, alpha=0.6, label="correct")
        ax2.hist(confidence[~correct], bins=bins, alpha=0.6, label="wrong")
        ax2.set_xlabel("Confidence")
        ax2.set_ylabel("Number of data points")
        ax2.set_title("Correct vs. wrong predictions")
        ax2.legend()

        plt.tight_layout()
        plt.show()


def plot_safely(results, categorical, y_test, num_bins):
    """A plotting error must not discard the results."""
    try:
        # The plots use the short name "ece".
        plot_results = {
            "ece" if resolve_metric_name(n) == "expected_calibration_error" else n: v
            for n, v in results.items()
        }
        if categorical is None:
            plot_results.pop("ece", None)

        plot_results_figure(
            plot_results,
            None if categorical is None else categorical.probabilities,
            y_test,
            num_bins,
        )
    except Exception as exc:
        plt.close("all")
        warnings.warn(f"Plotting failed: {type(exc).__name__}: {exc}")       