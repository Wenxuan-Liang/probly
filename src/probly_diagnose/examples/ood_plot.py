"""Visual comparison of OOD scores on a shared test split."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from probly.metrics import precision_recall_curve, roc_curve
from probly.plot import PlotConfig, plot_histogram, plot_pr_curve, plot_roc_curve

from .utils import to_numpy

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .ood import OODResult


def plot_ood(result: OODResult, *, bins: int = 25, config: PlotConfig | None = None) -> Figure:
    """Compare the score distributions and overlay the ROC and precision-recall curves.

    Args:
        result: Comparison produced by check_ood or check_ood_holdout.
        bins: Number of shared ID and OOD bins within each histogram.
        config: Optional probly plot settings.

    Returns:
        A figure ready to save or display. OOD is the positive class.
    """
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        msg = "bins must be a positive integer."
        raise ValueError(msg)
    cfg = config or PlotConfig()
    labels = np.concatenate((np.zeros(result.n_id), np.ones(result.n_ood)))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=cfg.dpi, layout="constrained")
    heading = f"OOD detection   |   {result.n_id} ID inputs   |   {result.n_ood} OOD inputs"
    if result.holdout:
        excluded = ", ".join(map(str, result.holdout.held_out_classes))
        if len(excluded) > 30:
            excluded = f"{len(result.holdout.held_out_classes)} classes"
        heading += f"   |   Held out {excluded}"
    fig.suptitle(heading, fontweight="bold")
    roc, pr = axes[1]
    for col, scores in enumerate((result.method, result.baseline)):
        role = "Method" if col == 0 else "Baseline"
        title = f"{role}   /   {scores.name.replace('_', ' ')}"
        plot_histogram(scores.id_scores, scores.ood_scores, ax=axes[0, col], bins=bins, title=title, config=cfg)
        axes[0, col].legend(loc="best", fontsize=9)
        values = np.concatenate((scores.id_scores, scores.ood_scores))
        fpr, tpr, _ = roc_curve(labels, values)
        precision, recall, _ = precision_recall_curve(labels, values)
        auroc, aupr = scores.metrics["auroc"], scores.metrics["aupr"]
        if col == 0:
            plot_roc_curve(to_numpy(fpr), to_numpy(tpr), auroc, ax=roc, config=cfg)
            plot_pr_curve(to_numpy(recall), to_numpy(precision), aupr, ax=pr, config=cfg)
            # Recall decreases along the curve. Hold the precision of the
            # higher-recall endpoint across each interval, as in average precision.
            for line in pr.lines:
                line.set_drawstyle("steps-post")
        else:
            roc.plot(fpr, tpr, color=cfg.color(3), linewidth=cfg.line_width, label=f"Baseline AUROC = {auroc:.3f}")
            pr.step(
                recall,
                precision,
                where="post",
                color=cfg.color(3),
                linewidth=cfg.line_width,
                label=f"Baseline AUPR = {aupr:.3f}",
            )
        roc.scatter(
            scores.metrics["fpr@95%"],
            1 - scores.metrics["fnr@95%"],
            s=45,
            color=cfg.color(0 if col == 0 else 3),
            edgecolors="white",
            zorder=4,
        )
    roc.set_title("ROC curve with points at 95% target TPR")
    pr.axhline(labels.mean(), color=cfg.color_neutral, linestyle="--", label=f"OOD fraction = {labels.mean():.3f}")
    for ax, loc in ((roc, "lower right"), (pr, "lower left")):
        handles, names = ax.get_legend_handles_labels()
        names[0] = f"Method {names[0]}"
        ax.legend(handles, names, loc=loc, fontsize=9)
    return fig
