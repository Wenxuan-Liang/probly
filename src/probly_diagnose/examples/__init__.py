from .diagnose import DiagnoseResult, diagnose
from .metrics import (
    DEFAULT_METRICS,
    METRIC_ALIASES,
    METRIC_REGISTRY,
    build_metric_context,
    get_available_metrics,
    resolve_metric_name,
)

from .plotting import (
    format_results_table,
    plot_confidence_histogram,
    plot_confusion_matrix,
    plot_pr,
    plot_reliability,
    plot_roc,
)

__all__ = [
    "DEFAULT_METRICS",
    "METRIC_ALIASES",
    "METRIC_REGISTRY",
    "DiagnoseResult",
    "build_metric_context",
    "diagnose",
    "format_results_table",
    "get_available_metrics",
    "plot_confidence_histogram",
    "plot_confusion_matrix",
    "plot_pr",
    "plot_reliability",
    "plot_roc",
    "resolve_metric_name",
]