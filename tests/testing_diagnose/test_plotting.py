"""Tests for the plotting safety boundary."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest

from probly_diagnose.examples.plotting import plot_safely


def test_plot_safely_warns_instead_of_losing_metric_results(monkeypatch):
    import probly_diagnose.examples.plotting as plotting_module

    def broken_plot(*args, **kwargs):
        raise RuntimeError("simulated plotting problem")

    monkeypatch.setattr(plotting_module, "plot_results_figure", broken_plot)

    with pytest.warns(UserWarning, match="Plotting failed: RuntimeError"):
        plot_safely(
            results={"accuracy": 1.0},
            prediction=None,
            y_test=[0, 1],
            num_bins=5,
        )

    # plot_safely closes partially-created figures after a plotting failure.
    assert plt.get_fignums() == []
