"""Tests for the plotting safety boundary."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest

from probly_diagnose.examples.plotting import plot_safely
from probly_diagnose.examples.diagnose import DiagnoseResult


def test_plot_safely_warns_instead_of_losing_metric_results(monkeypatch):
    import probly_diagnose.examples.plotting as plotting_module

    plt.close("all") #start without plots left over from other tests

    def broken_plot(*args, **kwargs):
        plt.figure() #simulate a partially created plot
        raise RuntimeError("simulated plotting problem")

    monkeypatch.setattr(plotting_module, "plot_results_figure", broken_plot)

    result = DiagnoseResult({"accuracy": 1.0}, 
                            representation_type="classification", 
                            num_bins=5, 
                             y_true=[0, 1],
                            )

    with pytest.warns(UserWarning, match="Plotting failed: RuntimeError"):
        plot_safely(result) #s={"accuracy": 1.0},prediction=None,y_test=[0, 1], num_bins=5,

    # plot_safely closes partially-created figures after a plotting failure.
    assert plt.get_fignums() == []
