"""Tests for the plotting safety boundary."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest

from probly_diagnose.examples import DiagnoseResult, plotting


def test_plot_safely_warns_instead_of_losing_metric_results(monkeypatch):
    result = DiagnoseResult({"accuracy": 1.0}, representation_type="CategoricalDistribution")
    created = []

    def broken_plot(_result, config=None):
        del config
        created.append(plt.figure())
        msg = "simulated plotting problem"
        raise ValueError(msg)

    monkeypatch.setattr(plotting, "plot_results_figure", broken_plot)

    with pytest.warns(UserWarning, match="Plotting failed: ValueError: simulated plotting problem"):
        plotting.plot_safely(result)

    assert result.metrics == {"accuracy": 1.0}
    assert not plt.fignum_exists(created[0].number)
