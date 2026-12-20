"""Tests for diagnostic plots and plotting error handling."""

from __future__ import annotations

from matplotlib.container import BarContainer
import matplotlib.pyplot as plt
import numpy as np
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


def test_confidence_histogram_uses_shared_bins_and_includes_one() -> None:
    result = DiagnoseResult(
        {},
        representation_type="CategoricalDistribution",
        probabilities=np.array([[0.7, 0.3], [0.25, 0.75], [1.0, 0.0]]),
        y_true=np.array([0, 0, 0]),
        num_bins=4,
    )
    fig, ax = plt.subplots()
    try:
        plotting.plot_confidence_histogram(result, ax=ax)
        correct, wrong = ax.containers
        assert isinstance(correct, BarContainer)
        assert isinstance(wrong, BarContainer)
        for group in (correct, wrong):
            assert [bar.get_x() for bar in group.patches] == pytest.approx([0.0, 0.25, 0.5, 0.75])
        assert [bar.get_height() for bar in correct.patches] == [0, 0, 1, 1]
        assert [bar.get_height() for bar in wrong.patches] == [0, 0, 0, 1]
    finally:
        plt.close(fig)
