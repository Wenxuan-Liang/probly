"""OOD score selection, numerical checks and integration with diagnosis."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from probly.representation.conformal_set import NumpyOneHotConformalSet
from probly.representation.distribution import (
    NumpyCategoricalDistributionSample,
    NumpyProbabilityCategoricalDistribution,
    create_categorical_distribution,
)
from probly.representer import DummyRepresenter
from probly_diagnose.examples import check_ood, diagnose, plot_ood


@pytest.fixture
def classifier():
    return DummyRepresenter(create_categorical_distribution)


def test_documented_six_scores_and_comparison(classifier):
    def first_probability(prediction):
        return prediction.probabilities[:, 0]

    values = np.array([0.05, 0.10, 0.20, 0.70, 0.60, 0.90])
    x = np.column_stack((values, 1 - values))
    result = check_ood(classifier, x[:4], x[4:], score=first_probability)
    assert result.n_id == 4
    assert result.n_ood == 2
    assert result.holdout is None
    assert "training history unverified" in str(result)
    assert result.method.name == "first_probability"
    assert result.method.metrics == pytest.approx({"auroc": 0.875, "aupr": 5 / 6, "fpr@95%": 0.25, "fnr@95%": 0})
    np.testing.assert_allclose(result.method.id_scores, values[:4])
    np.testing.assert_allclose(result.baseline.ood_scores, [0.4, 0.1])
    assert result.delta["auroc"] == pytest.approx(0.875 - result.baseline.metrics["auroc"])
    assert result.better == {"auroc": "method", "aupr": "method", "fpr@95%": "method", "fnr@95%": "tie"}


def test_ensemble_disagreement_compared_to_maximum_after_averaging():
    def predict(x):
        return NumpyCategoricalDistributionSample(NumpyProbabilityCategoricalDistribution(x), sample_axis=1)

    known = np.array([[[0.9, 0.1], [0.9, 0.1]], [[0.5, 0.5], [0.5, 0.5]]])
    unknown = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    result = check_ood(DummyRepresenter(predict), known, unknown)
    assert result.method.name == "mutual_information"
    np.testing.assert_allclose(result.method.id_scores, [0, 0], atol=1e-14)
    np.testing.assert_allclose(result.method.ood_scores, [np.log(2)])
    np.testing.assert_allclose(result.baseline.id_scores, [0.1, 0.5])
    np.testing.assert_allclose(result.baseline.ood_scores, [0.5])
    assert result.method.metrics["auroc"] == 1
    assert result.baseline.metrics["auroc"] == 0.75


def test_dirichlet_concentration_affects_mi_but_not_mean_confidence(dirichlet_representer):
    model = dirichlet_representer(lambda x: x)
    known = np.full((3, 2), 100.0)
    unknown = np.ones((2, 2))
    result = check_ood(model, known, unknown)
    assert result.method.name == "mutual_information"
    assert result.method.metrics["auroc"] == 1
    assert result.baseline.metrics["auroc"] == 0.5
    assert result.baseline.metrics["aupr"] == pytest.approx(2 / 5)
    assert "constant" in str(result)
    assert result.better["fpr@95%"] == "method"
    entropy = check_ood(model, known, unknown, score="predictive_entropy")
    np.testing.assert_allclose(entropy.method.ood_scores, np.log(2))
    assert entropy.method.warning is not None


def test_tied_unequal_groups_against_independent_reference(classifier):
    rng = np.random.default_rng(42)
    probs = rng.integers(1, 10, (83, 3)).astype(float)
    result = check_ood(classifier, probs[:50], probs[50:])
    assert result.method.name == "predictive_entropy"
    labels = np.arange(len(probs)) >= 50
    for detector in (result.method, result.baseline):
        scores = np.concatenate((detector.id_scores, detector.ood_scores))
        fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
        idx = np.flatnonzero(tpr >= 0.95)[0]
        assert detector.metrics == pytest.approx(
            {
                "auroc": roc_auc_score(labels, scores),
                "aupr": average_precision_score(labels, scores),
                "fpr@95%": fpr[idx],
                "fnr@95%": 1.0 - tpr[idx],
            }
        )


def test_reversed_scores_are_flagged_without_flipping_predictions(classifier):
    def confidence(prediction):
        return prediction.probabilities.max(axis=-1)

    result = check_ood(classifier, np.array([[0.9, 0.1]]), np.array([[0.5, 0.5]]), score=confidence)
    assert result.method.metrics["auroc"] == 0
    assert result.baseline.metrics["auroc"] == 1
    assert result.better["fpr@95%"] == "baseline"
    assert "direction" in str(result)


def test_diagnose_preserves_id_metrics_and_predicts_once_per_group(capsys, monkeypatch):
    calls, figures = [], []

    def predict(x):
        calls.append(x)
        return create_categorical_distribution(x)

    monkeypatch.setattr(plt, "show", lambda: figures.append(plt.gcf()))
    known = np.array([[0.1, 0.9], [0.8, 0.2]])
    unknown = np.array([[0.5, 0.5]])
    try:
        # Both familiar inputs are misclassified and remain ID.
        result = diagnose(DummyRepresenter(predict), (known, np.array([0, 1])), metrics=["accuracy"], x_ood=unknown)
        assert len(calls) == 2
        assert calls[0] is known
        assert calls[1] is unknown
        assert result.metrics == {"accuracy": 0.0}
        assert result.ood is not None
        assert result.ood.method.metrics["auroc"] == 1.0
        assert "OOD detection" in capsys.readouterr().out
        assert len(figures) == 2
        assert len(figures[-1].axes) == 4
    finally:
        for figure in figures:
            plt.close(figure)


def test_diagnose_ood_is_opt_in(classifier, probabilities, labels):
    result = diagnose(classifier, (probabilities, labels), metrics=["accuracy"], plot=False, table=False)
    assert result.ood is None
    assert "OOD detection" not in str(result)
    with pytest.raises(ValueError, match="x_ood"):
        diagnose(classifier, (probabilities, labels), ood_score="predictive_entropy")


def test_figure_contains_both_detectors_and_prevalence(classifier, probabilities):
    result = check_ood(classifier, probabilities, np.array([[0.5, 0.5]]))
    fig = plot_ood(result, bins=5)
    try:
        assert len(fig.axes) == 4
        for hist in fig.axes[:2]:
            assert len(hist.patches) == 10
        assert "Baseline AUROC = 1.000" in fig.axes[2].get_legend_handles_labels()[1]
        assert len(fig.axes[2].collections) == 2
        assert "OOD fraction = 0.200" in fig.axes[3].get_legend_handles_labels()[1]
        fig.canvas.draw()
    finally:
        plt.close(fig)
    with pytest.raises(ValueError, match="bins"):
        plot_ood(result, bins=0)


@pytest.mark.parametrize("bad", [0.5, [1.0], [1.0, np.nan], [np.inf, 1.0], [[0.1], [0.2]], ["a", "b"], [True, False]])
def test_rejects_malformed_method_scores(classifier, probabilities, bad):
    with pytest.raises(ValueError, match="one finite real score per input"):
        check_ood(classifier, probabilities[:2], probabilities[2:], score=lambda _: bad)


@pytest.mark.parametrize(
    ("bad", "message"),
    [(np.zeros((0, 2)), "nonempty"), (np.ones((2, 3)), "feature shape"), (np.ones((3, 2), dtype=int), "dtype")],
)
def test_incompatible_inputs_fail_before_prediction(probabilities, bad, message):
    def fail(_):
        pytest.fail("unexpected prediction")

    with pytest.raises(ValueError, match=message):
        check_ood(DummyRepresenter(fail), probabilities, bad)


def test_mutual_information_requires_second_order_predictions(classifier, probabilities):
    with pytest.raises(TypeError, match="mutual_information"):
        check_ood(classifier, probabilities, probabilities, score="mutual_information")


def test_unsupported_representation(probabilities):
    model = DummyRepresenter(lambda x: NumpyOneHotConformalSet.from_array(x > 0.5))
    with pytest.raises(TypeError, match="categorical"):
        check_ood(model, probabilities, probabilities)


def test_prediction_length_and_class_count_are_checked(representer, probabilities):
    with pytest.raises(ValueError, match="shape"):
        check_ood(representer, probabilities, probabilities[:1])

    def predict(x):
        return create_categorical_distribution(np.ones((len(x), len(x))))

    with pytest.raises(ValueError, match="same classes"):
        check_ood(DummyRepresenter(predict), probabilities[:2], probabilities)


def test_invalid_probabilities_do_not_reach_evaluation(classifier, probabilities):
    with pytest.raises(ValueError, match="finite"):
        check_ood(classifier, probabilities, np.array([[np.nan, 0.5]]))


def test_weighted_ensemble_uses_entropy_of_the_weighted_mean():
    def predict(x):
        return NumpyCategoricalDistributionSample(
            NumpyProbabilityCategoricalDistribution(x), sample_axis=1, weights=np.array([0.75, 0.25])
        )

    x = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    model = DummyRepresenter(predict)
    result = check_ood(model, x, x)
    assert result.method.name == "predictive_entropy"
    np.testing.assert_allclose(result.baseline.id_scores, [0.25])
    np.testing.assert_allclose(result.method.id_scores, [-0.75 * np.log(0.75) - 0.25 * np.log(0.25)])
    with pytest.raises(ValueError, match="weighted"):
        check_ood(model, x, x, score="mutual_information")
