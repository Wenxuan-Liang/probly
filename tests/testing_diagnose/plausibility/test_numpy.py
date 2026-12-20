"""Small controlled experiments using probly's real uncertainty decomposition."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from probly_diagnose.examples import UncertaintyChange, check_plausibility


@pytest.fixture
def train_data():
    # The first column identifies the class. The second identifies the row.
    labels = np.repeat([0, 1], 10)
    return np.column_stack((labels, np.arange(len(labels)))), labels


@pytest.fixture
def fit_counts(dirichlet_representer):
    """Fit a categorical model with a uniform Dirichlet prior per input group."""

    def fit(x, y, _seed):
        counts = np.ones((2, 2))
        np.add.at(counts, (x[:, 0], y), 1)
        return dirichlet_representer(lambda inputs: counts[inputs[:, 0]])

    return fit


def test_more_observations_and_corrupted_labels_change_the_expected_components(train_data, fit_counts):
    test = np.array([[0, 20], [1, 21]])
    result = check_plausibility(fit_counts, train_data, test)

    assert (result.subset_size, result.train_size, result.flipped_labels) == (10, 20, 4)
    assert result.training_size.status == result.label_noise.status == "expected"
    assert result.training_size.delta < 0 < result.label_noise.delta
    report = str(result)
    assert "Epistemic (10 -> 20 examples)" in report
    assert "Aleatoric (0 -> 4 flipped labels)" in report
    assert report.count("[expected]") == 2
    # The clean posteriors are Dirichlet(11, 1) and its mirror. In nats their
    # conditional entropy is H_12 - (11 H_11 + H_1) / 12, where H_n is harmonic.
    harmonic_11 = sum(1 / k for k in range(1, 12))
    aleatoric = harmonic_11 + 1 / 12 - (11 * harmonic_11 + 1) / 12
    probabilities = np.array([11, 1]) / 12
    total = -np.sum(probabilities * np.log(probabilities))
    assert result.label_noise.before == pytest.approx(aleatoric)
    assert result.training_size.after == pytest.approx(total - aleatoric)


def test_paired_fits_preserve_inputs_and_change_only_the_intended_factor(train_data, dirichlet_representer):
    x, y = train_data
    # Noncontiguous IDs catch implementations that draw integers from [0, K).
    y = np.where(y, 9, 3).astype(np.uint8)
    original_x, original_y = x.copy(), y.copy()
    test = np.array([[0, 20], [1, 21]])
    calls = []

    def fit(inputs, labels, seed):
        calls.append((inputs.copy(), labels.copy(), seed))
        inputs[:] = 0
        labels[:] = 0

        def predict(held_out):
            np.testing.assert_array_equal(held_out, [[0, 20], [1, 21]])
            held_out[:] = 0
            return np.ones((2, 2))

        return dirichlet_representer(predict)

    result = check_plausibility(fit, (x, y), test, noise_rate=0.25, seed=13)
    assert result.training_size.status == result.label_noise.status == "inconclusive"
    assert result.flipped_labels == 5
    assert [call[2] for call in calls] == [13] * 3
    (full, clean, _), (small, targets, _), (same, noisy, _) = calls
    np.testing.assert_array_equal(full, original_x)
    np.testing.assert_array_equal(clean, original_y)
    np.testing.assert_array_equal(small, full[small[:, 1]])
    assert len(np.unique(small[:, 1])) == 10
    np.testing.assert_array_equal(targets, clean[small[:, 1]])
    np.testing.assert_array_equal(np.unique(targets, return_counts=True)[1], [5, 5])
    np.testing.assert_array_equal(same, full)
    assert np.count_nonzero(noisy != clean) == 5
    assert noisy.dtype == clean.dtype
    assert set(noisy) == {3, 9}
    np.testing.assert_array_equal(x, original_x)
    np.testing.assert_array_equal(y, original_y)
    np.testing.assert_array_equal(test, [[0, 20], [1, 21]])


def test_same_seed_reproduces_both_draws_and_noise_is_independent_of_subset_size(train_data, fit_counts):
    def run(fraction):
        fit = Mock(side_effect=fit_counts)
        check_plausibility(fit, train_data, np.array([[0, 20], [1, 21]]), seed=13, subset_fraction=fraction)
        _, subset, noisy = fit.call_args_list
        return subset.args[0], noisy.args[1]

    small, labels = run(0.5)
    repeat, repeated_labels = run(0.5)
    np.testing.assert_array_equal(repeat, small)
    np.testing.assert_array_equal(repeated_labels, labels)
    smaller, same_labels = run(0.3)
    assert len(smaller) < len(small)
    np.testing.assert_array_equal(same_labels, labels)


def test_reversed_trends_are_reported_and_means_use_every_input(train_data, dirichlet_representer):
    # A deliberately unhelpful method. Only the second test point changes.
    posteriors = iter(([1, 1], [8, 8], [12, 1]))

    def fit(_x, _y, _seed):
        alphas = np.array([[1, 1], next(posteriors)], dtype=float)
        return dirichlet_representer(lambda _: alphas)

    result = check_plausibility(fit, train_data, np.arange(2))
    assert result.training_size.status == result.label_noise.status == "opposite"
    assert result.training_size.delta > 0 > result.label_noise.delta
    assert result.label_noise.before == pytest.approx(0.5)
    assert result.label_noise.after == pytest.approx((0.5 + sum(1 / k for k in range(1, 13)) / 13) / 2)


@pytest.mark.parametrize("delta", [-0.125, 0, 0.125])
def test_changes_within_tolerance_are_inconclusive(delta):
    assert UncertaintyChange(1, 1 + delta, "increase", atol=0.125).status == "inconclusive"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"subset_fraction": 0}, "subset_fraction"),
        ({"subset_fraction": 1}, "subset_fraction"),
        ({"noise_rate": 0}, "noise_rate"),
        ({"noise_rate": 0.51}, "noise_rate"),
        ({"noise_rate": 0.01}, "too small"),
        ({"seed": -1}, "seed"),
        ({"atol": -1}, "atol"),
        ({"atol": np.nan}, "atol"),
    ],
)
def test_invalid_settings_fail_before_training(train_data, kwargs, message):
    with pytest.raises(ValueError, match=message):
        check_plausibility(Mock(side_effect=AssertionError), train_data, np.arange(2), **kwargs)


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        (np.ones((4, 1), dtype=int), "one-dimensional"),
        (np.arange(4, dtype=float), "integer"),
        (np.zeros(4, dtype=int), "two training classes"),
        (np.arange(4), "retaining every class"),
        (np.array([1, 1, 1, 0]), "removed a class"),
    ],
)
def test_invalid_training_labels_are_rejected(labels, message):
    with pytest.raises(ValueError, match=message):
        check_plausibility(
            Mock(side_effect=AssertionError), (np.arange(4), labels), np.arange(2), seed=1, noise_rate=0.25
        )


def test_empty_test_set_and_unpaired_training_data_are_rejected(train_data, fit_counts):
    x, y = train_data
    with pytest.raises(ValueError, match="held-out"):
        check_plausibility(fit_counts, train_data, np.array([]))
    with pytest.raises(ValueError, match="same number"):
        check_plausibility(fit_counts, (x[:-1], y), np.arange(2))


def test_plain_categorical_predictions_stop_after_one_fit(train_data, representer, dataset):
    calls = []

    def fit(_x, _y, seed):
        calls.append(seed)
        return representer

    with pytest.raises(ValueError, match="separate epistemic and aleatoric"):
        check_plausibility(fit, train_data, dataset[0])
    assert calls == [0]


def test_requires_a_probly_representer(train_data):
    with pytest.raises(TypeError, match="Representer"):
        check_plausibility(Mock(return_value=None), train_data, np.arange(2))


@pytest.mark.parametrize("alphas", [np.ones((3, 2)), np.ones((2, 1, 2)), np.full((2, 2), np.nan)])
def test_invalid_per_example_uncertainty_is_rejected(train_data, alphas, dirichlet_representer):
    def fit(_x, _y, _seed):
        return dirichlet_representer(lambda _: alphas)

    with pytest.raises(ValueError, match="one finite"):
        check_plausibility(fit, train_data, np.arange(2))
