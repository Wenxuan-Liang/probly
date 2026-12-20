"""Class holdouts use training labels only for filtering and test labels only for grouping."""

from __future__ import annotations

import numpy as np
import pytest

from probly_diagnose.examples import check_ood_holdout
from probly_diagnose.examples.ood_mnist import run_mnist


@pytest.fixture
def batches():
    train = np.arange(60)
    test = np.arange(60, 90)
    return (train[:, None], train % 3), (test[:, None], test % 3)


def test_seeded_draws_exclude_classes_before_fitting_and_are_independent(batches, dirichlet_representer):
    train, test = batches
    seen = []

    def fit(x, y, seed):
        assert seed == 23
        np.testing.assert_array_equal(x[:, 0] % 3, y)
        assert set(y) == {0, 2}
        assert np.all(x < 60)
        seen.append(x.copy())

        def predict(inputs):
            assert np.all(inputs >= 60)
            seen.append(inputs.copy())
            concentration = np.where(inputs % 3 == 1, 1.0, 100.0)
            return np.repeat(concentration, 2, axis=1)

        return dirichlet_representer(predict)

    def run(n_train):
        return check_ood_holdout(fit, train, test, held_out_classes=[1], n_train=n_train, n_id=8, n_ood=6, seed=23)

    result = run(20)
    assert result.n_id == 8
    assert result.n_ood == 6
    assert result.method.metrics["auroc"] == 1.0
    assert result.holdout is not None
    assert result.holdout.held_out_classes == (1,)
    assert result.holdout.n_train == 20
    assert result.holdout.train_pool == 40
    assert "seed 23" in str(result)
    assert len(seen) == 3
    assert all(len(np.unique(group)) == len(group) for group in seen)
    assert np.all(seen[1] % 3 != 1)
    assert np.all(seen[2] % 3 == 1)
    run(20)
    run(30)
    for first, repeated in zip(seen[:3], seen[3:6], strict=True):
        np.testing.assert_array_equal(first, repeated)
    np.testing.assert_array_equal(seen[1], seen[7])
    np.testing.assert_array_equal(seen[2], seen[8])


def test_defaults_keep_all_available_rows_and_original_label_ids(batches, dirichlet_representer):
    def fit(x, y, _seed):
        assert len(x) == 40
        assert set(y) == {0, 2}
        return dirichlet_representer(lambda z: np.ones((len(z), 2)))

    result = check_ood_holdout(fit, *batches, held_out_classes=[1])
    assert result.n_id == 20
    assert result.n_ood == 10


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"held_out_classes": []}, "distinct integer"),
        ({"held_out_classes": [1, 1]}, "distinct integer"),
        ({"held_out_classes": [1.5]}, "distinct integer"),
        ({"held_out_classes": [7]}, "occur in the test"),
        ({"held_out_classes": [0, 1]}, "two training classes"),
        ({"seed": -2}, "seed"),
        ({"n_train": 1}, "dropped"),
        ({"n_train": 41}, "n_train"),
        ({"n_id": 0}, "n_id"),
        ({"n_ood": 11}, "n_ood"),
    ],
)
def test_invalid_split_fails_before_fit(batches, kwargs, message):
    def fail(_x, _y, _seed):
        pytest.fail("unexpected training")

    held = kwargs.get("held_out_classes", [1])
    with pytest.raises(ValueError, match=message):
        check_ood_holdout(
            fail,
            *batches,
            held_out_classes=held,
            seed=kwargs.get("seed", 0),
            n_train=kwargs.get("n_train"),
            n_id=kwargs.get("n_id"),
            n_ood=kwargs.get("n_ood"),
        )


def test_mismatched_labels_and_unseen_id_classes_fail_before_fit(batches):
    train, test = batches

    def fail(_x, _y, _seed):
        pytest.fail("unexpected training")

    with pytest.raises(ValueError, match="separate"):
        check_ood_holdout(fail, train, train, held_out_classes=[1])
    with pytest.raises(ValueError, match="integer"):
        check_ood_holdout(fail, train, (test[0], test[1][:-1]), held_out_classes=[1])
    with pytest.raises(ValueError, match="ID test labels"):
        check_ood_holdout(fail, train, (test[0], np.where(test[1] == 0, 5, test[1])), held_out_classes=[1])


def test_offline_mnist_example_accepts_a_small_local_archive(tmp_path):
    rng = np.random.default_rng(42)
    path = tmp_path / "mnist.npz"
    np.savez(
        path,
        x_train=rng.random((100, 4, 4)),
        y_train=np.arange(100) % 10,
        x_test=rng.random((60, 4, 4)),
        y_test=np.arange(60) % 10,
    )
    report = run_mnist(path, n_train=80, per_group=12)
    assert report.holdout is not None
    assert report.holdout.held_out_classes == (8, 9)
    assert report.n_id == report.n_ood == 12
    assert report.method.name == "mutual_information"
