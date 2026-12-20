"""Reproducible OOD experiments with unseen classes."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from .ood import OODHoldout, OODResult, OODScore, _check_batches, check_ood
from .utils import to_numpy

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from probly.representer import Representer

    from .utils import Batch


def _labels(values: object, size: int) -> np.ndarray:
    labels = to_numpy(values)
    if labels.shape != (size,) or labels.dtype.kind not in "iu":
        msg = "Provide one integer class ID per input in a one-dimensional array."
        raise ValueError(msg)
    return labels


def _draw(pool: np.ndarray, count: int | None, rng: np.random.Generator, name: str) -> np.ndarray:
    """Preserve input order for complete groups and sample partial groups without replacement."""
    if count is None:
        count = len(pool)
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= len(pool):
        msg = f"{name} must select at least one and at most {len(pool)} inputs."
        raise ValueError(msg)
    return pool if count == len(pool) else rng.choice(pool, size=count, replace=False)


def check_ood_holdout[X: Batch, Y: Batch](
    fit: Callable[[X, Y, int], Representer],
    train_data: tuple[X, Y],
    test_data: tuple[X, Y],
    *,
    held_out_classes: Sequence[int],
    n_train: int | None = None,
    n_id: int | None = None,
    n_ood: int | None = None,
    seed: int = 0,
    score: OODScore = "auto",
) -> OODResult:
    """Exclude entire classes before fitting and evaluate them as OOD.

    Args:
        fit: Train a fresh classifier using only the supplied inputs, original
            labels and seed. Return a fitted probly Representer.
        train_data: Training inputs and integer labels, one per row.
        test_data: Disjoint test inputs and integer labels, with the same preprocessing.
        held_out_classes: Unique class IDs to exclude from training and use as OOD.
        n_train: Optional training size after exclusion. Keep every remaining class.
        n_id: Optional number of test rows from the training classes.
        n_ood: Optional number of test rows from the held-out classes.
        seed: Seed for independent draws without replacement and for fit.
        score: Same score convention as check_ood.

    Returns:
        Detection results including the split and sampling information.

    Raises:
        ValueError: If any group is empty, the requested sizes are invalid,
            or a required class is missing.
    """
    x_train, y_train = train_data
    x_test, y_test = test_data
    if x_train is x_test:
        msg = "Use separate training and test inputs."
        raise ValueError(msg)
    train_size, test_size = _check_batches(x_train, x_test)
    train = _labels(y_train, train_size)
    test = _labels(y_test, test_size)
    held = np.asarray(held_out_classes)
    if held.ndim != 1 or not held.size or held.dtype.kind not in "iu" or len(np.unique(held)) != len(held):
        msg = "held_out_classes must contain distinct integer class IDs."
        raise ValueError(msg)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        msg = "seed must be a nonnegative integer."
        raise ValueError(msg)
    if not np.isin(held, test).all():
        msg = "Every held-out class must occur in the test data."
        raise ValueError(msg)

    train_pool = np.flatnonzero(~np.isin(train, held))
    ood_mask = np.isin(test, held)
    id_pool, ood_pool = np.flatnonzero(~ood_mask), np.flatnonzero(ood_mask)
    classes = np.unique(train[train_pool])
    if len(classes) < 2 or not np.isin(test[id_pool], classes).all():
        msg = "Keep at least two training classes and ensure all ID test labels occur in training."
        raise ValueError(msg)

    train_rng, id_rng, ood_rng = np.random.default_rng(seed).spawn(3)
    training = _draw(train_pool, n_train, train_rng, "n_train")
    known = _draw(id_pool, n_id, id_rng, "n_id")
    unknown = _draw(ood_pool, n_ood, ood_rng, "n_ood")
    if not np.isin(classes, train[training]).all() or not np.isin(held, test[unknown]).all():
        msg = "Sampling dropped a training or held-out class. Increase n_train or n_ood."
        raise ValueError(msg)

    model = fit(x_train[training], y_train[training], seed)
    result = check_ood(model, x_test[known], x_test[unknown], score=score)
    split = OODHoldout(
        held_out_classes=tuple(int(c) for c in held),
        n_train=len(training),
        train_pool=len(train_pool),
        id_pool=len(id_pool),
        ood_pool=len(ood_pool),
        seed=seed,
    )
    return replace(result, holdout=split)
