"""Paired training experiments for classification uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, Self

import numpy as np

from probly.quantification import AleatoricUncertainty, EpistemicUncertainty, decompose
from probly.representer import Representer

from .utils import run_representer, to_numpy

if TYPE_CHECKING:
    from collections.abc import Callable


class _Batch(Protocol):
    """Batch supporting row selection by an integer array."""

    @property
    def ndim(self) -> int: ...

    def __len__(self) -> int: ...

    def __getitem__(self, indices: np.ndarray, /) -> Self: ...


@dataclass(frozen=True)
class UncertaintyChange:
    """Compare two means using an absolute tolerance in the measure's units."""

    before: float
    after: float
    expected: Literal["decrease", "increase"]
    atol: float

    def __str__(self) -> str:
        """Show the means, signed difference, and expected direction."""
        return (
            f"{self.before:.6g} -> {self.after:.6g} (delta {self.delta:+.6g}, expected {self.expected}) [{self.status}]"
        )

    @property
    def delta(self) -> float:
        """Return the signed change from the first condition to the second."""
        return self.after - self.before

    @property
    def status(self) -> Literal["expected", "opposite", "inconclusive"]:
        """Describe the observed direction without claiming statistical significance."""
        if abs(self.delta) <= self.atol:
            return "inconclusive"
        if (self.delta > 0) == (self.expected == "increase"):
            return "expected"
        return "opposite"


@dataclass(frozen=True)
class PlausibilityResult:
    """Report the actual intervention sizes and the two paired comparisons."""

    training_size: UncertaintyChange
    label_noise: UncertaintyChange
    subset_size: int
    train_size: int
    flipped_labels: int
    seed: int

    def __str__(self) -> str:
        """Summarize both checks in the order of the interventions."""
        return (
            f"Epistemic ({self.subset_size} -> {self.train_size} examples) {self.training_size}\n"
            f"Aleatoric (0 -> {self.flipped_labels} flipped labels) {self.label_noise}"
        )


def _training_variants(
    labels: np.ndarray, subset_fraction: float, noise_rate: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return row indices for the subset and label indices for the noisy fit."""
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        msg = "Training labels must be a one-dimensional array of integer class IDs."
        raise ValueError(msg)
    classes, first, codes = np.unique(labels, return_index=True, return_inverse=True)
    if len(classes) < 2:
        msg = "At least two training classes are required."
        raise ValueError(msg)
    if not 0 < subset_fraction < 1:
        msg = "subset_fraction must be between 0 and 1, exclusive."
        raise ValueError(msg)
    # Above this rate a wrong class becomes more likely than the original class.
    if not 0 < noise_rate <= (len(classes) - 1) / len(classes):
        msg = "noise_rate must be positive and at most (K - 1) / K for K classes."
        raise ValueError(msg)
    n_flips = int(len(labels) * noise_rate)
    if n_flips == 0:
        msg = "noise_rate is too small to change a label. Increase it or supply more training data."
        raise ValueError(msg)

    subset_rng, noise_rng = np.random.default_rng(seed).spawn(2)
    selected = []
    for code in range(len(classes)):
        indices = np.flatnonzero(codes == code)
        count = max(1, int(len(indices) * subset_fraction))
        selected.append(subset_rng.choice(indices, size=count, replace=False))
    subset = np.sort(np.concatenate(selected))
    if len(subset) == len(labels):
        msg = "Cannot reduce the training set while retaining every class."
        raise ValueError(msg)

    # A nonzero cyclic shift samples uniformly from all *other* observed classes.
    positions = noise_rng.choice(len(labels), size=n_flips, replace=False)
    offsets = noise_rng.integers(1, len(classes), size=n_flips)
    # Gather labels by index to preserve the original dtype, device, and backend.
    label_indices = np.arange(len(labels))
    label_indices[positions] = first[(codes[positions] + offsets) % len(classes)]
    if len(np.unique(labels[label_indices])) != len(classes):
        msg = "Label noise removed a class. Use more training data or less noise."
        raise ValueError(msg)
    return subset, label_indices


def _mean(values: object, size: int, component: str) -> float:
    scores = to_numpy(values)
    if scores.shape != (size,) or scores.dtype.kind not in "iuf" or not np.isfinite(scores).all():
        msg = f"Expected one finite {component} score per test input (shape ({size},)), got {scores.shape}."
        raise ValueError(msg)
    return float(scores.mean(dtype=np.float64))


def _measure(model: Representer, x_test: _Batch) -> tuple[float, float]:
    if not isinstance(model, Representer):
        msg = "fit must return a fitted probly Representer."
        raise TypeError(msg)
    representation = run_representer(model, x_test[np.arange(len(x_test))])
    try:
        parts = decompose(representation)
        epistemic = parts[EpistemicUncertainty]
        aleatoric = parts[AleatoricUncertainty]
    except (NotImplementedError, KeyError) as exc:
        msg = f"{type(representation).__name__} must support separate epistemic and aleatoric uncertainty."
        raise ValueError(msg) from exc
    return _mean(epistemic, len(x_test), "epistemic"), _mean(aleatoric, len(x_test), "aleatoric")


def check_plausibility[X: _Batch, Y: _Batch](
    fit: Callable[[X, Y, int], Representer],
    train_data: tuple[X, Y],
    x_test: X,
    *,
    subset_fraction: float = 0.5,
    noise_rate: float = 0.2,
    seed: int = 0,
    atol: float = 1e-8,
) -> PlausibilityResult:
    """Check how mean uncertainty responds to more data and to label noise.

    Args:
        fit: Called as `fit(x_train, y_train, seed)` for each condition. Train a
            fresh model with the same settings and return its probly Representer.
        train_data: Training inputs and one integer class ID per example, as
            NumPy arrays or PyTorch tensors.
        x_test: Fixed, held-out inputs. No test labels are needed.
        subset_fraction: Fraction to keep per class, rounded down with a minimum of one.
        noise_rate: Fraction of labels to flip, rounded down to a whole count.
            Must change at least one label and be at most (K - 1) / K for K classes.
        seed: Seed for the two local draws and each call to fit.
        atol: Changes up to this magnitude are inconclusive.

    Returns:
        Epistemic change from subset to full data and aleatoric change from
        clean to corrupted labels. Both comparisons reuse the full clean fit.

    Raises:
        ValueError: If the experiment is invalid or a component is missing or malformed.
        TypeError: If fit does not return a Representer.
    """
    x_train, y_train = train_data
    if x_train.ndim == 0 or y_train.ndim == 0 or len(x_train) != len(y_train):
        msg = "Training inputs and labels must have the same number of samples."
        raise ValueError(msg)
    if x_test.ndim == 0 or len(x_test) == 0:
        msg = "Provide at least one held-out test input."
        raise ValueError(msg)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        msg = "seed must be a nonnegative integer."
        raise ValueError(msg)
    if not np.isfinite(atol) or atol < 0:
        msg = "atol must be finite and nonnegative."
        raise ValueError(msg)
    full = np.arange(len(y_train))
    subset, label_indices = _training_variants(to_numpy(y_train), subset_fraction, noise_rate, seed)

    # Evaluate the shared reference first so incompatible methods stop after one fit.
    full_epistemic, clean_aleatoric = _measure(fit(x_train[full], y_train[full], seed), x_test)
    subset_epistemic, _ = _measure(fit(x_train[subset], y_train[subset], seed), x_test)
    _, noisy_aleatoric = _measure(fit(x_train[full], y_train[label_indices], seed), x_test)
    return PlausibilityResult(
        training_size=UncertaintyChange(subset_epistemic, full_epistemic, "decrease", atol),
        label_noise=UncertaintyChange(clean_aleatoric, noisy_aleatoric, "increase", atol),
        subset_size=len(subset),
        train_size=len(y_train),
        flipped_labels=int(np.count_nonzero(label_indices != full)),
        seed=seed,
    )
