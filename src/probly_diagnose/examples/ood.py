"""Out-of-distribution detection on two batches of classification inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

from probly.decider import categorical_from_mean
from probly.evaluation.ood import evaluate_ood
from probly.quantification import entropy, mutual_information
from probly.representation.distribution import (
    CategoricalDistribution,
    CategoricalDistributionSample,
    DirichletDistribution,
)
from probly.representer import Representer

from .utils import backend_name, run_representer, to_numpy

if TYPE_CHECKING:
    from collections.abc import Callable

    from probly.representation import Representation


type OODScore = Literal["auto", "mutual_information", "predictive_entropy"] | Callable[[Representation], object]
_METRICS = ("auroc", "aupr", "fpr@95%", "fnr@95%")


@dataclass(frozen=True)
class OODScores:
    """One detection score, its two per-input vectors and its ranking metrics."""

    name: str
    id_scores: np.ndarray = field(repr=False)
    ood_scores: np.ndarray = field(repr=False)
    metrics: dict[str, float] = field(init=False)

    def __post_init__(self) -> None:
        """Evaluate both groups together with OOD as the positive class."""
        metrics = evaluate_ood(self.id_scores, self.ood_scores, metrics=list(_METRICS))
        object.__setattr__(self, "metrics", metrics)

    @property
    def warning(self) -> str | None:
        """Flag uninformative or possibly reversed scores without changing their direction."""
        if np.all(self.id_scores == self.id_scores[0]) and np.all(self.ood_scores == self.id_scores[0]):
            return f"{self.name} is constant across both groups."
        if self.metrics["auroc"] < 0.5:
            return f"{self.name} ranks below chance on this split. Check the score direction."
        return None


@dataclass(frozen=True)
class OODHoldout:
    """Record the class exclusion and the available pool sizes before sampling."""

    held_out_classes: tuple[int, ...]
    n_train: int
    train_pool: int
    id_pool: int
    ood_pool: int
    seed: int

    def __str__(self) -> str:
        """Describe the split passed to the training callback."""
        return (
            f"Excluded classes {self.held_out_classes} | training {self.n_train}/{self.train_pool} | "
            f"ID/OOD pools {self.id_pool}/{self.ood_pool}\n"
            f"Subsets drawn uniformly without replacement | seed {self.seed}"
        )


@dataclass(frozen=True)
class OODResult:
    """Comparison of an uncertainty score and a confidence baseline on the same inputs."""

    method: OODScores
    baseline: OODScores
    holdout: OODHoldout | None = None

    @property
    def n_id(self) -> int:
        """Return the number of familiar test inputs."""
        return len(self.method.id_scores)

    @property
    def n_ood(self) -> int:
        """Return the number of unfamiliar test inputs."""
        return len(self.method.ood_scores)

    @property
    def delta(self) -> dict[str, float]:
        """Return method minus baseline for each metric."""
        return {key: value - self.baseline.metrics[key] for key, value in self.method.metrics.items()}

    @property
    def better(self) -> dict[str, str]:
        """Identify the better score per metric on this split, allowing for numerical ties."""
        result = {}
        for key, delta in self.delta.items():
            improvement = delta if key in {"auroc", "aupr"} else -delta
            if abs(improvement) <= 1e-12:
                result[key] = "tie"
            else:
                result[key] = "method" if improvement > 0 else "baseline"
        return result

    def __str__(self) -> str:
        """Format the comparison, sampling context and any score warnings."""
        lines = [
            f"OOD detection | ID {self.n_id} | OOD {self.n_ood} | higher scores indicate OOD",
            str(self.holdout) if self.holdout else "Supplied groups | training history unverified",
            f"Method = {self.method.name} | Baseline = {self.baseline.name}",
            f"{'Metric':<10}{'Method':>10}{'Baseline':>11}{'Delta':>10}   Better on this split",
        ]
        delta, better = self.delta, self.better
        for key, value in self.method.metrics.items():
            lines.append(
                f"{key:<10}{value:>10.4f}{self.baseline.metrics[key]:>11.4f}{delta[key]:>+10.4f}   {better[key]}"
            )
        lines.extend(f"Warning - {warning}" for scores in (self.method, self.baseline) if (warning := scores.warning))
        return "\n".join(lines)


def _check_batches(first: object, second: object) -> tuple[int, int]:
    """Check observable input compatibility before fitting or predicting."""
    shapes = [tuple(getattr(batch, "shape", ())) for batch in (first, second)]
    if not all(shape and min(shape) > 0 for shape in shapes):
        msg = "Both input groups must be nonempty batches with a sample axis."
        raise ValueError(msg)
    if shapes[0][1:] != shapes[1][1:]:
        msg = "Input groups must have the same feature shape."
        raise ValueError(msg)
    if backend_name(first) is None or backend_name(first) != backend_name(second):
        msg = "Use the same NumPy, PyTorch or JAX backend for both input groups."
        raise ValueError(msg)
    for attr in ("dtype", "device"):
        if getattr(first, attr, None) != getattr(second, attr, None):
            msg = f"Input groups must have the same {attr}."
            raise ValueError(msg)
    return shapes[0][0], shapes[1][0]


def _vector(values: object, size: int, name: str) -> np.ndarray:
    """Reject broadcasting, per-class scores, NaNs, and nonnumeric predictions."""
    data = to_numpy(values)
    if data.shape != (size,) or data.dtype.kind not in "iuf" or not np.isfinite(data).all():
        msg = f"{name} must return one finite real score per input with shape ({size},). Got {data.shape}."
        raise ValueError(msg)
    return data.astype(np.float64)


def _scores(representation: Representation, size: int, score: OODScore) -> tuple[str, np.ndarray, np.ndarray, int]:
    """Extract both scores before asking the representer for another prediction."""
    second_order = isinstance(representation, (CategoricalDistributionSample, DirichletDistribution))
    if not second_order and not isinstance(representation, CategoricalDistribution):
        msg = "OOD detection requires categorical predictions, a categorical sample or a Dirichlet distribution."
        raise TypeError(msg)
    prediction = categorical_from_mean(representation)
    probabilities = to_numpy(prediction.probabilities)
    if probabilities.ndim != 2 or probabilities.shape[0] != size or probabilities.shape[1] < 2:
        msg = f"Expected mean probabilities of shape ({size}, classes) with at least two classes."
        raise ValueError(msg)
    if (
        probabilities.dtype.kind not in "iuf"
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    ):
        msg = "Mean probabilities must be finite, in [0, 1] and sum to one per input."
        raise ValueError(msg)

    baseline = 1.0 - probabilities.max(axis=1).astype(np.float64)
    # The registered sample MI implementations average members uniformly.
    # The predictive mean, including the baseline, honors sample weights.
    weighted = isinstance(representation, CategoricalDistributionSample) and representation.weights is not None
    if score == "auto":
        score = "mutual_information" if second_order and not weighted else "predictive_entropy"
    if callable(score):
        name = getattr(score, "__name__", type(score).__name__)
        values = score(representation)
    elif score == "predictive_entropy":
        name = score
        values = entropy(prediction)
    elif score == "mutual_information":
        if not isinstance(representation, (CategoricalDistributionSample, DirichletDistribution)):
            msg = "mutual_information requires a categorical sample or Dirichlet distribution."
            raise TypeError(msg)
        if weighted:
            msg = "For weighted samples use predictive_entropy or a weight-aware callable."
            raise ValueError(msg)
        name = score
        values = mutual_information(representation)
    else:
        msg = "Choose 'auto', 'mutual_information', 'predictive_entropy' or a callable OOD score."
        raise ValueError(msg)
    return name, _vector(values, size, name), baseline, probabilities.shape[1]


def _compare_ood(
    representer: Representer, id_prediction: Representation, n_id: int, x_ood: object, n_ood: int, score: OODScore
) -> OODResult:
    """Reuse an existing ID prediction, including when called by diagnose."""
    name, known, known_baseline, classes = _scores(id_prediction, n_id, score)
    ood_prediction = run_representer(representer, x_ood)
    if type(ood_prediction) is not type(id_prediction):
        msg = "ID and OOD predictions must use the same representation."
        raise ValueError(msg)
    other_name, unknown, unknown_baseline, other_classes = _scores(ood_prediction, n_ood, score)
    if classes != other_classes or name != other_name:
        msg = "ID and OOD predictions must use the same classes and score."
        raise ValueError(msg)
    return OODResult(
        OODScores(name, known, unknown),
        OODScores("1 - max(mean class probability)", known_baseline, unknown_baseline),
    )


def check_ood(representer: Representer, x_id: object, x_ood: object, *, score: OODScore = "auto") -> OODResult:
    """Compare OOD detection scores on two separately supplied groups.

    Args:
        representer: Fitted classifier returning a categorical prediction, a
            sample of categorical predictions or a Dirichlet distribution.
        x_id: In-distribution test inputs with samples along the first axis.
        x_ood: Unfamiliar inputs with the same preprocessing, backend and feature shape.
        score: Use mutual information for unweighted categorical samples and
            Dirichlet distributions, and predictive entropy otherwise by default.
            A callable receives each representation and must return one score
            per input. Larger scores indicate OOD.

    Returns:
        Scores, metrics and a comparison with the confidence baseline. Training
        history cannot be checked for a supplied classifier.
    """
    if not isinstance(representer, Representer):
        msg = "Provide a fitted probly Representer."
        raise TypeError(msg)
    n_id, n_ood = _check_batches(x_id, x_ood)
    return _compare_ood(representer, run_representer(representer, x_id), n_id, x_ood, n_ood, score)
