"""Run an offline MNIST class holdout with a small tree ensemble."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from probly.representer import representer

from .ood_holdout import check_ood_holdout
from .ood_plot import plot_ood

if TYPE_CHECKING:
    from probly.representer import Representer

    from .ood import OODResult


def _fit(x: np.ndarray, y: np.ndarray, seed: int) -> Representer:
    """Keep member probabilities for mutual information."""
    trees = [
        DecisionTreeClassifier(splitter="random", max_depth=10, min_samples_leaf=4, random_state=seed + i).fit(x, y)
        for i in range(16)
    ]
    return representer(trees)


def run_mnist(path: Path, *, seed: int = 42, n_train: int = 500, per_group: int = 250) -> OODResult:
    """Train on digits 0 through 7 and evaluate on separate MNIST test images.

    Args:
        path: Local MNIST archive with x_train, y_train, x_test and y_test arrays.
        seed: Seed for subsampling and tree fitting.
        n_train: Number of training images after excluding digits 8 and 9.
        per_group: Number of test images from each group.

    Returns:
        A comparison of mutual information and the confidence baseline.
    """
    with np.load(path, allow_pickle=False) as data:
        train, test = data["x_train"], data["x_test"]
        return check_ood_holdout(
            _fit,
            (train.reshape(len(train), -1), data["y_train"]),
            (test.reshape(len(test), -1), data["y_test"]),
            held_out_classes=(8, 9),
            n_train=n_train,
            n_id=per_group,
            n_ood=per_group,
            seed=seed,
        )


def main() -> None:
    """Print the report and optionally save a figure without opening a window."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local mnist.npz file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=500, help="Training size after filtering (default 500)")
    parser.add_argument("--per-group", type=int, default=250, help="Test size per group (default 250)")
    parser.add_argument("--plot", type=Path, help="Save a comparison figure, e.g. ood.png")
    args = parser.parse_args()
    result = run_mnist(args.archive, seed=args.seed, n_train=args.n_train, per_group=args.per_group)
    print(result)  # noqa: T201
    if args.plot:
        figure = plot_ood(result)
        figure.suptitle(
            f"MNIST   |   {args.n_train} training images   |   {args.per_group} ID   |   "
            f"{args.per_group} OOD (8 and 9)   |   Seed {args.seed}",
            fontweight="bold",
        )
        figure.savefig(args.plot, dpi=160)
        plt.close(figure)


if __name__ == "__main__":
    main()
