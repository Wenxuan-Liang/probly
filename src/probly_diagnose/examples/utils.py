"""Shared backend conversion and prediction helpers for diagnostics."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, Protocol, Self

import numpy as np

from probly.representation import Representation

if TYPE_CHECKING:
    from probly.representer import Representer

type Dataset = tuple[Any, Any]


class Batch(Protocol):
    """Batch supporting row selection by an integer array."""

    @property
    def ndim(self) -> int:
        """Return the number of array dimensions."""
        ...

    def __len__(self) -> int:
        """Return the number of rows."""
        ...

    def __getitem__(self, indices: np.ndarray, /) -> Self:
        """Select rows without changing the backend."""
        ...


def backend_name(value: object) -> str | None:
    """Identify array backends without importing optional dependencies."""
    root = type(value).__module__.split(".")[0]
    return root if root in {"torch", "numpy", "jax", "jaxlib"} else None


def to_numpy(value: object) -> np.ndarray:
    """Materialize plots and checks on CPU, including the NumPy OOD evaluator."""
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach().cpu()
        if str(value.dtype) == "torch.bfloat16":
            value = value.float()
    return np.asarray(value)


def no_grad() -> AbstractContextManager:
    """Disable autograd for inference when PyTorch is installed."""
    try:
        import torch  # noqa: PLC0415 - optional backend
    except ImportError:
        return nullcontext()
    return torch.no_grad()


def set_seed(seed: int) -> None:
    """Seed the global random generators of NumPy and torch."""
    np.random.seed(seed)  # noqa: NPY002 - seed existing predictors using the global generator
    try:
        import torch  # noqa: PLC0415 - optional backend
    except ImportError:
        return
    torch.manual_seed(seed)


def run_representer[R: Representation](
    representer: Representer[..., ..., Any, R],
    X_test: object,  # noqa: N803 - existing public keyword
) -> R:
    """Run one batch through a fitted representer without training."""
    with no_grad():
        return representer.represent(X_test)
