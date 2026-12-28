from contextlib import nullcontext
from typing import Any

import numpy as np
from probly.representation import Representation
from probly.representer import Representer


type Dataset = tuple[Any, Any]

def backend_name(value):
    """Return the recognized backend module name, or None if unknown."""
    root = type(value).__module__.split(".")[0]
    return root if root in {"torch", "numpy", "jax", "jaxlib"} else None

def to_numpy(value):
    """Convert to NumPy, only for plots and checks, not for metrics."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if str(value.dtype) == "torch.bfloat16":
            value = value.float()
    return np.asarray(value)

def no_grad():
    """Return a torch no-grad context, or a no-op context if unavailable."""
    try:
        import torch
    except ImportError:
        return nullcontext()
    return torch.no_grad()

def set_seed(seed):
    """Seed the global random generators of NumPy and torch."""
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)

def run_representer[R: Representation](
    representer: Representer[..., ..., Any, R], X_test: object
) -> R:
    """Generate a representation with torch gradients disabled when available."""
    with no_grad():
        return representer.represent(X_test)
