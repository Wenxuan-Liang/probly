from contextlib import nullcontext
import numpy as np

def backend_name(value):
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

def run_representer(representer, X_test):
    try:
        with no_grad():
            return representer.represent(X_test)
    except Exception as exc:
        raise RuntimeError(
            f"{type(representer).__name__}.represent failed for input of type "
            f"{type(X_test).__name__}: {type(exc).__name__}: {exc}"
        ) from exc
