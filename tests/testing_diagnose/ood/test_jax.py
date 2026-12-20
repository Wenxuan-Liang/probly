"""JAX predictions are evaluated using the same OOD convention."""

from __future__ import annotations

import numpy as np
import pytest

from probly_diagnose.examples import check_ood

jnp = pytest.importorskip("jax.numpy")


def test_jax_dirichlet_scores(dirichlet_representer):
    model = dirichlet_representer(lambda x: x)
    result = check_ood(model, jnp.full((3, 2), 100.0), jnp.ones((2, 2)))
    assert result.method.metrics["auroc"] == 1.0
    np.testing.assert_allclose(result.baseline.id_scores, 0.5)
