"""PyTorch fitting, inference and detection on CPU."""

from __future__ import annotations

import numpy as np
import pytest

from probly_diagnose.examples import check_ood, check_ood_holdout

torch = pytest.importorskip("torch")


def test_torch_holdout_preserves_tensors_and_disables_grad_only_during_inference(dirichlet_representer):
    def fit(x, y, _seed):
        assert torch.is_grad_enabled()
        assert torch.is_tensor(x)
        assert torch.is_tensor(y)
        assert not torch.any(y == 2)

        def predict(inputs):
            assert not torch.is_grad_enabled()
            return torch.where(inputs == 2, 1.0, 100.0).expand(-1, 2)

        return dirichlet_representer(predict)

    labels = torch.arange(24) % 3
    inputs = labels[:, None].float()
    result = check_ood_holdout(fit, (inputs, labels), (inputs.clone(), labels.clone()), held_out_classes=[2])
    assert torch.is_grad_enabled()
    assert result.method.metrics["auroc"] == 1.0
    np.testing.assert_array_equal(result.baseline.ood_scores, np.full(8, 0.5))


def test_incompatible_backends_and_devices_are_rejected(representer):
    with pytest.raises(ValueError, match="backend"):
        check_ood(representer, np.zeros((2, 1)), torch.zeros((2, 1)))
    with pytest.raises(ValueError, match="device"):
        check_ood(representer, torch.ones((2, 1)), torch.ones((2, 1), device="meta"))
