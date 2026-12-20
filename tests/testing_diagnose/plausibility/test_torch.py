"""CPU checks for tensor inputs and gradient handling."""

from __future__ import annotations

import pytest

from probly_diagnose.examples import check_plausibility

torch = pytest.importorskip("torch")


def test_training_receives_tensors_and_only_inference_disables_gradients(dirichlet_representer):
    labels = torch.arange(20) % 2
    inputs = labels[:, None].float()
    test = torch.tensor([[0.0], [1.0]])

    def fit(x, y, _seed):
        assert torch.is_grad_enabled()
        assert x.dtype == inputs.dtype
        assert y.dtype == labels.dtype
        counts = torch.bincount(2 * x[:, 0].long() + y, minlength=4).reshape(2, 2) + 1.0

        def predict(held_out):
            assert not torch.is_grad_enabled()
            torch.testing.assert_close(held_out, test)
            return counts[held_out[:, 0].long()]

        return dirichlet_representer(predict)

    result = check_plausibility(fit, (inputs, labels), test)
    assert result.training_size.status == result.label_noise.status == "expected"
    assert torch.is_grad_enabled()
