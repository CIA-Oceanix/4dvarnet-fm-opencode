import pytest
import torch

from models.fdvnet_v0 import FourDVarNetV0


class _Batch:
    def __init__(self, B=2, T=40, D=3, interval=10):
        self.states = torch.randn(B, T, D)
        self.obs = torch.full((B, T, D), float("nan"))
        self.obs[:, ::interval] = self.states[:, ::interval] + 0.1 * torch.randn(B, T // interval, D)
        self.batch_size = B


@pytest.mark.parametrize("use_mask", [False, True])
@pytest.mark.parametrize("share", [True, False])
def test_forward_shape_finite_and_trainable(use_mask, share):
    m = FourDVarNetV0(hidden_channels=(8, 16), n_iter=3, use_mask=use_mask, share_weights=share)
    out = m(_Batch())
    assert out.shape == (2, 40, 3) and torch.isfinite(out).all()
    m.compute_loss(_Batch()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


def test_zero_init_network_leaves_state_at_init():
    m = FourDVarNetV0(hidden_channels=(8, 16), n_iter=3, init="zeros")
    assert torch.allclose(m(_Batch()), torch.zeros(2, 40, 3), atol=1e-6)
