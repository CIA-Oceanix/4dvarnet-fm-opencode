import pytest
import torch

from models.fdvnet import GENN, FourDVarNet, TwoScalePhi


class _Batch:
    def __init__(self, B=2, T=41, D=3, interval=10):
        self.states = torch.randn(B, T, D)
        self.obs = torch.full((B, T, D), float("nan"))
        self.obs[:, ::interval] = self.states[:, ::interval] + 0.1 * torch.randn(B, T // interval + 1, D)
        self.batch_size = B


def _model(**kw):
    return FourDVarNet(n_iter=3, phi_channels=8, solver_channels=8, **kw)


def test_genn_ignores_central_tap_of_psi():
    torch.manual_seed(0)
    g = GENN(3, 8, 5)
    x = torch.randn(2, 3, 20)
    out = g(x)
    with torch.no_grad():
        g.psi.weight[..., 2] += 5.0
    assert torch.allclose(out, g(x))


@pytest.mark.parametrize("two_scale", [True, False])
def test_phi_preserves_shape_for_odd_length(two_scale):
    assert TwoScalePhi(3, 8, 5, 1, two_scale)(torch.randn(2, 3, 41)).shape == (2, 3, 41)


@pytest.mark.parametrize("loss_type", ["supervised", "unsupervised"])
@pytest.mark.parametrize("share", [True, False])
def test_trains_end_to_end_through_cost_gradient(loss_type, share):
    torch.manual_seed(0)
    m = _model(loss_type=loss_type, share_weights=share)
    assert m(_Batch()).shape == (2, 41, 3)
    m.train()
    m.compute_loss(_Batch()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.phi.parameters() if p.requires_grad)
    assert any(p.grad.abs().sum() > 0 for p in m.solvers.parameters())
    assert any(p.grad.abs().sum() > 0 for p in m.phi.parameters())


def test_eval_forward_is_detached_and_finite():
    m = _model().eval()
    out = m(_Batch())
    assert not out.requires_grad and torch.isfinite(out).all()


def test_cost_counts_only_observed_entries():
    m = _model()
    b = _Batch()
    y = torch.nan_to_num(b.obs, nan=0.0)
    mask = (~torch.isnan(b.obs)).float()
    x = torch.randn_like(y)
    x2 = x.clone()
    x2[:, 1:10] += 3.0
    prior_only = lambda z: m.cost(z, y, torch.zeros_like(mask))  # noqa: E731
    assert (m.cost(x, y, mask) - prior_only(x)).shape == (2,)
    d1 = m.cost(x, y, mask) - prior_only(x)
    d2 = m.cost(x2, y, mask) - prior_only(x2)
    assert torch.allclose(d1, d2, atol=1e-4)
