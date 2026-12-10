import torch

from models.fourdvarnet import FourDVarNetSolver
from models.mmnet import L63Prior


class _Batch:
    def __init__(self, B=2, T=30, D=3):
        torch.manual_seed(0)
        self.states = torch.randn(B, T, D)
        mask = torch.zeros(B, T, dtype=torch.bool)
        mask[:, ::10] = True
        self.obs = torch.where(mask.unsqueeze(-1), self.states + 0.1 * torch.randn(B, T, D), torch.full((B, T, D), float("nan")))
        self.obs_mask = mask


def _model(mode, **kw):
    return FourDVarNetSolver(state_dim=3, hidden_channels=[4, 8], N_outer=3, dropout=0.0, update_input=mode,
                             unet_backbone="monai", monai_norm_num_groups=4, monai_num_res_blocks=1,
                             norm_mean=torch.tensor([0.0, 0.0, 23.0]), norm_std=torch.tensor([8.0, 9.0, 8.0]), **kw)


def test_phys_modes_forward_loss_and_backward():
    for mode in ("phys+mask+state", "physgrad+mask+state"):
        m = _model(mode)
        assert m.prior_unet is None and m.phys_prior is not None
        assert not any(p.requires_grad for p in m.phys_prior.parameters())
        m.train()
        batch = _Batch()
        out = m(batch)
        assert out.shape == batch.states.shape and torch.isfinite(out).all()
        loss = m.compute_loss(batch)
        loss.backward()
        grads = [p.grad for p in m.unet.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(float(g.abs().sum()) for g in grads) > 0


def test_phys_input_channels_match_definition():
    from models.fourdvarnet import _build_update_input, _phys_grad
    m = _model("phys+mask+state")
    x = torch.randn(2, 30, 3)
    batch = _Batch()
    y = torch.nan_to_num(batch.obs, nan=0.0)
    mask = batch.obs_mask.unsqueeze(-1).to(x.dtype).expand_as(x)
    inp = _build_update_input("phys+mask+state", x, y, mask, None, phys_prior=m.phys_prior)
    assert inp.shape == (2, 30, 12)
    assert torch.allclose(inp[..., 3:6], x - m.phys_prior(x))
    assert torch.allclose(inp[..., 6:9], x) and torch.allclose(inp[..., 9:], mask)
    g = _phys_grad(m.phys_prior, x)
    xr = x.clone().requires_grad_(True)
    (ref,) = torch.autograd.grad(0.5 * ((xr - m.phys_prior(xr)) ** 2).sum(), xr)
    assert torch.allclose(g, ref)


def test_phys_residual_is_zero_on_exact_rk4_trajectory():
    prior = L63Prior(3, 0.01, 10.0, 28.0, 8 / 3)
    s = torch.zeros(1, 20, 3)
    s[:, 0] = torch.tensor([1.0, 1.0, 20.0])
    for t in range(1, 20):
        s[:, t] = prior._rk4(s[:, t - 1])
    assert float((s - prior(s)).abs().max()) < 1e-5


def test_phys_modes_eval_is_deterministic_given_seed():
    m = _model("physgrad+mask+state", init_state_var=0.1)
    m.eval()
    batch = _Batch()
    torch.manual_seed(1)
    a = m(batch)
    torch.manual_seed(1)
    b = m(batch)
    assert torch.allclose(a, b)
