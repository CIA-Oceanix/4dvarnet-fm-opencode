import torch

from evaluation.ictm_sampler import flow_score, hutchinson_trace_term, ictm_sample


class _GaussianFlow(torch.nn.Module):
    def __init__(self, s=2.0, sigma_prior=0.5, state_dim=3):
        super().__init__()
        self.s, self.sigma_prior, self.state_dim = s, sigma_prior, state_dim

    def forward(self, x, batch, tau):
        t = tau.view(-1, 1, 1)
        var = t ** 2 * self.s ** 2 + (1 - t) ** 2 * self.sigma_prior ** 2
        return (t * self.s ** 2 - (1 - t) * self.sigma_prior ** 2) * x / var


class _Batch:
    def __init__(self, B=4, T=20, D=3, every=5, noise=0.1):
        self.truth = torch.randn(B, T, D) * 2.0
        self.obs_mask = torch.zeros(B, T, dtype=torch.bool)
        self.obs_mask[:, ::every] = True
        y = self.truth + noise * torch.randn_like(self.truth)
        self.obs = torch.where(self.obs_mask.unsqueeze(-1), y, torch.full_like(y, float("nan")))
        self.forcing = torch.zeros(B, T)
        self.params = torch.zeros(B, 4)


def test_flow_score_matches_gaussian_score():
    s, sp, t = 2.0, 0.5, 0.3
    model = _GaussianFlow(s, sp)
    x = torch.randn(5, 7, 3)
    v = model(x, None, torch.full((5,), t))
    var = t ** 2 * s ** 2 + (1 - t) ** 2 * sp ** 2
    assert torch.allclose(flow_score(x, v, t, sp), -x / var, atol=1e-5)


def test_hutchinson_trace_unbiased_for_linear_field():
    x = torch.randn(2, 6, 3, requires_grad=True)
    v = 0.7 * x
    est = torch.stack([hutchinson_trace_term(0.7 * x, x) for _ in range(1)])
    assert torch.allclose(est[0], torch.full((2,), 0.7 * 18), atol=1e-4)
    assert v.requires_grad


def test_ictm_fits_observations_better_than_prior_sample():
    torch.manual_seed(0)
    b = _Batch()
    model = _GaussianFlow()
    w = b.obs_mask.unsqueeze(-1)

    def err(x):
        return ((x - b.truth) ** 2 * w).sum().item()

    torch.manual_seed(1)
    x_ictm, n_fwd = ictm_sample(model, b, lam=100.0, lr=1e-2, n_steps=50, use_trace=False)
    torch.manual_seed(1)
    x_prior, _ = ictm_sample(model, b, lam=0.0, lr=1e-2, n_steps=50, use_trace=False)
    assert x_ictm.shape == b.truth.shape and torch.isfinite(x_ictm).all()
    assert err(x_ictm) < err(x_prior)
    assert n_fwd == 100


def test_ictm_members_shape_and_trace_path():
    b = _Batch(B=2, T=10)
    x, _ = ictm_sample(_GaussianFlow(), b, lam=10.0, n_steps=5, n_members=3, use_trace=True)
    assert x.shape == (2, 10, 3, 3) and torch.isfinite(x).all()
