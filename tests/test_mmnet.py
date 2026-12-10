import torch

from models.mmnet import MMNet


class _Batch:
    def __init__(self, B=2, T=40, D=3, interval=10):
        self.states = torch.randn(B, T, D)
        self.obs = torch.full((B, T, D), float("nan"))
        self.obs[:, ::interval] = self.states[:, ::interval] + 0.1 * torch.randn(B, T // interval, D)
        self.batch_size = B


def test_forward_shape_and_finite():
    model = MMNet(hidden_channels=8, n_iter=3)
    out = model(_Batch())
    assert out.shape == (2, 40, 3)
    assert torch.isfinite(out).all()


def test_eval_under_no_grad():
    model = MMNet(hidden_channels=8, n_iter=3).eval()
    with torch.no_grad():
        out = model(_Batch())
    assert out.shape == (2, 40, 3) and not out.requires_grad


def test_loss_reaches_prior():
    model = MMNet(hidden_channels=8, n_iter=3)
    model.compute_loss(_Batch()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.prior.parameters())


def test_unit_step_recovers_observations():
    model = MMNet(hidden_channels=8, n_iter=1, step=1.0, prior_weight=0.0, init_std=0.0)
    batch = _Batch()
    out = model(batch)
    observed = ~torch.isnan(batch.obs)
    assert torch.allclose(out[observed], batch.obs[observed], atol=1e-6)
    assert torch.all(out[~observed] == 0)


def test_overfit_decreases_loss():
    torch.manual_seed(0)
    model = MMNet(hidden_channels=16, n_iter=3)
    batch = _Batch()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = model.compute_loss(batch).item()
    for _ in range(40):
        opt.zero_grad()
        loss = model.compute_loss(batch)
        loss.backward()
        opt.step()
    assert loss.item() < first


import pytest

from models.mmnet import hessian_spectral_estimate


def _cost_and_grad(model, batch, x):
    mask = (~torch.isnan(batch.obs)).to(x.dtype)
    y = torch.nan_to_num(batch.obs, nan=0.0)
    cost = model._cost(x, y, mask)
    (g,) = torch.autograd.grad(cost, x, create_graph=True)
    return cost, g


def test_power_iteration_matches_explicit_hessian():
    torch.manual_seed(0)
    model = MMNet(hidden_channels=4, n_iter=1)
    batch = _Batch(B=1, T=10, interval=5)
    x = (0.5 * torch.randn(1, 10, 3)).requires_grad_(True)
    _, g = _cost_and_grad(model, batch, x)
    est = hessian_spectral_estimate(g, x, iters=60).item()
    mask = (~torch.isnan(batch.obs)).float()
    y = torch.nan_to_num(batch.obs, nan=0.0)
    H = torch.autograd.functional.hessian(lambda z: model._cost(z.view(1, 10, 3), y, mask), x.detach().flatten())
    assert est == pytest.approx(torch.linalg.eigvalsh(H).abs().max().item(), rel=2e-2)


def test_lstm_variants_start_as_fixed_step():
    batch = _Batch()
    outs = {}
    for curv in ("fixed", "lstm_const"):
        torch.manual_seed(1)
        m = MMNet(hidden_channels=8, n_iter=3, step=0.5, curvature=curv, p_max=5.0)
        torch.manual_seed(2)
        outs[curv] = m(batch)
    assert torch.allclose(outs["fixed"], outs["lstm_const"], atol=1e-6)


@pytest.mark.parametrize("curv", ["bound", "lstm_bound"])
def test_bounded_p_gives_monotone_descent_and_stays_in_interval(curv):
    torch.manual_seed(0)
    m = MMNet(hidden_channels=8, n_iter=6, step=1.0, curvature=curv, power_iters=20, kappa=1.2).eval()
    m.record_diag = True
    batch = _Batch(B=4)
    m(batch)
    trace = m.diag["trace"]
    costs = torch.stack([t["cost"] for t in trace])
    assert (costs[1:] <= costs[:-1] + 1e-5).float().mean() > 0.95
    for t in trace[:-1]:
        assert (t["bar"] >= m.p_min).all() and (t["bar"] <= m.p_cap).all()


def test_projection_respects_bounds():
    m = MMNet(hidden_channels=8, curvature="lstm_bound")
    for p in m.curv_net.parameters():
        torch.nn.init.normal_(p, std=2.0)
    x = torch.randn(2, 6, 3)
    g = torch.randn(2, 6, 3)
    bar = torch.full((2, 1, 1), 0.3)
    p, _ = m._majorant(x, g, None, bar)
    assert (p >= m.p_min - 1e-7).all() and (p <= 0.3 + 1e-7).all()


@pytest.mark.parametrize("curv", ["lstm_const", "lstm_bound"])
def test_curvature_net_receives_gradient(curv):
    torch.manual_seed(0)
    m = MMNet(hidden_channels=8, n_iter=3, curvature=curv, p_init=0.05)
    for head in (m.curv_net.head1, m.curv_net.head2):
        torch.nn.init.normal_(head.weight, std=0.1)
    m.compute_loss(_Batch()).backward()
    grads = [p.grad for p in m.curv_net.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_cosine_loss_trains_finite():
    torch.manual_seed(0)
    m = MMNet(hidden_channels=8, n_iter=3, curvature="lstm_bound", loss_type="cosine", step=1.0)
    loss = m.compute_loss(_Batch())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


def test_hvnorm_estimator_matches_spectral_radius_and_warm_start_reuses_direction():
    torch.manual_seed(0)
    model = MMNet(hidden_channels=4, n_iter=1, curvature="bound", bound_estimator="hvnorm", power_iters=40,
                  kappa=1.0, warm_start=True, p_cap=1e6, p_min=1e-9)
    batch = _Batch(B=1, T=10, interval=5)
    x = (0.5 * torch.randn(1, 10, 3)).requires_grad_(True)
    _, g = _cost_and_grad(model, batch, x)
    bar, v = model._upper_bound(g, x)
    mask = (~torch.isnan(batch.obs)).float()
    y = torch.nan_to_num(batch.obs, nan=0.0)
    H = torch.autograd.functional.hessian(lambda z: model._cost(z.view(1, 10, 3), y, mask), x.detach().flatten())
    assert 1.0 / bar.item() == pytest.approx(torch.linalg.eigvalsh(H).abs().max().item(), rel=2e-2)
    model.power_iters = 0
    bar2, _ = model._upper_bound(g, x, v)
    assert 1.0 / bar2.item() == pytest.approx(1.0 / bar.item(), rel=2e-2)


def test_differentiable_bound_sends_gradient_to_prior():
    grads = {}
    for flag in (False, True):
        torch.manual_seed(0)
        m = MMNet(hidden_channels=8, n_iter=3, step=1.0, curvature="bound", bound_estimator="hvnorm",
                  bound_grad=flag)
        torch.manual_seed(1)
        m.compute_loss(_Batch()).backward()
        grads[flag] = torch.cat([p.grad.flatten() for p in m.prior.parameters()])
        assert torch.isfinite(grads[flag]).all()
    assert not torch.allclose(grads[False], grads[True])


def test_gradient_loss_term_matches_state_mse_loss_convention():
    from training.losses import StateMSELoss
    torch.manual_seed(0)
    batch = _Batch()
    base = MMNet(hidden_channels=8, n_iter=2)
    with_grad = MMNet(hidden_channels=8, n_iter=2, grad_weight=0.1)
    with_grad.load_state_dict(base.state_dict())
    torch.manual_seed(1)
    l0 = base.compute_loss(batch)
    torch.manual_seed(1)
    l1 = with_grad.compute_loss(batch)
    torch.manual_seed(1)
    x_hat = with_grad(batch)
    expected_extra = 0.1 * (StateMSELoss(True, 1.0)(x_hat, batch.states) - torch.nn.functional.mse_loss(x_hat, batch.states))
    assert (l1 - l0).item() == pytest.approx(expected_extra.item(), rel=1e-4)


def test_cost_scale_one_doubles_cost_and_unit_newton_step_is_half():
    batch = _Batch()
    mask = (~torch.isnan(batch.obs)).float()
    y = torch.nan_to_num(batch.obs, nan=0.0)
    half = MMNet(hidden_channels=8)
    full = MMNet(hidden_channels=8, cost_scale=1.0)
    full.load_state_dict(half.state_dict())
    x = torch.randn(2, 40, 3)
    assert torch.allclose(full._cost_per_sample(x, y, mask), 2 * half._cost_per_sample(x, y, mask), atol=1e-4)
    model = MMNet(hidden_channels=8, n_iter=1, step=0.5, prior_weight=0.0, init_std=0.0, cost_scale=1.0)
    out = model(batch)
    observed = ~torch.isnan(batch.obs)
    assert torch.allclose(out[observed], batch.obs[observed], atol=1e-6)


def test_conv_operator_norm_bound_dominates_dense_operator():
    from models.mmnet import conv_operator_norm_bound
    torch.manual_seed(0)
    for d in (1, 2, 4):
        conv = torch.nn.Conv1d(3, 5, 3, padding=d, dilation=d)
        T = 40
        eye = torch.eye(T * 3).reshape(T * 3, 3, T)
        op = (conv(eye) - conv.bias.view(1, -1, 1)).flatten(1)
        assert conv_operator_norm_bound(conv) >= torch.linalg.matrix_norm(op, ord=2) - 1e-5


def test_analytic_hessian_bound_dominates_true_hessian_norm():
    torch.manual_seed(0)
    m = MMNet(hidden_channels=8, bound_estimator="analytic", curvature="bound")
    batch = _Batch()
    y = torch.nan_to_num(batch.obs, nan=0.0)
    mask = (~torch.isnan(batch.obs)).float()
    for scale in (0.1, 1.0, 3.0):
        x = (scale * torch.randn_like(y)).requires_grad_(True)
        (g,) = torch.autograd.grad(m._cost_per_sample(x, y, mask).sum(), x, create_graph=True)
        lam = hessian_spectral_estimate(g, x, 30)
        assert (m.analytic_hessian_bound(x.detach()) >= lam).all()


def test_analytic_bound_gives_monotone_cost_descent():
    torch.manual_seed(0)
    m = MMNet(hidden_channels=8, n_iter=15, step=1.0, curvature="bound", bound_estimator="analytic")
    m.record_diag = True
    m.eval()
    m(_Batch())
    costs = torch.stack([r["cost"] for r in m.diag["trace"]])
    assert (costs[1:] <= costs[:-1] + 1e-6).all()


def test_unet_const_starts_as_fixed_step():
    batch = _Batch()
    outs = {}
    for curv in ("fixed", "unet_const"):
        torch.manual_seed(1)
        m = MMNet(hidden_channels=8, n_iter=3, step=0.5, curvature=curv, p_max=5.0).eval()
        torch.manual_seed(2)
        outs[curv] = m(batch)
    assert torch.allclose(outs["fixed"], outs["unet_const"], atol=1e-5)


@pytest.mark.parametrize("curv", ["unet_const", "unet_bound"])
def test_unet_curvature_receives_gradient_and_respects_bar(curv):
    torch.manual_seed(0)
    m = MMNet(hidden_channels=8, n_iter=3, curvature=curv, p_init=0.05, unet_channels=(8, 16))
    m.compute_loss(_Batch()).backward()
    grads = [p.grad for p in m.curv_net.parameters()]
    assert all(g is None or torch.isfinite(g).all() for g in grads)
    assert any(g is not None and g.abs().sum() > 0 for g in grads)
    if curv == "unet_bound":
        p, _ = m._majorant(torch.randn(2, 8, 3), torch.randn(2, 8, 3), None, torch.full((2, 1, 1), 0.3))
        assert (p <= 0.3 + 1e-7).all() and (p >= m.p_min - 1e-7).all()


def _cost_trace(model, batch):
    model.record_diag = True
    model(batch)
    return [r["cost"] for r in model.diag["trace"]]


def test_backtracking_gives_monotone_cost_even_with_huge_step():
    torch.manual_seed(0)
    model = MMNet(hidden_channels=8, n_iter=6, curvature="unet_free", unet_channels=(8, 16), step=50.0,
                  p_init=1.0, backtrack=True).eval()
    trace = _cost_trace(model, _Batch())
    for a, b in zip(trace[:-1], trace[1:]):
        assert (b <= a + 1e-6).all()


def test_without_backtracking_huge_step_is_not_monotone():
    torch.manual_seed(0)
    model = MMNet(hidden_channels=8, n_iter=6, curvature="unet_free", unet_channels=(8, 16), step=50.0,
                  p_init=1.0, backtrack=False).eval()
    trace = _cost_trace(model, _Batch())
    assert any((b > a).any() for a, b in zip(trace[:-1], trace[1:])) or not torch.isfinite(trace[-1]).all()


def test_unet_free_is_positive_unclamped_and_trains():
    model = MMNet(hidden_channels=8, n_iter=3, curvature="unet_free", unet_channels=(8, 16), step=1.8,
                  p_init=0.3, backtrack=True)
    model.compute_loss(_Batch()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.curv_net.parameters())


def test_l63_prior_matches_dynamics_step():
    from models.lorenz63_dynamics import Lorenz63Dynamics
    from models.mmnet import L63Prior
    mean, std = torch.tensor([0.0, 0.0, 20.0]), torch.tensor([9.0, 11.0, 11.0])
    prior = L63Prior(dt=0.01, substeps=4, mean=mean, std=std)
    phys = torch.tensor([[[1.0, 2.0, 20.0]] * 3]) + torch.arange(3).view(1, 3, 1)
    x = (phys - mean) / std
    out = prior(x) * std + mean
    ref = phys[:, 0]
    dyn = Lorenz63Dynamics(dt=0.01 / 4, coupling_exponent=1.0, clip_range=None)
    for _ in range(4):
        ref = dyn.step(ref, torch.zeros(1))
    assert torch.allclose(out[:, 1], ref, atol=1e-2)
    fine = L63Prior(dt=0.01, substeps=64, mean=mean, std=std)(x) * std + mean
    assert torch.allclose(out, fine, atol=1e-5)
    assert torch.all(out[:, 0] == phys[:, 0])


def test_l63_prior_model_trains_through_curvature():
    model = MMNet(prior="l63", curvature="lstm_bound", n_iter=3, prior_weight=50.0, bound_estimator="hvnorm",
                  norm_mean=torch.zeros(3), norm_std=torch.ones(3))
    assert not any(isinstance(m, torch.nn.Conv1d) for m in model.prior.modules())
    assert not list(model.prior.parameters())
    batch = _Batch()
    out = model(batch)
    assert out.shape == (2, 40, 3) and torch.isfinite(out).all()
    model.compute_loss(batch).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.curv_net.parameters())


def test_l63_prior_learnable_params_get_gradient():
    model = MMNet(prior="l63", n_iter=2, learn_phys_params=True)
    model.compute_loss(_Batch()).backward()
    assert model.prior.params.grad is not None and torch.isfinite(model.prior.params.grad).all()


def test_l63_prior_analytic_bound_keeps_cost_monotone():
    model = MMNet(prior="l63", curvature="bound", bound_estimator="analytic", n_iter=6, prior_weight=50.0,
                  step=1.8, norm_mean=torch.tensor([0.0, 0.0, 20.0]), norm_std=torch.tensor([9.0, 11.0, 11.0]))
    model.record_diag = True
    model(_Batch())
    costs = [t["cost"] for t in model.diag["trace"]]
    assert all(torch.all(b <= a + 1e-4) for a, b in zip(costs[:-1], costs[1:]))


def test_unrolling_physgrad_prior_runs_and_trains():
    from models.unrolling import UnrollingNet
    model = UnrollingNet(hidden_channels=(8, 16), n_iter=2, prior="l63", norm_mean=torch.zeros(3), norm_std=torch.ones(3))
    batch = _Batch()
    out = model(batch)
    assert out.shape == (2, 40, 3) and torch.isfinite(out).all()
    model.compute_loss(batch).backward()
    assert all(p.grad is not None for p in model.nets[0].parameters())
    with torch.no_grad():
        assert model.eval()(batch).shape == (2, 40, 3)


def test_unrolling_phys_residual_input_runs_and_trains():
    from models.unrolling import UnrollingNet
    model = UnrollingNet(hidden_channels=(8, 16), n_iter=2, prior="l63", phys_input="residual",
                         norm_mean=torch.zeros(3), norm_std=torch.ones(3))
    batch = _Batch()
    out = model(batch)
    assert out.shape == (2, 40, 3) and torch.isfinite(out).all()
    model.compute_loss(batch).backward()
    assert all(p.grad is not None for p in model.nets[0].parameters())


def test_mmnet_phys_residual_curvature_input_runs_and_trains():
    model = MMNet(prior="l63", curvature="unet_free", n_iter=2, unet_channels=(8, 16), step=1.0,
                  phys_residual_input=True, norm_mean=torch.zeros(3), norm_std=torch.ones(3))
    batch = _Batch()
    out = model(batch)
    assert out.shape == (2, 40, 3) and torch.isfinite(out).all()
    model.compute_loss(batch).backward()
    assert all(p.grad is not None for p in model.curv_net.parameters())
