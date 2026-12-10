import math
import torch
import torch.nn as nn
import torch.nn.functional as F

CURVATURES = ("fixed", "bound", "lstm_const", "lstm_bound", "unet_const", "unet_bound", "unet_free")
LOSSES = ("mse", "cosine")


class ConvPrior(nn.Module):
    def __init__(self, state_dim: int = 3, hidden_channels: int = 32, dilations=(1, 2, 4)):
        super().__init__()
        layers = []
        cin = state_dim
        for d in dilations:
            layers += [nn.Conv1d(cin, hidden_channels, 3, padding=d, dilation=d), nn.SiLU()]
            cin = hidden_channels
        for d in reversed(dilations[1:]):
            layers += [nn.Conv1d(cin, hidden_channels, 3, padding=d, dilation=d), nn.SiLU()]
        layers.append(nn.Conv1d(cin, state_dim, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.transpose(1, 2)).transpose(1, 2)


class L63Prior(nn.Module):
    def __init__(self, state_dim: int = 3, dt: float = 0.01, sigma: float = 10.0, rho: float = 28.0,
                 beta: float = 8 / 3, substeps: int = 1, learn_params: bool = False, mean=None, std=None):
        super().__init__()
        assert state_dim == 3
        self.dt = dt
        self.substeps = substeps
        params = torch.tensor([sigma, rho, beta], dtype=torch.float32)
        if learn_params:
            self.params = nn.Parameter(params)
        else:
            self.register_buffer("params", params)
        self.register_buffer("mean", torch.zeros(3) if mean is None else torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer("std", torch.ones(3) if std is None else torch.as_tensor(std, dtype=torch.float32).clone())

    def _flow(self, s: torch.Tensor) -> torch.Tensor:
        sigma, rho, beta = self.params
        X, Y, Z = s[..., 0], s[..., 1], s[..., 2]
        return torch.stack([sigma * (Y - X), X * (rho - Z) - Y, X * Y - beta * Z], dim=-1)

    def _rk4(self, s: torch.Tensor) -> torch.Tensor:
        h = self.dt / self.substeps
        for _ in range(self.substeps):
            k1 = self._flow(s)
            k2 = self._flow(s + 0.5 * h * k1)
            k3 = self._flow(s + 0.5 * h * k2)
            k4 = self._flow(s + h * k3)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phys = x[:, :-1] * self.std + self.mean
        nxt = (self._rk4(phys) - self.mean) / self.std
        return torch.cat([x[:, :1], nxt], dim=1)

    def lipschitz_constants(self, x: torch.Tensor):
        with torch.enable_grad():
            xd = x.detach().requires_grad_(True)
            nxt = self(xd)[:, 1:]
            rows = [torch.autograd.grad(nxt[..., i].sum(), xd, retain_graph=True)[0][:, :-1] for i in range(3)]
        jac = torch.stack(rows, dim=-2)
        lip = torch.linalg.matrix_norm(jac, ord=2).amax(dim=1)
        s = self.std
        lip_jac = self.dt * math.sqrt(2.0) * s.max() ** 2 / s.min() * 1.1
        return lip, lip_jac


class LSTMCurvature(nn.Module):
    def __init__(self, state_dim: int = 3, hidden: int = 32, p_init: float = 1.0):
        super().__init__()
        self.f1 = nn.LSTMCell(state_dim, hidden)
        self.head1 = nn.Linear(hidden, state_dim)
        self.f2 = nn.LSTMCell(2 * state_dim, hidden)
        self.head2 = nn.Linear(hidden, state_dim)
        for head in (self.head1, self.head2):
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, p_init ** 0.5)

    def forward(self, x: torch.Tensor, g: torch.Tensor, state):
        B, T, D = x.shape
        s1, s2 = state if state is not None else (None, None)
        s1 = self.f1(g.reshape(B * T, D), s1)
        feat = self.head1(s1[0])
        s2 = self.f2(torch.cat([x.reshape(B * T, D), feat], dim=-1), s2)
        return (feat * self.head2(s2[0])).reshape(B, T, D), (s1, s2)


class UNetCurvature(nn.Module):
    def __init__(self, state_dim: int = 3, hidden_channels=(16, 32, 64), p_init: float = 1.0,
                 num_res_blocks: int = 1, norm_num_groups: int = 8, extra_dim: int = 0):
        super().__init__()
        from models.monai_unet_adapter import MonaiUNet1D
        self.net = MonaiUNet1D(state_dim=state_dim, obs_dim=state_dim + extra_dim, hidden_channels=list(hidden_channels),
                               num_res_blocks=num_res_blocks, norm_num_groups=norm_num_groups, use_obs=True,
                               dropout=0.0)
        self.log_p_init = math.log(p_init)

    def forward(self, x: torch.Tensor, g: torch.Tensor, state):
        out = self.net(x.transpose(1, 2), obs=g.transpose(1, 2)).transpose(1, 2)
        return torch.exp(self.log_p_init + out), state


SILU_D1 = 1.0998394
SILU_D2 = 0.5


def conv_operator_norm_bound(conv: nn.Conv1d, n_freq: int = 256) -> torch.Tensor:
    w = conv.weight.detach().float()
    k = torch.arange(w.shape[-1], device=w.device, dtype=w.dtype) * conv.dilation[0]
    omega = 2 * math.pi * torch.arange(n_freq, device=w.device, dtype=w.dtype) / n_freq
    phase = torch.exp(-1j * omega[:, None] * k[None, :])
    symbol = torch.einsum("nk,oik->noi", phase, w.to(phase.dtype))
    peak = torch.linalg.matrix_norm(symbol, ord=2).max()
    slope = (k * torch.linalg.matrix_norm(w.permute(2, 0, 1), ord=2)).sum()
    return (peak + math.pi / n_freq * slope) * (1 + 1e-5)


def prior_lipschitz_constants(prior: "ConvPrior"):
    convs = [m for m in prior.net if isinstance(m, nn.Conv1d)]
    norms = [conv_operator_norm_bound(c) for c in convs]
    n_act = len(norms) - 1
    prod = torch.stack(norms).prod()
    lip = prod * SILU_D1 ** n_act
    partial = torch.cumprod(torch.stack(norms), 0)
    lip_jac = prod * SILU_D1 ** (n_act - 1) * SILU_D2 * sum(SILU_D1 ** (k - 1) * partial[k - 1] for k in range(1, n_act + 1))
    return lip, lip_jac


def _norm(v: torch.Tensor) -> torch.Tensor:
    return v.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1)


def hessian_spectral_estimate(g: torch.Tensor, x: torch.Tensor, iters: int = 5):
    v = torch.randn_like(x)
    v = v / _norm(v)
    for _ in range(iters):
        (u,) = torch.autograd.grad((g * v).sum(), x, retain_graph=True)
        v = u / _norm(u)
    (u,) = torch.autograd.grad((g * v).sum(), x, retain_graph=True)
    return (v * u).flatten(1).sum(dim=1).abs()


class MMNet(nn.Module):
    def __init__(self, state_dim: int = 3, hidden_channels: int = 32, n_iter: int = 10,
                 step: float = 0.5, prior_weight: float = 1.0, init_std: float = 1e-3,
                 dilations=(1, 2, 4), curvature: str = "fixed", loss_type: str = "mse",
                 lstm_hidden: int = 32, unet_channels=(16, 32, 64), power_iters: int = 5, kappa: float = 1.1,
                 p_min: float = 1e-2, p_max: float = 1.0, p_cap: float = 10.0, p_init: float = 1.0,
                 bound_estimator: str = "rayleigh", warm_start: bool = False, bound_grad: bool = False,
                 grad_weight: float = 0.0, cost_scale: float = 0.5, backtrack: bool = False,
                 backtrack_beta: float = 0.5, armijo: float = 1e-4, max_backtracks: int = 8,
                 prior: str = "conv", dt: float = 0.01, phys_params=(10.0, 28.0, 8 / 3), phys_substeps: int = 1,
                 learn_phys_params: bool = False, norm_mean=None, norm_std=None,
                 phys_residual_input: bool = False):
        super().__init__()
        assert not phys_residual_input or (prior == "l63" and curvature.startswith("unet"))
        assert curvature in CURVATURES and loss_type in LOSSES and bound_estimator in ("rayleigh", "hvnorm", "analytic")
        assert prior in ("conv", "l63")
        assert bound_estimator != "analytic" or loss_type == "mse"
        self.state_dim = state_dim
        self.n_iter = n_iter
        self.step = step
        self.prior_weight = prior_weight
        self.init_std = init_std
        self.curvature = curvature
        self.loss_type = loss_type
        self.power_iters = power_iters
        self.kappa = kappa
        self.p_min = p_min
        self.p_max = p_max
        self.p_cap = p_cap
        self.bound_estimator = bound_estimator
        self.relax = 1.999
        self.warm_start = warm_start
        self.bound_grad = bound_grad
        self.grad_weight = grad_weight
        self.cost_scale = cost_scale
        self.backtrack = backtrack
        self.backtrack_beta = backtrack_beta
        self.armijo = armijo
        self.max_backtracks = max_backtracks
        self.phys_residual_input = phys_residual_input
        if prior == "l63":
            self.prior = L63Prior(state_dim, dt, *phys_params, substeps=phys_substeps,
                                  learn_params=learn_phys_params, mean=norm_mean, std=norm_std)
        else:
            self.prior = ConvPrior(state_dim, hidden_channels, tuple(dilations))
        self.curv_net = None
        if curvature.startswith("lstm"):
            self.curv_net = LSTMCurvature(state_dim, lstm_hidden, p_init)
        elif curvature.startswith("unet"):
            self.curv_net = UNetCurvature(state_dim, tuple(unet_channels), p_init,
                                         extra_dim=state_dim if phys_residual_input else 0)
        self.record_diag = False
        self.diag: dict = {}

    def _cost_per_sample(self, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        phi = self.prior(x)
        if self.loss_type == "cosine":
            data = 1.0 - F.cosine_similarity((mask * x).flatten(1), y.flatten(1), dim=1, eps=1e-8)
            prior = 1.0 - F.cosine_similarity(x.flatten(1), phi.flatten(1), dim=1, eps=1e-8)
            cost = data + self.prior_weight * prior
        else:
            data = self.cost_scale * (mask * (y - x) ** 2).flatten(1).sum(1)
            prior = self.cost_scale * self.prior_weight * ((x - phi) ** 2).flatten(1).sum(1)
            cost = data + prior
        return cost

    def _cost(self, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self._cost_per_sample(x, y, mask).sum()

    @torch.no_grad()
    def analytic_hessian_bound(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.prior, L63Prior):
            lip, lip_jac = self.prior.lipschitz_constants(x)
        else:
            lip, lip_jac = prior_lipschitz_constants(self.prior)
        resid = (x - self.prior(x)).flatten(1).norm(dim=1)
        c = self.cost_scale
        return 2 * c * (1 + self.prior_weight * ((1 + lip) ** 2 + resid * lip_jac))

    def _upper_bound(self, g: torch.Tensor, x: torch.Tensor, v=None, differentiable: bool = False):
        if self.bound_estimator == "analytic":
            bar = (self.relax / (self.step * self.analytic_hessian_bound(x))).clamp(1e-12, self.p_cap)
            return bar.view(-1, 1, 1), None
        if self.bound_estimator == "rayleigh":
            lam = hessian_spectral_estimate(g, x, self.power_iters)
            bar = 1.0 / (self.kappa * lam.clamp_min(1e-6))
            return bar.clamp(self.p_min, self.p_cap).view(-1, 1, 1).detach(), None
        v = torch.randn_like(x) if v is None or not self.warm_start else v
        v = v / _norm(v)
        for _ in range(self.power_iters):
            (u,) = torch.autograd.grad((g * v).sum(), x, retain_graph=True)
            v = u / _norm(u)
        (u,) = torch.autograd.grad((g * v).sum(), x, retain_graph=True, create_graph=differentiable)
        lam = u.flatten(1).norm(dim=1)
        bar = (1.0 / (self.kappa * lam.clamp_min(1e-6))).clamp(self.p_min, self.p_cap).view(-1, 1, 1)
        return (bar if differentiable else bar.detach()), v.detach()

    def _majorant(self, x, g, state, bar):
        if self.curvature == "fixed":
            return torch.ones_like(g), state
        if self.curvature == "bound":
            return bar.expand_as(g), state
        g_in = torch.cat([g, x - self.prior(x)], dim=-1) if self.phys_residual_input else g
        p_tilde, state = self.curv_net(x, g_in, state)
        if self.curvature == "unet_free":
            return p_tilde, state
        if self.curvature.endswith("_const"):
            return p_tilde.clamp(self.p_min, self.p_max), state
        return torch.minimum(p_tilde.clamp_min(self.p_min), bar.expand_as(g)), state

    @torch.no_grad()
    def _backtrack_gamma(self, x, g, p, cost, y, mask) -> torch.Tensor:
        d = -(p * g).detach()
        xd = x.detach()
        decrease = (p * g * g).detach().flatten(1).sum(1)
        ref = cost.detach()
        gamma = torch.full_like(ref, self.step)
        accepted = torch.zeros_like(ref, dtype=torch.bool)
        chosen = torch.zeros_like(ref)
        for _ in range(self.max_backtracks + 1):
            trial = self._cost_per_sample(xd + gamma.view(-1, 1, 1) * d, y, mask)
            ok = (trial <= ref - self.armijo * gamma * decrease) & ~accepted
            chosen = torch.where(ok, gamma, chosen)
            accepted = accepted | ok
            gamma = gamma * self.backtrack_beta
        return chosen.view(-1, 1, 1)

    def forward(self, batch) -> torch.Tensor:
        obs = batch.obs
        mask = (~torch.isnan(obs)).to(obs.dtype)
        y = torch.nan_to_num(obs, nan=0.0)
        x = self.init_std * torch.randn_like(y)
        create_graph = self.training and torch.is_grad_enabled()
        needs_bar = self.curvature in ("bound", "lstm_bound", "unet_bound")
        needs_hvp = needs_bar and self.bound_estimator != "analytic"
        state = None
        v_state = None
        record = [] if self.record_diag else None
        with torch.enable_grad():
            for _ in range(self.n_iter):
                if not create_graph:
                    x = x.detach()
                x = x.requires_grad_(True) if not x.requires_grad else x
                cost = self._cost_per_sample(x, y, mask)
                (g,) = torch.autograd.grad(cost.sum(), x, create_graph=create_graph or needs_hvp)
                bar = None
                if needs_bar:
                    bar, v_state = self._upper_bound(g, x, v_state, create_graph and self.bound_grad)
                if not create_graph:
                    g = g.detach()
                p, state = self._majorant(x, g, state, bar)
                gamma = self.step
                if self.backtrack:
                    gamma = self._backtrack_gamma(x, g, p, cost, y, mask)
                if record is not None:
                    pd = p.detach()
                    record.append({"cost": cost.detach(), "p_mean": pd.mean().item(),
                                   "at_min": (pd <= self.p_min * (1 + 1e-4)).float().mean().item(),
                                   "at_bar": None if bar is None else (pd >= bar * (1 - 1e-4)).float().mean().item(),
                                   "bar": None if bar is None else bar.detach().flatten()})
                x = x - gamma * p * g
            if record is not None:
                record.append({"cost": self._cost_per_sample(x, y, mask).detach()})
                self.diag = {"trace": record}
        return x if create_graph else x.detach()

    def compute_loss(self, batch) -> torch.Tensor:
        x_hat = self(batch)
        rep = self.prior(batch.states)
        if self.loss_type == "cosine":
            rec = 1.0 - F.cosine_similarity(x_hat.flatten(1), batch.states.flatten(1), dim=1, eps=1e-8)
            reg = 1.0 - F.cosine_similarity(rep.flatten(1), batch.states.flatten(1), dim=1, eps=1e-8)
            return rec.mean() + reg.mean()
        rec = F.mse_loss(x_hat, batch.states)
        if self.grad_weight > 0 and x_hat.shape[1] > 1:
            rec = rec + self.grad_weight * F.mse_loss(x_hat[:, 1:] - x_hat[:, :-1], batch.states[:, 1:] - batch.states[:, :-1])
        return rec + F.mse_loss(rep, batch.states)
