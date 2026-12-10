import torch


def flow_score(x_t: torch.Tensor, v: torch.Tensor, t: float, sigma_prior: float) -> torch.Tensor:
    """Score of p(x_t) from the velocity field for x_t = t*x1 + (1-t)*x0, x0 ~ N(0, sigma_prior^2 I).

    Proposition 1 of Zhang et al. (ICTM, NeurIPS 2024) with alpha_t = t, beta_t = 1-t, generalised to a
    non-unit prior std: score = (t*v - x_t) / ((1-t) * sigma_prior^2).
    """
    return (t * v - x_t) / ((1.0 - t) * sigma_prior ** 2)


def hutchinson_trace_term(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Per-sample Hutchinson estimate of tr(dv/dx) with a Rademacher probe, differentiable w.r.t. x."""
    probe = torch.randint_like(v, 2) * 2.0 - 1.0
    jt_probe = torch.autograd.grad((v * probe).sum(), x, create_graph=True)[0]
    return (jt_probe * probe).flatten(1).sum(dim=1)


def ictm_sample(model, batch, lam: float, lr: float = 1e-2, n_steps: int = 100, n_iter: int = 1,
                n_members: int = 1, use_trace: bool = True, optimizer: str = "adam",
                mean_estimate=None, tau0: float = 0.0):
    """Iterative Corrupted Trajectory Matching (Algorithm 1, Zhang et al. 2024) for the linear inverse
    problem y = A x + noise, with A the temporal observation mask of ``batch`` and an unconditional flow
    prior ``model`` (``model.forward(x, batch, tau)`` is the velocity, ``model.sigma_prior`` the std of x0).

    At every Euler step t -> t+dt the current iterate x_t is moved by ``n_iter`` Adam steps (learning rate
    ``lr``) on  lam*||A(x_t + dt*v(x_t,t)) - y_{t+dt}||^2 - log p(x_t) + tr(dv/dx)*dt,  where
    y_s = s*y + (1-s)*A(x_0) is the corrupted auxiliary path and grad(-log p(x_t)) comes from the velocity
    through Tweedie's formula (``flow_score``, no second derivative of the score is needed).

    ``mean_estimate``/``tau0`` warm-start the trajectory at ``tau0`` from
    ``(1 - tau0) * noise + tau0 * mean_estimate`` (SDEdit-style, as in ``sda_guided_sample``); ``tau0`` is
    snapped to the Euler grid and the loop runs only from there to 1.

    Returns ``(x_1, n_forward)`` with ``x_1`` of shape (B, T, D) for one member, else (B, T, D, n_members).
    """
    obs, mask = batch.obs, batch.obs_mask
    B, T, D = obs.shape
    device = obs.device
    sigma_prior = model.sigma_prior
    dt = 1.0 / n_steps
    y_clean = torch.nan_to_num(obs, nan=0.0)
    obs_w = (mask.unsqueeze(-1) & ~torch.isnan(obs)).to(obs.dtype)

    def data_cost(x_next, y_next):
        return ((x_next - y_next) ** 2 * obs_w).flatten(1).sum(dim=1)

    def run_one():
        x0 = torch.randn(B, T, model.state_dim, device=device) * sigma_prior
        a_x0 = x0.detach()
        x = x0.clone()
        k0 = 0
        if mean_estimate is not None and tau0 > 0:
            k0 = int(round(tau0 * n_steps))
            x = (1.0 - k0 * dt) * x0 + k0 * dt * mean_estimate.detach()
        n_forward = 0
        for k in range(k0, n_steps):
            t = k * dt
            tau = torch.full((B,), t, device=device)
            y_next = (t + dt) * y_clean + (1.0 - (t + dt)) * a_x0
            x = x.detach().requires_grad_(True)
            opt = torch.optim.Adam([x], lr=lr) if optimizer == "adam" else torch.optim.SGD([x], lr=lr)
            for _ in range(n_iter):
                opt.zero_grad()
                with torch.enable_grad():
                    v = model.forward(x, batch, tau)
                    n_forward += 1
                    loss = lam * data_cost(x + dt * v, y_next)
                    if use_trace:
                        loss = loss + dt * hutchinson_trace_term(v, x)
                    grad = torch.autograd.grad(loss.sum(), x)[0]
                x.grad = grad - flow_score(x.detach(), v.detach(), t, sigma_prior)
                opt.step()
            with torch.no_grad():
                x = x + dt * model.forward(x, batch, tau)
            n_forward += 1
        return x.detach(), n_forward

    samples = []
    for _ in range(n_members):
        s, n_forward = run_one()
        samples.append(s)
    out = samples[0] if n_members == 1 else torch.stack(samples, dim=-1)
    return out, n_forward
