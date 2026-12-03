"""Per-channel z-score normalization for L96 states/observations.

Stats are computed once (see ``precompute_l96_norm_stats.py``) over the
24D observed subspace (8 slow + 16 fast channels) and reused across every
model/phase of the normalization ablation, so comparisons aren't
contaminated by different-seed stat estimates.
"""
import numpy as np
import torch


def compute_channel_stats(states) -> dict:
    """Per-channel mean/std of ``states`` (..., D), pooled over all leading dims."""
    flat = states.reshape(-1, states.shape[-1])
    if isinstance(states, np.ndarray):
        mean, std = flat.mean(axis=0), flat.std(axis=0)
    else:
        mean, std = flat.mean(dim=0), flat.std(dim=0)
    return {"mean": mean, "std": std}


def _match_stats(x, stats: dict):
    mean, std = stats["mean"], stats["std"]
    if isinstance(x, torch.Tensor):
        mean = torch.as_tensor(mean, dtype=x.dtype, device=x.device)
        std = torch.as_tensor(std, dtype=x.dtype, device=x.device)
    else:
        if isinstance(mean, torch.Tensor):
            mean = mean.detach().cpu().numpy()
            std = std.detach().cpu().numpy()
        mean, std = np.asarray(mean, dtype=x.dtype), np.asarray(std, dtype=x.dtype)
    return mean, std


def normalize(x, stats: dict):
    """z-score normalize ``x`` (..., D) with per-channel ``stats['mean']``/``['std']``."""
    mean, std = _match_stats(x, stats)
    return (x - mean) / std


def denormalize(x, stats: dict):
    """Invert :func:`normalize`."""
    mean, std = _match_stats(x, stats)
    return x * std + mean


def load_norm_stats(path: str) -> dict:
    d = torch.load(path, weights_only=False)
    return {"mean": d["mean"].float(), "std": d["std"].float()}


def save_norm_stats(path: str, stats: dict) -> None:
    torch.save({"mean": stats["mean"].float(), "std": stats["std"].float()}, path)


def save_norm_stats_atomic(path: str, stats: dict) -> None:
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    torch.save({"mean": stats["mean"], "std": stats["std"]}, tmp)
    os.replace(tmp, path)


def compute_l63_norm_stats(dc) -> dict:
    """Per-channel stats of the L63 training windows described by the ``data`` config ``dc``."""
    from data.lorenz63 import Lorenz63Config, make_s0_s1_trainval
    base_cfg = Lorenz63Config(
        dt=dc.dt, T_max=dc.T_max, obs_interval=dc.obs_interval, R_var=dc.R_var, B_var=dc.B_var,
        num_windows=dc.num_windows, window_spacing=dc.window_spacing, spinup_steps=dc.spinup_steps,
        seed=dc.get("seed", 42), sigma_true=dc.sigma_true, rho_true=dc.rho_true, beta_true=dc.beta_true,
        gamma=dc.gamma, W_L_bar=dc.W_L_bar, c1=dc.c1, c2=dc.c2, sigma_0=dc.sigma_0, sigma_L=dc.sigma_L,
        tau_eta=dc.tau_eta, sigma_eta=dc.sigma_eta, param_bias=dc.get("param_bias", 0.0),
        forcing_state_bias=dc.get("forcing_state_bias", 0.0),
        forcing_coupling=dc.get("forcing_coupling", "linear"),
    )
    datasets = make_s0_s1_trainval(
        base_cfg,
        num_train_windows=dc.get("num_train_windows", 1000),
        num_val_windows=dc.get("num_val_windows", 100),
        num_test_windows=dc.get("num_test_windows", 200),
        param_noise=dc.get("test_param_noise", 0.2),
        bias_range=(0.0, dc.get("bias_max", 0.2)),
    )
    train = datasets["train"]
    states = torch.stack([train[i]["true_state"] for i in range(len(train))])
    return compute_channel_stats(states)


def ensure_l63_norm_stats(dc, path: str) -> str:
    """Return ``path``, computing and saving the L63 stats first if the file is missing."""
    import logging
    import os
    if not os.path.exists(path):
        logging.getLogger(__name__).info(f"{path} missing: computing L63 norm stats from the training windows")
        save_norm_stats_atomic(path, compute_l63_norm_stats(dc))
    return path
