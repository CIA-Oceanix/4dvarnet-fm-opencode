import numpy as np
import torch

from data.dataloader import FlowMatchingDataset
from data.lorenz63 import Lorenz63Config, _build_dataset
from data.random_bias_dataset import RandomBiasLorenz63Dataset


def _windows(n=3, steps=40, dim=3):
    g = torch.Generator().manual_seed(0)
    return [{"true_state": torch.randn(steps, dim, generator=g), "forcing_corrupted": torch.randn(steps, generator=g),
             "forcing_true": torch.randn(steps, generator=g), "sigma": 10.0, "rho": 28.0, "beta": 2.7, "c1": 1.0}
            for _ in range(n)]


def test_shift_crops_window_and_reobserves_on_the_grid():
    src = _windows()
    ds = FlowMatchingDataset(src, obs_interval=5, R_var=0.0, shift_max=10, window_steps=30)
    seen = set()
    for _ in range(40):
        state, obs, mask, forcing, *_ = ds[0]
        assert state.shape == (30, 3) and obs.shape == (30, 3) and mask.shape == (30,) and forcing.shape == (30,)
        assert torch.equal(torch.nonzero(mask).flatten(), torch.arange(0, 30, 5))
        assert torch.allclose(obs[mask], state[mask])
        delta = next(d for d in range(11) if torch.equal(src[0]["true_state"][d:d + 30], state))
        seen.add(delta)
    assert len(seen) > 3 and min(seen) >= 0 and max(seen) <= 10


def test_no_shift_is_unchanged():
    src = _windows()
    ds = FlowMatchingDataset(src, obs_interval=5, R_var=0.5)
    state = ds[1][0]
    assert torch.equal(state, src[1]["true_state"])


def test_parallel_generation_matches_sequential():
    cfg = Lorenz63Config(case=1, seed=7, num_windows=4, T_max=0.2, obs_interval=5, spinup_steps=50)
    kwargs = dict(param_noise=0.2, bias_mode="random", bias_range=(0.0, 0.2))
    a = RandomBiasLorenz63Dataset(cfg, **kwargs).windows
    b = _build_dataset(RandomBiasLorenz63Dataset, cfg, 2, **kwargs).windows
    assert len(a) == len(b) == 4
    for wa, wb in zip(a, b):
        assert np.allclose(wa["true_state"].numpy(), wb["true_state"].numpy())
        assert wa["sigma"] == wb["sigma"]


def _cond_windows(n=2, steps=60):
    g = torch.Generator().manual_seed(1)
    return [{"true_state": torch.randn(steps, 3, generator=g), "forcing_corrupted": torch.zeros(steps),
             "forcing_true": torch.zeros(steps), "sigma": 8.0, "rho": 22.0, "beta": 2.0, "c1": 1.0,
             "true_sigma": 8.0, "true_rho": 22.0, "true_beta": 2.0, "true_c1": 1.0} for _ in range(n)]


def _cond_cfg(prob):
    return {"prob": prob, "bias_max": 0.2, "dt": 0.01, "tau_eta": 5.0, "sigma_eta": 0.7}


def test_cond_bias_off_keeps_exact_conditioning():
    ds = FlowMatchingDataset(_cond_windows(), with_params=True, obs_interval=5, cond_bias=_cond_cfg(0.0))
    *_, forcing, sigma, rho, beta, c1, t_sigma, t_rho, t_beta, t_c1 = ds[0]
    assert (sigma, rho, beta, c1) == (t_sigma, t_rho, t_beta, t_c1)
    assert torch.equal(forcing, torch.zeros(60))


def test_cond_bias_perturbs_conditioning_not_truth():
    src = _cond_windows()
    ds = FlowMatchingDataset(src, with_params=True, obs_interval=5, cond_bias=_cond_cfg(1.0))
    state, obs, mask, forcing, sigma, rho, beta, c1, t_sigma, t_rho, t_beta, t_c1 = ds[0]
    assert torch.equal(state, src[0]["true_state"])
    assert (t_sigma, t_rho, t_beta, t_c1) == (8.0, 22.0, 2.0, 1.0)
    assert 8.0 * 0.8 <= sigma <= 8.0 and 22.0 * 0.8 <= rho <= 22.0 and 2.0 <= beta <= 2.0 * 1.2 and 0.8 <= c1 <= 1.0
    assert (sigma, rho, beta, c1) != (8.0, 22.0, 2.0, 1.0)
    assert not torch.equal(forcing, torch.zeros(60))


def test_cond_bias_seeded_is_deterministic():
    ds = FlowMatchingDataset(_cond_windows(), with_params=True, obs_interval=5, cond_bias=_cond_cfg(1.0),
                             cond_bias_seeded=True)
    a, b = ds[1], ds[1]
    assert torch.equal(a[3], b[3]) and a[4:8] == b[4:8]


def test_cond_bias_without_forcing_leaves_forcing_exact():
    cfg = {**_cond_cfg(1.0), "forcing": False}
    ds = FlowMatchingDataset(_cond_windows(), with_params=True, obs_interval=5, cond_bias=cfg)
    *_, forcing, sigma, rho, beta, c1, t_sigma, t_rho, t_beta, t_c1 = ds[0]
    assert torch.equal(forcing, torch.zeros(60))
    assert (sigma, rho, beta, c1) != (t_sigma, t_rho, t_beta, t_c1)


def test_prior_without_forcing_ignores_it():
    from data.dataloader import FlowMatchingBatch
    from models.monai_unet_adapter import MonaiConditionalPriorCFM
    model = MonaiConditionalPriorCFM(state_dim=3, param_dim=4, hidden_channels=[8, 16], norm_num_groups=4,
                                     use_forcing=False).eval()
    B, T = 2, 16
    states, obs = torch.randn(B, T, 3), torch.randn(B, T, 3)
    mask = torch.ones(B, T, dtype=torch.bool)
    params = torch.rand(B, 4)
    outs = []
    for f in (torch.zeros(B, T), torch.randn(B, T)):
        batch = FlowMatchingBatch(states, obs, mask, f, params=params, true_params=params)
        outs.append(model(states, batch, torch.full((B,), 0.3)))
    assert torch.allclose(outs[0], outs[1])
