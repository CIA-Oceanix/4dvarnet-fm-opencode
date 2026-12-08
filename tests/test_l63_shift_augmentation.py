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
