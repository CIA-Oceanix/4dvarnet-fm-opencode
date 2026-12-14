import torch
import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class Lorenz63Config:
    case: int = 1
    dt: float = 0.01
    T_max: float = 3.0
    obs_interval: int = 20
    R_var: float = 0.5
    B_var: float = 2.0
    param_bias: float = 0.0
    num_windows: int = 2000
    window_spacing: int = 2000
    spinup_steps: int = 10000
    seed: int = 42

    sigma_true: float = 10.0
    rho_true: float = 28.0
    beta_true: float = 8 / 3

    gamma: float = 0.05
    W_L_bar: float = 0.0
    c1: float = 1.0
    c2: float = 0.1
    sigma_0: float = 0.08
    sigma_L: float = 0.20

    tau_eta: float = 5.0
    sigma_eta: float = np.sqrt(0.5)
    forcing_state_bias: float = 0.0
    forcing_coupling: str = "linear"
    coupling_exponent_truth: float = 1.6
    coupling_exponent_da: float = 1.0

    @property
    def num_steps(self) -> int:
        return int(self.T_max / self.dt)

    @property
    def time_grid(self) -> np.ndarray:
        return np.linspace(0, self.T_max, self.num_steps)

    @property
    def biased_params(self) -> Tuple[float, float, float]:
        b = self.param_bias
        return (
            self.sigma_true * (1 - b),
            self.rho_true * (1 - b),
            self.beta_true * (1 + b),
        )

    @property
    def da_params(self) -> Tuple[float, float, float]:
        if self.case == 1:
            return (self.sigma_true, self.rho_true, self.beta_true)
        return self.biased_params

    @property
    def use_corrupted_forcing(self) -> bool:
        return self.case == 2


def _coupling(W, c1, exponent):
    if exponent == 1.0:
        return c1 * W
    return c1 * torch.sign(W) * torch.abs(W)**exponent


def generate_long_trajectory(
    num_steps: int, dt: float, seed: int,
    sigma: float, rho: float, beta: float,
    gamma: float, W_L_bar: float, c1: float, c2: float,
    sigma_0: float, sigma_L: float,
    device: torch.device = torch.device("cpu"),
    coupling_exponent: float = 1.5,
    max_retries: int = 10,
) -> torch.Tensor:
    num_steps = int(num_steps)
    base_seed = seed
    for attempt in range(max_retries):
        current_seed = base_seed + attempt
        rng = torch.Generator(device=device).manual_seed(current_seed)
        trajectory = torch.zeros(num_steps, 4, device=device)
        state = torch.tensor([1.0, 1.0, 20.0, 0.0], device=device)
        trajectory[0] = state

        sqrt_dt = np.sqrt(dt)
        noise = torch.randn((num_steps, 3), device=device, generator=rng) * sqrt_dt

        for t in range(1, num_steps):
            X, Y, Z, W_L = trajectory[t - 1]
            dW1, dW2, dW3 = noise[t]

            dX = sigma * (Y - X) + _coupling(W_L, c1, coupling_exponent)
            dY = X * (rho - Z) - Y
            dZ = X * Y - beta * Z
            dW_L_term = -gamma * (W_L - W_L_bar) + c2 * X

            X_next = X + dX * dt
            Y_next = Y + dY * dt + sigma_0 * Y * dW1
            Z_next = Z + dZ * dt + sigma_0 * Z * dW2
            W_L_next = W_L + dW_L_term * dt + sigma_L * dW3

            trajectory[t] = torch.tensor([X_next, Y_next, Z_next, W_L_next], device=device)

        if torch.isfinite(trajectory).all():
            return trajectory

    raise RuntimeError(
        f"generate_long_trajectory diverged after {max_retries} retries "
        f"(seed={base_seed}, sigma={sigma:.2f}, rho={rho:.2f}, beta={beta:.2f})"
    )


def generate_corrupted_forcing(
    W_L_true: torch.Tensor, X: torch.Tensor, num_steps: int, dt: float,
    tau_eta: float, sigma_eta: float, seed: int,
    device: torch.device = torch.device("cpu"),
    state_bias: float = 0.0,
) -> torch.Tensor:
    rng = np.random.RandomState(seed)
    eta = np.zeros(num_steps)
    eta[0] = rng.normal(0, sigma_eta)

    sqrt_dt = np.sqrt(dt)
    for t in range(1, num_steps):
        d_eta = -(1.0 / tau_eta) * eta[t - 1] * dt + sigma_eta * np.sqrt(2.0 / tau_eta) * rng.normal(0, sqrt_dt)
        eta[t] = eta[t - 1] + d_eta

    eta_tensor = torch.tensor(eta, dtype=torch.float32, device=device)
    return W_L_true + eta_tensor + state_bias * X


def generate_observations(
    true_fluid: torch.Tensor, obs_interval: int, R_var: float, seed: int,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_steps = true_fluid.shape[0]
    rng = torch.Generator(device=device).manual_seed(seed)
    obs_indices = np.arange(0, num_steps, obs_interval)
    obs_mask = torch.zeros(num_steps, dtype=torch.bool, device=device)
    obs_mask[obs_indices] = True
    noisy_obs = torch.full_like(true_fluid, float('nan'))
    noisy_obs[obs_indices] = true_fluid[obs_indices] + (
        torch.randn((len(obs_indices), true_fluid.shape[-1]), device=device, generator=rng) * np.sqrt(R_var)
    )
    return noisy_obs, obs_mask


class Lorenz63Dataset:
    def __init__(self, cfg: Lorenz63Config):
        self.cfg = cfg
        self.device = torch.device("cpu")

        traj_seed = cfg.seed

        full_steps = cfg.spinup_steps + (cfg.num_windows + 2) * cfg.window_spacing
        long_traj = generate_long_trajectory(
            num_steps=full_steps, dt=cfg.dt, seed=traj_seed,
            sigma=cfg.sigma_true, rho=cfg.rho_true, beta=cfg.beta_true,
            gamma=cfg.gamma, W_L_bar=cfg.W_L_bar,
            c1=cfg.c1, c2=cfg.c2,
            sigma_0=cfg.sigma_0, sigma_L=cfg.sigma_L,
            device=self.device,
            coupling_exponent=cfg.coupling_exponent_truth,
        )

        self.full_trajectory = long_traj

        start_indices = (
            np.arange(cfg.num_windows) * cfg.window_spacing + cfg.spinup_steps
        ).astype(int)

        self.windows = []
        for i, idx in enumerate(start_indices):
            seg = long_traj[idx: idx + cfg.num_steps].clone()
            true_fluid = seg[:, :3]
            W_L_true = seg[:, 3]

            if cfg.use_corrupted_forcing:
                force_seed = cfg.seed + 2 + idx // (cfg.num_steps + 1)
                W_L_star = generate_corrupted_forcing(
                    W_L_true, true_fluid[:, 0], cfg.num_steps, cfg.dt,
                    cfg.tau_eta, cfg.sigma_eta, force_seed,
                    self.device, state_bias=cfg.forcing_state_bias,
                )
            else:
                W_L_star = W_L_true.clone()

            # Per-window observation seed, matching data/lorenz96.py:437 and
            # data/random_param_dataset.py:35. This was `cfg.seed + 1` -- a
            # constant -- so generate_observations drew the SAME noise
            # realization for every window in the dataset: the noise vector in
            # window 5 matched window 0 to float32 rounding, and pooling 8x more
            # windows did not move the sample variance (0.319/0.506/0.331 at
            # n=125 vs 0.316/0.502/0.329 at n=1000) because the samples were not
            # independent. The forcing seed three lines above already varied per
            # window, which is what made the asymmetry an oversight rather than
            # a design choice.
            obs_seed = cfg.seed + i * 100 + 1
            noisy_obs, obs_mask = generate_observations(
                true_fluid, cfg.obs_interval, cfg.R_var, obs_seed,
                self.device,
            )

            self.windows.append({
                "true_state": true_fluid,
                "obs": noisy_obs,
                "obs_mask": obs_mask,
                "forcing_true": W_L_true,
                "forcing_corrupted": W_L_star,
                "obs_seed": obs_seed,
            })

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.windows[idx]

    def get_da_forcing(self, idx: int) -> torch.Tensor:
        if self.cfg.use_corrupted_forcing:
            return self.windows[idx]["forcing_corrupted"]
        return self.windows[idx]["forcing_true"]


def make_datasets(cfg: Lorenz63Config) -> Dict[str, Lorenz63Dataset]:
    train_cfg = Lorenz63Config(**{**cfg.__dict__, "seed": 42, "num_windows": 2000})
    val_cfg = Lorenz63Config(**{**cfg.__dict__, "seed": 99, "num_windows": 200})
    test_cfg_cs1 = Lorenz63Config(**{**cfg.__dict__, "seed": 123, "num_windows": 200, "case": 1, "param_bias": 0.0})
    test_cfg_cs2 = Lorenz63Config(**{**cfg.__dict__, "seed": 123, "num_windows": 200, "case": 2, "param_bias": cfg.param_bias})

    return {
        "train": Lorenz63Dataset(train_cfg),
        "val": Lorenz63Dataset(val_cfg),
        "test_cs1": Lorenz63Dataset(test_cfg_cs1),
        "test_cs2": Lorenz63Dataset(test_cfg_cs2),
    }


def _cfg_to_data_dict(cfg: Lorenz63Config) -> dict:
    d = cfg.__dict__.copy()
    d["num_steps"] = cfg.num_steps
    d["num_windows"] = cfg.num_windows
    return d


def _make_lorenz63_dynamics(cfg: Lorenz63Config):
    from models.lorenz63_dynamics import Lorenz63Dynamics
    return Lorenz63Dynamics(
        dt=cfg.dt, coupling_exponent=cfg.coupling_exponent_truth,
        c1=cfg.c1, sigma_0=cfg.sigma_0,
        gamma=cfg.gamma, W_L_bar=cfg.W_L_bar,
        c2=cfg.c2, sigma_L=cfg.sigma_L,
    )


def make_mixed_datasets(cfg: Lorenz63Config, *,
                        num_test_windows: int = 10,
                        include_s1_test: bool = False,
                        param_noise: float = 0.2) -> Dict[str, Lorenz63Dataset]:
    from data.random_param_dataset import RandomParamLorenz63Dataset
    dynamics = _make_lorenz63_dynamics(cfg)

    test_s0_cfg = Lorenz63Config(**{**cfg.__dict__, "case": 1, "param_bias": 0.0,
        "forcing_state_bias": 0.0, "seed": 123, "num_windows": num_test_windows})
    out = {
        "test_s0": RandomParamLorenz63Dataset(test_s0_cfg, param_noise=param_noise, dynamics=dynamics),
    }
    if include_s1_test:
        from data.random_bias_dataset import RandomBiasLorenz63Dataset
        test_s1_cfg = Lorenz63Config(**{**cfg.__dict__, "case": 1, "param_bias": 0.15,
            "forcing_state_bias": 0.1, "seed": 131, "num_windows": num_test_windows})
        ds = RandomBiasLorenz63Dataset(
            test_s1_cfg, param_noise=param_noise, dynamics=dynamics, bias_mode='fixed')
        out["test_s1"] = ds
    return out


def _make_s0_s1_cache_key(cfg: Lorenz63Config, *,
                          num_train_windows: int,
                          num_val_windows: int,
                          num_test_windows: int,
                          param_noise: float,
                          bias_range: Tuple[float, float],
                          train_extra_steps: int = 0) -> str:
    import hashlib
    key_data = {
        "num_train_windows": num_train_windows,
        "num_val_windows": num_val_windows,
        "num_test_windows": num_test_windows,
        "param_noise": param_noise,
        "bias_range": bias_range,
        "dt": cfg.dt, "T_max": cfg.T_max,
        "obs_interval": cfg.obs_interval, "R_var": cfg.R_var,
        "spinup_steps": cfg.spinup_steps, "window_spacing": cfg.window_spacing,
        "seed": cfg.seed,
        "sigma_true": cfg.sigma_true, "rho_true": cfg.rho_true, "beta_true": cfg.beta_true,
        "gamma": cfg.gamma, "W_L_bar": cfg.W_L_bar,
        "c1": cfg.c1, "c2": cfg.c2,
        "sigma_0": cfg.sigma_0, "sigma_L": cfg.sigma_L,
        "coupling_exponent_truth": cfg.coupling_exponent_truth,
        "param_bias": cfg.param_bias,
        "forcing_state_bias": cfg.forcing_state_bias,
    }
    if train_extra_steps:
        key_data["train_extra_steps"] = train_extra_steps
    return hashlib.sha256(str(sorted(key_data.items())).encode()).hexdigest()


def _generate_chunk(args):
    import torch
    torch.set_num_threads(1)
    dataset_cls, cfg, kwargs = args
    return dataset_cls(cfg, **kwargs).windows


def _build_dataset(dataset_cls, cfg: Lorenz63Config, gen_procs: int, **kwargs):
    """Same windows as ``dataset_cls(cfg, **kwargs)``, generated by ``gen_procs`` processes (window i is seeded by
    ``cfg.seed + 100 * i``, so a chunk starting at window ``a`` just shifts the seed by ``100 * a``)."""
    if gen_procs <= 1 or cfg.num_windows < 2 * gen_procs:
        return dataset_cls(cfg, **kwargs)
    from multiprocessing import Pool
    bounds = np.linspace(0, cfg.num_windows, gen_procs + 1).astype(int)
    jobs = [(dataset_cls, Lorenz63Config(**{**cfg.__dict__, "seed": cfg.seed + 100 * int(a), "num_windows": int(b - a)}),
             kwargs) for a, b in zip(bounds[:-1], bounds[1:])]
    with Pool(gen_procs) as pool:
        chunks = pool.map(_generate_chunk, jobs)
    return dataset_cls(cfg, cached_windows=[w for c in chunks for w in c], **kwargs)


def make_s0_s1_trainval(cfg: Lorenz63Config, *,
                        num_train_windows: int = 1000,
                        num_val_windows: int = 100,
                        num_test_windows: int = 200,
                        param_noise: float = 0.2,
                        bias_range: Tuple[float, float] = (0.0, 0.2),
                        train_extra_steps: int = 0,
                        gen_procs: int = 1) -> Dict[str, "Lorenz63Dataset"]:
    import os
    from data.random_param_dataset import RandomParamLorenz63Dataset
    from data.random_bias_dataset import RandomBiasLorenz63Dataset
    base = cfg.__dict__.copy()

    train_cfg = Lorenz63Config(**{**base, "case": 1, "seed": 42,
        "num_windows": num_train_windows, "param_bias": 0.0,
        "forcing_state_bias": 0.0,
        "T_max": round(cfg.T_max + train_extra_steps * cfg.dt, 10)})
    val_cfg = Lorenz63Config(**{**base, "case": 1, "seed": 99,
        "num_windows": num_val_windows, "param_bias": 0.0,
        "forcing_state_bias": 0.0})
    test_s0_cfg = Lorenz63Config(**{**base, "case": 1, "param_bias": 0.0,
        "forcing_state_bias": 0.0, "seed": 123, "num_windows": num_test_windows})
    test_s1_cfg = Lorenz63Config(**{**base, "case": 1, "param_bias": 0.15,
        "forcing_state_bias": 0.1, "seed": 131, "num_windows": num_test_windows})

    cache_dir = os.path.join(os.path.dirname(__file__), "..", "dataset_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_key = _make_s0_s1_cache_key(
        cfg, num_train_windows=num_train_windows,
        num_val_windows=num_val_windows, num_test_windows=num_test_windows,
        param_noise=param_noise, bias_range=bias_range, train_extra_steps=train_extra_steps)
    cache_path = os.path.join(cache_dir, f"{cache_key}.pt")

    if os.path.exists(cache_path):
        print(f"  Loading cached datasets ({cache_key[:12]}...)")
        cached = torch.load(cache_path, weights_only=False)
        train = RandomBiasLorenz63Dataset(
            train_cfg, param_noise=param_noise, bias_mode='random',
            bias_range=bias_range, cached_windows=cached["train_windows"])
        val = RandomBiasLorenz63Dataset(
            val_cfg, param_noise=param_noise, bias_mode='random',
            bias_range=bias_range, cached_windows=cached["val_windows"])
        test_s0 = RandomParamLorenz63Dataset(
            test_s0_cfg, param_noise=param_noise,
            cached_windows=cached["test_s0_windows"])
        test_s1 = RandomBiasLorenz63Dataset(
            test_s1_cfg, param_noise=param_noise, bias_mode='fixed',
            cached_windows=cached["test_s1_windows"])
        return {"train": train, "val": val,
                "test_s0": test_s0, "test_s1": test_s1}

    train = _build_dataset(RandomBiasLorenz63Dataset, train_cfg, gen_procs,
                           param_noise=param_noise, bias_mode='random', bias_range=bias_range)
    val = _build_dataset(RandomBiasLorenz63Dataset, val_cfg, gen_procs,
                         param_noise=param_noise, bias_mode='random', bias_range=bias_range)
    test_s0 = _build_dataset(RandomParamLorenz63Dataset, test_s0_cfg, gen_procs, param_noise=param_noise)
    test_s1 = _build_dataset(RandomBiasLorenz63Dataset, test_s1_cfg, gen_procs,
                             param_noise=param_noise, bias_mode='fixed')

    def _strip_obs(w):
        w.pop("obs", None)
        w.pop("obs_mask", None)
        return w

    tmp_path = cache_path + ".tmp"
    torch.save({
        "train_windows": [_strip_obs(w) for w in train.windows],
        "val_windows": [_strip_obs(w) for w in val.windows],
        "test_s0_windows": [_strip_obs(w) for w in test_s0.windows],
        "test_s1_windows": [_strip_obs(w) for w in test_s1.windows],
    }, tmp_path)
    os.rename(tmp_path, cache_path)
    print(f"  Cached datasets ({cache_key[:12]}...)")

    return {
        "train": train,
        "val": val,
        "test_s0": test_s0,
        "test_s1": test_s1,
    }


CROSS_CASES = ("s0", "s1t")
CROSS_PARAM_BIAS = 0.15
CROSS_FORCING_BIAS = 0.1


def make_cross_trainval(cfg: Lorenz63Config, case: str, *,
                        num_train_windows: int = 1000,
                        num_val_windows: int = 100,
                        param_noise: float = 0.2,
                        train_extra_steps: int = 0,
                        gen_procs: int = 1) -> Dict[str, "Lorenz63Dataset"]:
    """Train/val windows of one case. s0: perfect model. s1t: the true system has biased parameters
    (sigma, rho x (1-b), beta x (1+b), b = 0.15) while the given parameters/forcing stay nominal/corrupted."""
    import hashlib
    import os
    from data.random_bias_dataset import RandomBiasLorenz63Dataset
    from data.random_param_dataset import RandomParamLorenz63Dataset
    assert case in CROSS_CASES, case
    base = cfg.__dict__.copy()
    pb, fb = (0.0, 0.0) if case == "s0" else (CROSS_PARAM_BIAS, CROSS_FORCING_BIAS)
    train_cfg = Lorenz63Config(**{**base, "case": 1, "seed": 42, "num_windows": num_train_windows,
                                  "param_bias": pb, "forcing_state_bias": fb,
                                  "T_max": round(cfg.T_max + train_extra_steps * cfg.dt, 10)})
    val_cfg = Lorenz63Config(**{**base, "case": 1, "seed": 99, "num_windows": num_val_windows,
                                "param_bias": pb, "forcing_state_bias": fb})
    if case == "s0":
        cls, kw = RandomParamLorenz63Dataset, dict(param_noise=param_noise)
    else:
        cls, kw = RandomBiasLorenz63Dataset, dict(param_noise=param_noise, bias_mode="truth_biased")

    base_key = _make_s0_s1_cache_key(
        cfg, num_train_windows=num_train_windows, num_val_windows=num_val_windows, num_test_windows=0,
        param_noise=param_noise, bias_range=(pb, fb), train_extra_steps=train_extra_steps)
    key = hashlib.sha256(f"cross:{case}:{base_key}".encode()).hexdigest()
    cache_dir = os.path.join(os.path.dirname(__file__), "..", "dataset_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{key}.pt")
    if os.path.exists(cache_path):
        print(f"  Loading cached {case} train/val windows ({key[:12]}...)")
        cached = torch.load(cache_path, weights_only=False)
        return {"train": cls(train_cfg, cached_windows=cached["train_windows"], **kw),
                "val": cls(val_cfg, cached_windows=cached["val_windows"], **kw)}
    train = _build_dataset(cls, train_cfg, gen_procs, **kw)
    val = _build_dataset(cls, val_cfg, gen_procs, **kw)

    def _strip_obs(w):
        w.pop("obs", None)
        w.pop("obs_mask", None)
        return w

    tmp_path = f"{cache_path}.{os.getpid()}.tmp"
    torch.save({"train_windows": [_strip_obs(w) for w in train.windows],
                "val_windows": [_strip_obs(w) for w in val.windows]}, tmp_path)
    os.replace(tmp_path, cache_path)
    print(f"  Cached {case} train/val windows ({key[:12]}...)")
    return {"train": train, "val": val}
