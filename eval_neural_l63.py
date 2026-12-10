import argparse
import itertools
import json
import os
import time

import numpy as np
import torch

from data.dataloader import FlowMatchingBatch
from data.normalization import denormalize, load_norm_stats, normalize
from eval_da_l63 import DEFAULT_OBS_INTERVAL, climatology, make_dataset, score
from evaluation.neural_inference import load_model
from evaluation.ictm_sampler import ictm_sample
from evaluation.sda_sampler import sda_guided_sample

BASE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(BASE, "experiments")
OUT_DIR = os.path.join(EXP, "l63_da_table2")
def checkpoints(prefix, ckpt_root=None, ckpt_suffix="", variant=None):
    def paths(m):
        d = os.path.join(EXP, f"{prefix}_{m}" + ("" if m.startswith(("mmnet", "unrolling")) else "_monaiM"))
        return os.path.join(d, "checkpoints", "stage1_best.ckpt"), os.path.join(d, "resolved_config.yaml")
    if ckpt_root is not None:
        def paths(m):
            d = os.path.join(ckpt_root, f"L63_{'mmnet' if m == 'mmnet_unet' else m}{ckpt_suffix}")
            return os.path.join(d, "checkpoints", "stage1_best.ckpt"), os.path.join(d, "resolved_config.yaml")
    variants = {m: (os.path.join(EXP, f"L63B50_{m}_seed42", "checkpoints", "stage1_best.ckpt"),
                    os.path.join(EXP, f"L63B50_{m}_seed42", "resolved_config.yaml"))
                for m in ("directunet_interp", "directunet_interp_small", "directunet_shift300")}
    if variant is not None:
        def paths(m):
            d = os.path.join(EXP, f"L63B50_{m}_{variant}_seed42")
            return os.path.join(d, "checkpoints", "stage1_best.ckpt"), os.path.join(d, "resolved_config.yaml")
    return {**variants, **{m: paths(m) for m in ("directunet", "vanillacfm", "sda2", "mmnet", "mmnet_unet", "mmnet_lstm_nobound", "mmnet_unet_nobound", "mmnet_unet_backtrack", "mmnet_phys", "mmnet_physgrad", "unrolling_phys", "unrolling_physgrad", "unrolling", "fdv1", "fdv2", "fdv2phys", "fdv2physgrad")}}


NORM_STATS = os.path.join(EXP, "l63_norm_stats.pt")
METHODS = ("D-Unet", "CFM", "SDA2", "D-Unet+SDA2", "MM-Net", "MM-Net-UNet", "Unrolling", "ICTM",
           "MM-Net-LSTM-nobound", "MM-Net-UNet-nobound", "MM-Net-UNet-backtrack", "MM-Net-Phys", "MM-Net-PhysGrad", "Unrolling-Phys", "Unrolling-PhysGrad", "D-Unet-Interp", "D-Unet-Interp-Small", "D-Unet-Shift300", "FDV1", "FDV2", "FDV2-Phys", "FDV2-PhysGrad",
           "D-Unet+ICTM")
DEFAULT_METHODS = ("D-Unet", "CFM", "SDA2", "D-Unet+SDA2")
NEEDS = {"D-Unet": ("directunet",), "CFM": ("vanillacfm",), "SDA2": ("sda2",),
         "D-Unet+SDA2": ("directunet", "sda2"), "MM-Net": ("mmnet",), "MM-Net-UNet": ("mmnet_unet",),
         "Unrolling": ("unrolling",), "ICTM": ("sda2",),
         "MM-Net-LSTM-nobound": ("mmnet_lstm_nobound",), "MM-Net-UNet-nobound": ("mmnet_unet_nobound",),
         "MM-Net-UNet-backtrack": ("mmnet_unet_backtrack",), "MM-Net-PhysGrad": ("mmnet_physgrad",), "Unrolling-PhysGrad": ("unrolling_physgrad",),
         "MM-Net-Phys": ("mmnet_phys",), "Unrolling-Phys": ("unrolling_phys",),
         "D-Unet-Interp": ("directunet_interp",), "D-Unet-Interp-Small": ("directunet_interp_small",),
         "D-Unet-Shift300": ("directunet_shift300",),
         "FDV1": ("fdv1",), "FDV2": ("fdv2",), "FDV2-Phys": ("fdv2phys",), "FDV2-PhysGrad": ("fdv2physgrad",),
         "D-Unet+ICTM": ("directunet", "sda2")}
SINGLE_PASS = {"MM-Net": "mmnet", "MM-Net-UNet": "mmnet_unet", "Unrolling": "unrolling",
               "MM-Net-LSTM-nobound": "mmnet_lstm_nobound", "MM-Net-UNet-nobound": "mmnet_unet_nobound",
               "MM-Net-UNet-backtrack": "mmnet_unet_backtrack", "MM-Net-PhysGrad": "mmnet_physgrad", "Unrolling-PhysGrad": "unrolling_physgrad",
               "MM-Net-Phys": "mmnet_phys", "Unrolling-Phys": "unrolling_phys",
               "D-Unet-Interp": "directunet_interp", "D-Unet-Interp-Small": "directunet_interp_small",
               "D-Unet-Shift300": "directunet_shift300",
               "FDV1": "fdv1", "FDV2": "fdv2", "FDV2-Phys": "fdv2phys", "FDV2-PhysGrad": "fdv2physgrad"}
GW_GRID = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0]
ICTM_LAM_GRID = [1e5, 1e6, 1e7]
ICTM_LR_GRID = [1e-2, 3e-2, 1e-1]
HYBRID_ICTM_LAM_GRID = [1e5, 1e6]
ICTM_USE_TRACE = False
ICTM_VAL_MEMBERS = 4
ICTM_TEST_MEMBERS = 8
ICTM_STEPS = 100
HYBRID_TAU0_GRID = [0.1, 0.3, 0.5]
HYBRID_GW_GRID = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
R_VAR = 0.5
N_OUTER = 10


def make_batch(windows, device, stats):
    states = torch.stack([w["true_state"] for w in windows]).to(device)
    obs = torch.stack([w["obs"] for w in windows]).to(device)
    mask = torch.stack([w["obs_mask"] for w in windows]).to(device)
    forcing = torch.stack([w["forcing_corrupted"] for w in windows]).to(device)
    params = torch.tensor([[w["sigma"], w["rho"], w["beta"], w.get("c1", 1.0)] for w in windows],
                          dtype=torch.float32, device=device)
    s, o = normalize(states, stats), normalize(obs, stats)
    return FlowMatchingBatch(s, o, mask, forcing, params=params, true_params=params)


def sample(method, models, batch, n_members, gw=None, tau0=None, lam=None, lr=None):
    if method in ("ICTM", "D-Unet+ICTM"):
        with torch.no_grad():
            mean_est = models["directunet"](batch) if method == "D-Unet+ICTM" else None
        x, _ = ictm_sample(models["sda2"], batch, lam=lam, lr=lr, n_steps=ICTM_STEPS, n_members=n_members,
                          use_trace=ICTM_USE_TRACE, mean_estimate=mean_est, tau0=tau0 if tau0 is not None else 0.0)
        return x.unsqueeze(-1) if x.dim() == 3 else x
    with torch.no_grad():
        if method == "D-Unet":
            return models["directunet"](batch).unsqueeze(-1)
        if method in SINGLE_PASS:
            return models[SINGLE_PASS[method]](batch).unsqueeze(-1)
        if method == "CFM":
            return torch.stack([models["vanillacfm"].sample(batch, N_outer=N_OUTER) for _ in range(n_members)], -1)
        mean_est = models["directunet"](batch) if method == "D-Unet+SDA2" else None
    x, _ = sda_guided_sample(models["sda2"], batch, R_VAR, N_outer=N_OUTER, guidance_weight=gw,
                             n_members=n_members,
                             mean_estimate=mean_est, tau0=tau0 if tau0 is not None else 0.0)
    return x.unsqueeze(-1) if x.dim() == 3 else x


def run(method, models, ds, device, stats, n_members, batch_size, gw=None, tau0=None, lam=None, lr=None, seed=0):
    torch.manual_seed(seed)
    members, truths = [], []
    for i in range(0, len(ds), batch_size):
        windows = [ds[j] for j in range(i, min(i + batch_size, len(ds)))]
        batch = make_batch(windows, device, stats)
        out = denormalize(sample(method, models, batch, n_members, gw, tau0, lam, lr).movedim(-1, 1).cpu(), stats)
        members.append(out.numpy())
        truths.append(torch.stack([w["true_state"] for w in windows]).numpy())
    members = np.concatenate(members).astype(np.float64)
    res = {"traj": members.mean(1), "truth": np.concatenate(truths).astype(np.float64)}
    if members.shape[1] > 1:
        res["members"], res["var"] = members, members.var(1, ddof=1)
    return res


def val_rmse(res):
    e = np.sqrt(((res["traj"] - res["truth"]) ** 2).mean(axis=(0, 1))).mean()
    return float(e) if np.isfinite(e) else float("inf")


def main():
    p = argparse.ArgumentParser(description="L63 neural schemes: EV / CRPSS / SS (Table 2 columns)")
    p.add_argument("--cases", nargs="+", default=["s0", "s1"], choices=["s0", "s1"])
    p.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS), choices=list(METHODS))
    p.add_argument("--obs-interval", type=int, default=DEFAULT_OBS_INTERVAL)
    p.add_argument("--num-test", type=int, default=200)
    p.add_argument("--num-val", type=int, default=50)
    p.add_argument("--n-members", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--exp-prefix", default=None, help="experiment prefix (default L63B, or L63B20 for obs interval 20)")
    p.add_argument("--ckpt-root", default=None,
                   help="evaluate the l63_models/ default-config runs trained under this folder (L63_<model><suffix>/); "
                        "'mmnet_unet' maps to L63_mmnet")
    p.add_argument("--ckpt-suffix", default="_seed42")
    p.add_argument("--variant", default=None, help="load EXP/L63B50_<model>_<variant>_seed42 checkpoints (e.g. shift300)")
    p.add_argument("--sda2-variant", default=None,
                   help="load the sda2 prior from EXP/L63B50_sda2_<variant>_seed42 (e.g. condbias); other models unchanged")
    p.add_argument("--out", default=OUT_DIR)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = load_norm_stats(NORM_STATS)
    needed = {k for m in a.methods for k in NEEDS[m]}
    ckpts = checkpoints(a.exp_prefix or ("L63B" if a.obs_interval == 10 else f"L63B{a.obs_interval}"),
                        a.ckpt_root, a.ckpt_suffix, a.variant)
    if a.sda2_variant:
        d = os.path.join(EXP, f"L63B50_sda2_{a.sda2_variant}_seed42")
        ckpts["sda2"] = (os.path.join(d, "checkpoints", "stage1_best.ckpt"), os.path.join(d, "resolved_config.yaml"))
    models = {k: load_model(c, cfg, device=device)[0] for k, (c, cfg) in ckpts.items() if k in needed}
    print(f"loaded models: {sorted(models)}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"table2_l63_neural_obs{a.obs_interval}.json")
    results = json.load(open(path)) if os.path.exists(path) else {}

    val = {c: make_dataset(c, 99, a.num_val, a.obs_interval) for c in a.cases}
    test = {c: make_dataset(c, 123 if c == "s0" else 131, a.num_test, a.obs_interval) for c in a.cases}
    clim = {c: climatology(np.stack([w["true_state"].numpy() for w in test[c].windows])) for c in a.cases}

    def tune(method, case, grid_keys, grids, n_members=None):
        trace = {}
        for combo in itertools.product(*grids):
            kw = dict(zip(grid_keys, combo))
            r = val_rmse(run(method, models, val[case], device, stats, n_members or a.n_members, a.batch_size, **kw))
            trace[combo] = r
            print(f"    tune {method}/{case} {kw}: val ensemble-mean RMSE {r:.4f}", flush=True)
        best = min(trace, key=trace.get)
        return dict(zip(grid_keys, best)), {"/".join(map(str, k)): v for k, v in trace.items()}

    for method in a.methods:
        for c in a.cases:
            hp, trace = {}, None
            if method == "SDA2":
                hp, trace = tune(method, c, ["gw"], [GW_GRID])
            elif method == "D-Unet+SDA2":
                hp, trace = tune(method, c, ["tau0", "gw"], [HYBRID_TAU0_GRID, HYBRID_GW_GRID])
            elif method == "ICTM":
                hp, trace = tune(method, c, ["lam", "lr"], [ICTM_LAM_GRID, ICTM_LR_GRID], ICTM_VAL_MEMBERS)
            elif method == "D-Unet+ICTM":
                hp, trace = tune(method, c, ["tau0", "lam", "lr"], [HYBRID_TAU0_GRID, HYBRID_ICTM_LAM_GRID, ICTM_LR_GRID],
                                 ICTM_VAL_MEMBERS)
            t0 = time.time()
            n = ICTM_TEST_MEMBERS if method in ("ICTM", "D-Unet+ICTM") else 1 if method == "D-Unet" or method in SINGLE_PASS else a.n_members
            res = run(method, models, test[c], device, stats, n, a.batch_size, **hp)
            row = score(res, *clim[c])
            row.update(hyperparameters=hp, tuning=trace, obs_interval=a.obs_interval, seconds=time.time() - t0)
            results.setdefault(c, {})[method] = row
            print(f"  {c.upper()} {method:<12} RMSE {row['rmse']:.3f} EV {row['ev']:.3f} "
                  f"CRPSS {row.get('crpss', row.get('mae_skill')):.3f} SS {row.get('ss', float('nan')):.2f} {hp}", flush=True)
            json.dump(results, open(path, "w"), indent=2)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
