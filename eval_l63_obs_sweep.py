import argparse
import itertools
import json
import os
import time

import numpy as np
import torch

import eval_da_l63_4dvar as fdv
from data.normalization import load_norm_stats
from eval_da_l63 import (ENS_METHODS, INFLATION_GRID, Q_GRID, climatology, make_dataset, make_method, run_method,
                         score)
from eval_neural_l63 import (GW_GRID, SINGLE_PASS, HYBRID_GW_GRID, HYBRID_TAU0_GRID, NEEDS, NORM_STATS, checkpoints,
                             run, val_rmse)
from evaluation.neural_inference import load_model

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments", "l63_obs_sweep")
SPLIT_SEEDS = {"train": {"s0": 42, "s1": 42}, "val": {"s0": 99, "s1": 99}, "test": {"s0": 123, "s1": 131}}
DA_METHODS = ("ETKF", "EnKF", "ETKS", "Strong-4DVar", "Weak-4DVar")
NEURAL_METHODS = ("D-Unet", "CFM", "SDA2", "D-Unet+SDA2", "MM-Net", "MM-Net-UNet", "4DVarNet", "4DVarNet-V0")


def rmse_of(res):
    e = np.sqrt(((res["traj"] - res["truth"]) ** 2).mean(axis=(0, 1))).mean()
    return float(e) if np.isfinite(e) else float("inf")


def tune_grid(fn, grid):
    trace = {g: fn(g) for g in grid}
    return min(trace, key=trace.get), trace


def load_results(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def save(path, results):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(results, open(path, "w"), indent=2)


def record(results, path, case, split, method, row, hp, interval, seconds):
    row.update(hyperparameters=hp, obs_interval=interval, seconds=seconds)
    results.setdefault(case, {}).setdefault(split, {})[method] = row
    print(f"  obs{interval} {case.upper()} {split:<5} {method:<12} RMSE {row['rmse']:.3f} EV {row['ev']:.3f} "
          f"CRPSS {row.get('crpss', row.get('mae_skill', float('nan'))):.3f} SS {row.get('ss', float('nan')):.2f}", flush=True)
    save(path, results)


def datasets(case, interval, n):
    return {s: make_dataset(case, SPLIT_SEEDS[s][case], n[s], interval) for s in SPLIT_SEEDS}


def clims(ds):
    return {s: climatology(np.stack([w["true_state"].numpy() for w in d.windows])) for s, d in ds.items()}


def eval_da(a, device):
    path = os.path.join(OUT, f"obs{a.obs_interval}_da.json")
    results = load_results(path)
    n = {"train": a.num_train, "val": a.num_val, "test": a.num_test}
    for case in a.cases:
        ds = datasets(case, a.obs_interval, n)
        cl = clims(ds)
        etkf_lam = None
        for name in DA_METHODS:
            if name in results.get(case, {}).get("test", {}):
                continue
            t0 = time.time()
            hp, kw = {}, {}
            if name in ("ETKF", "EnKF"):
                def f(v, name=name):
                    r = rmse_of(run_method(make_method(name, case, device, inflation=v, n_members=a.n_members),
                                           ds["val"], case, device, a.batch_size))
                    print(f"    tune {name}/{case} inflation={v}: val RMSE {r:.4f}", flush=True)
                    return r
                lam, trace = tune_grid(f, INFLATION_GRID)
                hp, kw = {"inflation": lam, "val_rmse": {str(k): v for k, v in trace.items()}}, {"inflation": lam}
                if name == "ETKF":
                    etkf_lam = lam
            elif name == "ETKS":
                lam = etkf_lam or results[case]["test"]["ETKF"]["hyperparameters"]["inflation"]
                hp, kw = {"inflation": lam, "note": "inflation of the ETKF filter pass"}, {"inflation": lam}
            if name in ("Strong-4DVar", "Weak-4DVar"):
                mode = "strong" if name == "Strong-4DVar" else "weak"
                qs = [0.0] if mode == "strong" else Q_GRID
                combos = list(itertools.product(fdv.SUBWINDOW_GRID, qs))

                def g(c, mode=mode):
                    r = fdv.val_rmse(fdv.run(a.procs, ds["val"], case, mode, c[0], c[1]))
                    print(f"    tune {name}/{case} sub-window={c[0]} q={c[1]}: val RMSE {r:.4f}", flush=True)
                    return r
                (sw, q), trace = tune_grid(g, combos)
                hp = {"subwindow": sw, "q_var": q, "val_rmse": {f"{k[0]}/{k[1]}": v for k, v in trace.items()}}
                runner = lambda d: fdv.run(a.procs, d, case, mode, sw, q)  # noqa: E731
            else:
                method = make_method(name, case, device, n_members=a.n_members, **kw)
                runner = lambda d: run_method(method, d, case, device, a.batch_size)  # noqa: E731
            for split in ("train", "val", "test"):
                row = score(runner(ds[split]), *cl[split])
                record(results, path, case, split, name, row, hp, a.obs_interval, time.time() - t0)


def eval_neural(a, device):
    path = os.path.join(OUT, f"obs{a.obs_interval}_neural.json")
    results = load_results(path)
    stats = load_norm_stats(NORM_STATS)
    prefix = "L63B" if a.obs_interval == 10 else f"L63B{a.obs_interval}"
    ckpts = checkpoints(prefix)
    needed = {k for m in a.methods for k in NEEDS[m]}
    models = {k: load_model(c, cfg, device=device)[0] for k, (c, cfg) in ckpts.items() if k in needed}
    n = {"train": a.num_train, "val": a.num_val, "test": a.num_test}
    for case in a.cases:
        ds = datasets(case, a.obs_interval, n)
        cl = clims(ds)
        for method in a.methods:
            if method in results.get(case, {}).get("test", {}):
                continue
            t0 = time.time()
            hp = {}
            if method in ("SDA2", "D-Unet+SDA2"):
                keys, grids = (["gw"], [GW_GRID]) if method == "SDA2" else (["tau0", "gw"], [HYBRID_TAU0_GRID, HYBRID_GW_GRID])
                trace = {}
                for combo in itertools.product(*grids):
                    r = val_rmse(run(method, models, ds["val"], device, stats, a.n_members, a.batch_size, **dict(zip(keys, combo))))
                    trace[combo] = r
                    print(f"    tune {method}/{case} {dict(zip(keys, combo))}: val RMSE {r:.4f}", flush=True)
                best = min(trace, key=trace.get)
                hp = dict(zip(keys, best))
                hp["val_rmse"] = {"/".join(map(str, k)): v for k, v in trace.items()}
            kw = {k: v for k, v in hp.items() if k in ("gw", "tau0")}
            members = 1 if method == "D-Unet" or method in SINGLE_PASS else a.n_members
            for split in ("train", "val", "test"):
                res = run(method, models, ds[split], device, stats, members, a.batch_size, **kw)
                row = score(res, *cl[split])
                record(results, path, case, split, method, row, hp, a.obs_interval, time.time() - t0)


def main():
    p = argparse.ArgumentParser(description="L63 obs-interval sweep: all methods on train/val/test for S0/S1")
    p.add_argument("--part", choices=["da", "neural"], required=True)
    p.add_argument("--obs-interval", type=int, required=True)
    p.add_argument("--cases", nargs="+", default=["s0", "s1"])
    p.add_argument("--methods", nargs="+", default=list(NEURAL_METHODS), choices=list(NEURAL_METHODS))
    p.add_argument("--num-train", type=int, default=100)
    p.add_argument("--num-val", type=int, default=50)
    p.add_argument("--num-test", type=int, default=200)
    p.add_argument("--n-members", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--procs", type=int, default=12)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (eval_da if a.part == "da" else eval_neural)(a, device)


if __name__ == "__main__":
    main()
