"""Cross-case L63 experiment: train on S0 / S1t, evaluate on S0 / S1t, for the DA baselines and the neural models.

S0  = perfect model. S1t = the true system has biased parameters (sigma, rho x (1-0.15), beta x (1+0.15)) while the
given parameters / forcing (used by the DA baselines) stay nominal / corrupted.
"Train" for the DA baselines = tune the inflation / Q on the validation windows of the train case; the filter model itself
(coupling exponent, forcing, parameters) is always the one of the test case.
Neural checkpoints: experiments/L63X_<model>_<train case>_seed42 (see scripts/launch_l63_cross.sh).
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch

import eval_da_l63 as da
import eval_da_l63_4dvar as dv
import eval_neural_l63 as nl
from data.normalization import load_norm_stats
from evaluation.neural_inference import load_model

BASE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(BASE, "experiments")
OUT = os.path.join(EXP, "l63_cross", "eval")
CASES = ("s0", "s1t")
SEEDS = {"s0": 123, "s1t": 131}
CKPT_KEYS = ("directunet", "vanillacfm", "sda2", "mmnet", "mmnet_phys", "mmnet_physgrad", "unrolling", "unrolling_phys",
             "unrolling_physgrad", "fdv1", "fdv2", "fdv2phys", "fdv2physgrad")
NEURAL_METHODS = ("D-Unet", "CFM", "SDA2", "ICTM", "D-Unet+SDA2", "D-Unet+ICTM", "MM-Net", "MM-Net-Phys", "MM-Net-PhysGrad",
                  "Unrolling", "Unrolling-Phys", "Unrolling-PhysGrad", "FDV1", "FDV2", "FDV2-Phys", "FDV2-PhysGrad")
DA_METHODS = ("Strong-4DVar", "Weak-4DVar", "ETKF", "EnKF", "ETKS")


def ckpt_paths(train_case):
    out = {}
    for k in CKPT_KEYS:
        d = os.path.join(EXP, f"L63X_{k}_{train_case}_seed42")
        out[k] = (os.path.join(d, "checkpoints", "stage1_best.ckpt"), os.path.join(d, "resolved_config.yaml"))
    return out


def eval_da(args, device):
    path = os.path.join(args.out, f"cross_da_obs{args.obs_interval}.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    test = {c: da.make_dataset(c, SEEDS[c], args.num_test, args.obs_interval) for c in CASES}
    clim = {c: da.climatology(np.stack([w["true_state"].numpy() for w in test[c].windows])) for c in CASES}
    for tr in args.train_cases:
        val = da.make_dataset(tr, 99, args.num_val, args.obs_interval)
        hps = {}
        for name in DA_METHODS:
            if name in ("ETKF", "EnKF"):
                v, trace = da.tune(name, tr, device, args.batch_size, val, da.INFLATION_GRID, "inflation")
                hps[name] = {"inflation": v, "val_rmse": trace}
            elif name == "ETKS":
                hps[name] = {"inflation": hps["ETKF"]["inflation"], "note": "inflation of the ETKF filter pass"}
            elif name == "Weak-4DVar":
                v, trace = da.tune(name, tr, device, args.batch_size, val, da.Q_GRID, "q_var")
                hps[name] = {"q_var": v, "val_rmse": trace}
            else:
                hps[name] = {}
        for te in args.test_cases:
            for name in DA_METHODS:
                t0 = time.time()
                kw = {k: v for k, v in hps[name].items() if k in ("inflation", "q_var")}
                method = da.make_method(name, te, device, n_members=args.n_members, **kw)
                res = da.run_method(method, test[te], te, device, args.batch_size)
                row = da.score(res, *clim[te])
                row.update(hyperparameters=hps[name], train_case=tr, test_case=te, seconds=time.time() - t0)
                results.setdefault(f"train_{tr}", {}).setdefault(f"test_{te}", {})[name] = row
                print(f"  DA train {tr} -> test {te} {name:<13} RMSE {row['rmse']:.3f} EV {row['ev']:.3f} {kw}", flush=True)
                json.dump(results, open(path, "w"), indent=2)
    print(f"saved {path}")


def eval_da4dvar(args, device):
    """Strong/Weak 4D-Var as in eval_da_l63_4dvar.py (L-BFGS, sub-window cycling): tune the sub-window (and Q) on the
    train-case validation windows, run on the test case's model."""
    path = os.path.join(args.out, f"cross_da4dvar_obs{args.obs_interval}.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    test = {c: da.make_dataset(c, SEEDS[c], args.num_test, args.obs_interval) for c in CASES}
    clim = {c: da.climatology(np.stack([w["true_state"].numpy() for w in test[c].windows])) for c in CASES}
    for tr in args.train_cases:
        val = da.make_dataset(tr, 99, args.num_val, args.obs_interval)
        st = {sw: dv.val_rmse(dv.run(args.procs, val, tr, "strong", sw, 0.0)) for sw in dv.SUBWINDOW_GRID}
        sw_s = min(st, key=st.get)
        wt = {f"{sw}/{q}": dv.val_rmse(dv.run(args.procs, val, tr, "weak", sw, q))
              for sw in dv.SUBWINDOW_GRID for q in da.Q_GRID}
        best = min(wt, key=wt.get)
        sw_w, q_w = int(best.split("/")[0]), float(best.split("/")[1])
        print(f"  train {tr}: strong sub-window {sw_s}; weak sub-window {sw_w} q {q_w}", flush=True)
        for te in args.test_cases:
            for name, mode, sw, q, hp in (("Strong-4DVar", "strong", sw_s, 0.0, {"subwindow": sw_s, "val_rmse": st}),
                                          ("Weak-4DVar", "weak", sw_w, q_w, {"subwindow": sw_w, "q_var": q_w, "val_rmse": wt})):
                t0 = time.time()
                row = da.score(dv.run(args.procs, test[te], te, mode, sw, q), *clim[te])
                row.update(hyperparameters=hp, train_case=tr, test_case=te, seconds=time.time() - t0)
                results.setdefault(f"train_{tr}", {}).setdefault(f"test_{te}", {})[name] = row
                print(f"  4DVar train {tr} -> test {te} {name:<13} RMSE {row['rmse']:.3f} EV {row['ev']:.3f}", flush=True)
                json.dump(results, open(path, "w"), indent=2)
    print(f"saved {path}")


def eval_neural(args, device):
    path = os.path.join(args.out, f"cross_neural_obs{args.obs_interval}.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    stats = load_norm_stats(nl.NORM_STATS)
    test = {c: da.make_dataset(c, SEEDS[c], args.num_test, args.obs_interval) for c in CASES}
    clim = {c: da.climatology(np.stack([w["true_state"].numpy() for w in test[c].windows])) for c in CASES}
    for tr in args.train_cases:
        needed = {k for m in args.methods for k in nl.NEEDS[m]}
        models = {k: load_model(c, cfg, device=device)[0] for k, (c, cfg) in ckpt_paths(tr).items() if k in needed}
        print(f"train {tr}: loaded {sorted(models)}", flush=True)
        val = da.make_dataset(tr, 99, args.num_val, args.obs_interval)

        def tune(method, keys, grids, n_members=None):
            trace = {}
            for combo in itertools.product(*grids):
                kw = dict(zip(keys, combo))
                r = nl.val_rmse(nl.run(method, models, val, device, stats, n_members or args.n_members, args.batch_size, **kw))
                trace[combo] = r
                print(f"    tune {method}/train {tr} {kw}: val RMSE {r:.4f}", flush=True)
            best = min(trace, key=trace.get)
            return dict(zip(keys, best)), {"/".join(map(str, k)): v for k, v in trace.items()}

        for method in args.methods:
            hp, trace = {}, None
            if method == "SDA2":
                hp, trace = tune(method, ["gw"], [nl.GW_GRID])
            elif method == "D-Unet+SDA2":
                hp, trace = tune(method, ["tau0", "gw"], [nl.HYBRID_TAU0_GRID, nl.HYBRID_GW_GRID])
            elif method == "ICTM":
                hp, trace = tune(method, ["lam", "lr"], [nl.ICTM_LAM_GRID, nl.ICTM_LR_GRID], nl.ICTM_VAL_MEMBERS)
            elif method == "D-Unet+ICTM":
                hp, trace = tune(method, ["tau0", "lam", "lr"],
                                 [nl.HYBRID_TAU0_GRID, nl.HYBRID_ICTM_LAM_GRID, nl.ICTM_LR_GRID], nl.ICTM_VAL_MEMBERS)
            for te in args.test_cases:
                t0 = time.time()
                n = (nl.ICTM_TEST_MEMBERS if method in ("ICTM", "D-Unet+ICTM")
                     else 1 if method == "D-Unet" or method in nl.SINGLE_PASS else args.n_members)
                res = nl.run(method, models, test[te], device, stats, n, args.batch_size, **hp)
                row = da.score(res, *clim[te])
                row.update(hyperparameters=hp, tuning=trace, train_case=tr, test_case=te, seconds=time.time() - t0)
                results.setdefault(f"train_{tr}", {}).setdefault(f"test_{te}", {})[method] = row
                print(f"  train {tr} -> test {te} {method:<19} RMSE {row['rmse']:.3f} EV {row['ev']:.3f} "
                      f"CRPSS {row.get('crpss', row.get('mae_skill')):.3f} {hp}", flush=True)
                json.dump(results, open(path, "w"), indent=2)
        del models
        torch.cuda.empty_cache()
    print(f"saved {path}")


def main():
    p = argparse.ArgumentParser(description="L63 cross-case (train S0/S1t x test S0/S1t) evaluation")
    p.add_argument("--family", choices=["da", "da4dvar", "neural"], required=True)
    p.add_argument("--train-cases", nargs="+", default=list(CASES), choices=CASES)
    p.add_argument("--test-cases", nargs="+", default=list(CASES), choices=CASES)
    p.add_argument("--methods", nargs="+", default=list(NEURAL_METHODS), choices=list(NEURAL_METHODS))
    p.add_argument("--obs-interval", type=int, default=50)
    p.add_argument("--num-test", type=int, default=200)
    p.add_argument("--num-val", type=int, default=50)
    p.add_argument("--procs", type=int, default=min(56, os.cpu_count() or 1))
    p.add_argument("--n-members", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--out", default=OUT)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    {"da": eval_da, "da4dvar": eval_da4dvar, "neural": eval_neural}[args.family](args, device)


if __name__ == "__main__":
    main()
