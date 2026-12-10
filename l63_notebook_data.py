import glob
import json
import os

import numpy as np
import torch

from data.normalization import load_norm_stats
from eval_da_l63 import make_dataset, make_method, run_method
from eval_da_l63_4dvar import run as run_variational
from eval_neural_l63 import ICTM_TEST_MEMBERS, NEEDS, NORM_STATS, SINGLE_PASS, checkpoints, run as run_neural
from evaluation.neural_inference import load_model
from l63_reconstructions import COMMITTED_TABLE_DIR, TABLE_DIR, TEST_SEED, cache_path, table_path

BASE = os.path.dirname(os.path.abspath(__file__))
MMNET_EXP = os.path.join(BASE, "experiments", "L63B_mmnet_m_f4")
OBS_INTERVAL = int(os.environ.get("L63_OBS_INTERVAL", 50))
NUM_WINDOWS = 200
EXP = os.path.join(BASE, "experiments")
PREFIX = "L63B" if OBS_INTERVAL == 10 else f"L63B{OBS_INTERVAL}"
NEURAL_OTHERS = ("D-Unet", "CFM", "SDA2", "D-Unet+SDA2", "ICTM", "D-Unet+ICTM", "MM-Net", "MM-Net-UNet", "MM-Net-LSTM-nobound",
                 "MM-Net-UNet-nobound", "MM-Net-UNet-backtrack", "MM-Net-Phys", "MM-Net-PhysGrad", "Unrolling", "Unrolling-Phys", "Unrolling-PhysGrad", "FDV1", "FDV2", "FDV2-Phys", "FDV2-PhysGrad")
HYPER_KEYS = ("gw", "tau0", "lam", "lr")
VARIANT = os.environ.get("L63_VARIANT", "shift300") or None
RUN_ROOT = os.environ.get("L63_RUN_ROOT", f"experiments/l63_{VARIANT}_all" if VARIANT else "experiments/l63_default") or None
if RUN_ROOT and not os.path.isabs(RUN_ROOT):
    RUN_ROOT = os.path.join(BASE, RUN_ROOT)
RUN_SUFFIX = os.environ.get("L63_RUN_SUFFIX", "_seed42")
CACHE_DIR = os.path.join(RUN_ROOT, "eval", "notebook_cache") if RUN_ROOT else TABLE_DIR
if RUN_ROOT:
    os.makedirs(CACHE_DIR, exist_ok=True)


def load_rows():
    """{case: {method: result row}} for the current OBS_INTERVAL; later (newer) files override earlier ones."""
    if RUN_ROOT:
        rows = {}
        for kind in ("da", "neural"):
            f = os.path.join(RUN_ROOT, "eval", f"table2_l63_{kind}_obs{OBS_INTERVAL}.json")
            if os.path.exists(f):
                for c, ms in json.load(open(f)).items():
                    rows.setdefault(c, {}).update(ms)
        return rows
    if OBS_INTERVAL == 10:
        rows = {}
        for f in ("da", "neural", "4dvar"):
            for c, ms in json.load(open(table_path(f"table2_l63_{f}_obs10.json"))).items():
                rows.setdefault(c, {}).update(ms)
        return rows
    rows = {}
    sweep = [os.path.join(EXP, "l63_obs_sweep", f"obs{OBS_INTERVAL}_{k}.json") for k in ("da", "neural")]
    for f in sweep:
        if os.path.exists(f):
            for c, splits in json.load(open(f)).items():
                rows.setdefault(c, {}).update(splits["test"])
    extra = glob.glob(os.path.join(EXP, "**", f"table2_l63_neural_obs{OBS_INTERVAL}.json"), recursive=True)
    for f in sorted(extra, key=os.path.getmtime):
        if "l63_phys_prov" in f:
            continue
        for c, ms in json.load(open(f)).items():
            rows.setdefault(c, {}).update(ms)
    return rows


def notebook_cache_path(case):
    return os.path.join(CACHE_DIR, f"notebook_trajs_obs{OBS_INTERVAL}_{case}.npz")


def part_path(case, name):
    return os.path.join(CACHE_DIR, f"notebook_part_obs{OBS_INTERVAL}_{case}_{name}.npy")


def compute_part(case, name, procs=16, batch_size=50, seed=0):
    path = part_path(case, name)
    if os.path.exists(path):
        return np.load(path)
    ds = make_dataset(case, TEST_SEED[case], NUM_WINDOWS, OBS_INTERVAL)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_rows()
    if name in ("Strong-4DVar", "Weak-4DVar"):
        var = rows[case][name]["hyperparameters"]
        if "subwindow" in var:
            mode, q = ("strong", 0.0) if name == "Strong-4DVar" else ("weak", var["q_var"])
            traj = run_variational(procs, ds, case, mode, var["subwindow"], q)["traj"]
        else:
            m = make_method(name, case, device, q_var=var.get("q_var", 0.05))
            traj = run_method(m, ds, case, device, batch_size)["traj"]
    elif name in ("ETKF", "EnKF", "ETKS"):
        da = rows[case][name]["hyperparameters"]
        torch.manual_seed(seed)
        m = make_method(name, case, device, inflation=da["inflation"], n_members=30)
        traj = run_method(m, ds, case, device, batch_size)["traj"]
    elif name in NEURAL_OTHERS and not (OBS_INTERVAL == 10 and name == "MM-Net"):
        hp = {k: v for k, v in rows[case][name].get("hyperparameters", {}).items() if k in HYPER_KEYS}
        stats = load_norm_stats(NORM_STATS)
        ckpts = checkpoints(PREFIX, RUN_ROOT, RUN_SUFFIX, variant=VARIANT)
        models = {k: load_model(ckpts[k][0], ckpts[k][1], device=device)[0] for k in NEEDS[name]}
        n_members = ICTM_TEST_MEMBERS if name in ("ICTM", "D-Unet+ICTM") else 1 if name == "D-Unet" or name in SINGLE_PASS else 30
        traj = run_neural(name, models, ds, device, stats, n_members, batch_size, seed=seed, **hp)["traj"]
    elif name == "MM-Net":
        stats = load_norm_stats(NORM_STATS)
        model, _ = load_model(os.path.join(MMNET_EXP, "checkpoints", "stage1_best.ckpt"),
                              os.path.join(MMNET_EXP, "resolved_config.yaml"), device=device)
        traj = run_neural("MM-Net", {"mmnet": model}, ds, device, stats, 1, batch_size, seed=seed)["traj"]
    else:
        raise ValueError(name)
    traj = traj.astype(np.float32)
    np.save(path, traj)
    return traj


DA_COMPUTED = ("Strong-4DVar", "Weak-4DVar", "ETKF", "EnKF", "ETKS")


def run_methods():
    """Neural methods of the run folder with a finished checkpoint and an evaluation row in every case."""
    ckpts = checkpoints(PREFIX, RUN_ROOT, RUN_SUFFIX, variant=VARIANT)
    rows = load_rows()
    return tuple(m for m in NEURAL_OTHERS
                 if all(os.path.exists(ckpts[k][0]) for k in NEEDS[m]) and all(m in rows.get(c, {}) for c in ("s0", "s1")))


COMPUTED = DA_COMPUTED + (run_methods() if RUN_ROOT else
                          ("SDA2", "D-Unet+SDA2", "MM-Net") if OBS_INTERVAL == 10 else NEURAL_OTHERS)


def build(case, force=False, compute=False):
    path = notebook_cache_path(case)
    if os.path.exists(path) and not force:
        return dict(np.load(path))
    missing = [n for n in COMPUTED if not os.path.exists(part_path(case, n))]
    partial = bool(missing) and not compute and bool(RUN_ROOT)
    if partial:
        print(f"{case}: skipping methods whose cache parts are not built yet: {missing}")
    elif missing and not compute:
        raise FileNotFoundError(
            f"{case}: cache parts missing for {missing}; run `python l63_notebook_data.py {case}` first (slow, not done in the notebook; run folder: {RUN_ROOT or 'old L63B* checkpoints'})")
    if OBS_INTERVAL == 10:
        recon = np.load(cache_path(case, OBS_INTERVAL))
        out = {"truth": recon["truth"], "obs": recon["obs"]}
        for name in ("D-Unet", "CFM"):
            out[f"mean_{name}"] = recon[f"members_{name}"].mean(1)
    else:
        ds = make_dataset(case, TEST_SEED[case], NUM_WINDOWS, OBS_INTERVAL)
        out = {"truth": np.stack([ds[i]["true_state"].numpy() for i in range(len(ds))]),
               "obs": np.stack([ds[i]["obs"].numpy() for i in range(len(ds))])}
    for name in COMPUTED:
        if partial and name in missing:
            continue
        out[f"mean_{name}"] = compute_part(case, name)
    out = {k: v.astype(np.float32) for k, v in out.items()}
    if not partial:
        np.savez(path, **out)
    return out


if __name__ == "__main__":
    import sys
    case = sys.argv[1]
    if len(sys.argv) > 2:
        for n in sys.argv[2:]:
            compute_part(case, n)
            print(case, n, "done", flush=True)
    else:
        r = build(case, compute=True)
        print(case, {k: v.shape for k, v in r.items()}, flush=True)
