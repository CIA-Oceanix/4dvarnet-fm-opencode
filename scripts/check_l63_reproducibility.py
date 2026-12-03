"""Quick cross-machine reproducibility check for the L63 experiments (about 2-4 minutes, CPU by default).

  python scripts/check_l63_reproducibility.py --write-reference   # once, on the reference machine
  python scripts/check_l63_reproducibility.py                     # on any other machine

Part 1 regenerates six L63 windows (train / S0 / S1) and compares them with the reference; they should be bit-identical.
Part 2 trains a tiny seeded DirectUNet (8 windows, 10 epochs, CPU) through train.py and compares weights and test RMSE.
Exit code 0 means every check is IDENTICAL or CLOSE.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

REFERENCE = os.path.join(BASE, "l63_results", "reproducibility_reference.json")
CURRENT = os.path.join(BASE, "experiments", "l63_repro_current.json")
EXP_ID = "l63_repro_check"
SEED = 42
DATA_TOL = 1e-4
WEIGHT_TOL = 1e-3
RMSE_REL_TOL = 0.01
OVERRIDES = [
    "data.num_train_windows=8", "data.num_val_windows=2", "data.num_test_windows=2", "data.normalize=false",
    "training.stage1.epochs=10", "training.batch_size=4", f"training.seed={SEED}", f"experiment_id={EXP_ID}",
]


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


def environment() -> Dict[str, Any]:
    return {
        "python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
        "torch": torch.__version__, "numpy": np.__version__, "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_threads": torch.get_num_threads(),
    }


def base_config():
    from hydra import compose, initialize_config_dir
    from data.lorenz63 import Lorenz63Config
    with initialize_config_dir(version_base="1.3", config_dir=os.path.join(BASE, "config")):
        dc = compose(config_name="l63_models/directunet").data
    return Lorenz63Config(
        dt=dc.dt, T_max=dc.T_max, obs_interval=dc.obs_interval, R_var=dc.R_var, B_var=dc.B_var,
        num_windows=dc.num_windows, window_spacing=dc.window_spacing, spinup_steps=dc.spinup_steps, seed=42,
        sigma_true=dc.sigma_true, rho_true=dc.rho_true, beta_true=dc.beta_true, gamma=dc.gamma,
        W_L_bar=dc.W_L_bar, c1=dc.c1, c2=dc.c2, sigma_0=dc.sigma_0, sigma_L=dc.sigma_L,
        tau_eta=dc.tau_eta, sigma_eta=dc.sigma_eta, param_bias=0.0, forcing_state_bias=0.0,
        forcing_coupling=dc.get("forcing_coupling", "linear"),
    )


def data_fingerprint() -> Dict[str, Any]:
    from data.lorenz63 import Lorenz63Config
    from data.random_bias_dataset import RandomBiasLorenz63Dataset
    from data.random_param_dataset import RandomParamLorenz63Dataset
    base = base_config()

    def cfg(**kw: Any) -> Lorenz63Config:
        return Lorenz63Config(**{**base.__dict__, "num_windows": 2, **kw})

    datasets = {
        "train": RandomBiasLorenz63Dataset(cfg(seed=42), param_noise=0.2, bias_mode="random", bias_range=(0.0, 0.2)),
        "test_s0": RandomParamLorenz63Dataset(cfg(seed=123, case=1, param_bias=0.0), param_noise=0.2),
        "test_s1": RandomBiasLorenz63Dataset(
            cfg(seed=131, case=2, param_bias=0.15, forcing_state_bias=0.1, forcing_coupling="quartic"),
            param_noise=0.2, bias_mode="fixed"),
    }
    out: Dict[str, Any] = {}
    for name, ds in datasets.items():
        for i in range(len(ds)):
            w = ds[i]
            state = w["true_state"].numpy()
            observed = w["obs"][w["obs_mask"]].numpy()
            out[f"{name}[{i}]"] = {
                "state_sha256": digest(state), "obs_sha256": digest(observed),
                "state_sample": state[::10].reshape(-1).tolist(), "obs": observed.reshape(-1).tolist(),
            }
    return out


def training_fingerprint(use_gpu: bool) -> Dict[str, Any]:
    exp_dir = os.path.join(BASE, "experiments", f"{EXP_ID}_seed{SEED}")
    shutil.rmtree(exp_dir, ignore_errors=True)
    env = dict(os.environ)
    cmd = [sys.executable, "train.py", "--config-name", "l63_models/directunet", *OVERRIDES]
    if not use_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd.append("++training.accelerator=cpu")
    done = subprocess.run(cmd, cwd=BASE, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"train.py failed:\n{done.stdout[-1500:]}\n{done.stderr[-1500:]}")
    results = json.load(open(os.path.join(exp_dir, "results.json")))
    state = torch.load(os.path.join(exp_dir, "checkpoints", "stage1.pt"), map_location="cpu", weights_only=False)
    weights = torch.cat([state[k].float().flatten() for k in sorted(state)]).numpy()
    shutil.rmtree(exp_dir, ignore_errors=True)
    return {
        "device": "gpu" if use_gpu else "cpu", "n_weights": int(weights.size), "weights_sha256": digest(weights),
        "weights_l2": float(np.linalg.norm(weights)), "weights_sample": weights[:: max(1, weights.size // 64)].tolist(),
        "rmse_s0": float(results["fm_s0"]["mean"]), "rmse_s1": float(results["fm_s1"]["mean"]),
    }


def verdict(identical: bool, diff: float, tol: float) -> str:
    return "IDENTICAL" if identical else "CLOSE" if diff <= tol else "DIFFERENT"


def compare(reference: Dict[str, Any], current: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for name, ref in reference["data"].items():
        cur = current["data"].get(name)
        for key, vals in (("state", "state_sample"), ("obs", "obs")):
            diff = float("inf") if cur is None else float(np.max(np.abs(np.array(ref[vals]) - np.array(cur[vals]))))
            same = cur is not None and ref[f"{key}_sha256"] == cur[f"{key}_sha256"]
            rows.append({"check": f"data {name} {key}", "status": verdict(same, diff, DATA_TOL), "detail": f"max|diff|={diff:.2e}"})
    ref, cur = reference["training"], current["training"]
    diff = float(np.max(np.abs(np.array(ref["weights_sample"]) - np.array(cur["weights_sample"]))))
    rows.append({"check": "training weights", "status": verdict(ref["weights_sha256"] == cur["weights_sha256"], diff, WEIGHT_TOL),
                 "detail": f"max|dW|={diff:.2e}, L2 {ref['weights_l2']:.5f} vs {cur['weights_l2']:.5f}"})
    for key in ("rmse_s0", "rmse_s1"):
        rel = abs(ref[key] - cur[key]) / abs(ref[key])
        rows.append({"check": f"training {key}", "status": verdict(ref[key] == cur[key], rel, RMSE_REL_TOL),
                     "detail": f"{ref[key]:.5f} vs {cur[key]:.5f} (rel {rel:.2e})"})
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description="L63 cross-machine reproducibility check")
    p.add_argument("--write-reference", action="store_true", help="store this machine's result as the reference")
    p.add_argument("--reference", default=REFERENCE)
    p.add_argument("--gpu", action="store_true", help="train on the GPU (default: CPU, the more portable comparison)")
    a = p.parse_args()

    t0 = time.time()
    print("environment:", json.dumps(environment()))
    print("[1/2] regenerating windows ...", flush=True)
    data = data_fingerprint()
    print(f"      done in {time.time() - t0:.0f}s\n[2/2] tiny seeded training ...", flush=True)
    t1 = time.time()
    training = training_fingerprint(a.gpu)
    print(f"      done in {time.time() - t1:.0f}s")
    current = {"environment": environment(), "data": data, "training": training}

    if a.write_reference:
        os.makedirs(os.path.dirname(a.reference), exist_ok=True)
        json.dump(current, open(a.reference, "w"))
        print(f"reference written to {a.reference}")
        return 0

    os.makedirs(os.path.dirname(CURRENT), exist_ok=True)
    json.dump(current, open(CURRENT, "w"))
    if not os.path.exists(a.reference):
        print(f"no reference at {a.reference}; this machine's fingerprint is in {CURRENT}")
        return 1
    reference = json.load(open(a.reference))
    print(f"\nreference machine: {json.dumps(reference['environment'])}\n")
    rows = compare(reference, current)
    for r in rows:
        print(f"  {r['status']:<10} {r['check']:<26} {r['detail']}")
    bad = [r for r in rows if r["status"] == "DIFFERENT"]
    print(f"\n{'FAIL' if bad else 'OK'}: {len(rows) - len(bad)}/{len(rows)} checks identical or close "
          f"(total {time.time() - t0:.0f}s); fingerprint saved in {CURRENT}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
