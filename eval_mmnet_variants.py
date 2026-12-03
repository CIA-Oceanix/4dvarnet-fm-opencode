import argparse
import json
import os
import time

import numpy as np
import torch

from data.normalization import load_norm_stats
from eval_da_l63 import DEFAULT_OBS_INTERVAL, climatology, make_dataset, score
from eval_neural_l63 import EXP, NORM_STATS, OUT_DIR, make_batch, run, val_rmse
from evaluation.neural_inference import load_model

VARIANTS = {
    "v0 (step 0.5)": "mmnet_v0",
    "v0 (step 0.25)": "mmnet_v0s025",
    "v0 (step 1.0)": "mmnet_v0s100",
    "v1a (bound only)": "mmnet_v1a",
    "v1b (LSTM, const bound)": "mmnet_v1b",
    "v1 (LSTM + HVP bound)": "mmnet_v1",
    "v1-cos (cosine losses)": "mmnet_v1cos",
}
FIXES = {
    "ref: v0 step 1.0": "mmnet_f_ref",
    "f0: v1a baseline (Rayleigh, detached, g=1)": "mmnet_f0",
    "f1: + hvnorm estimator, warm start": "mmnet_f1",
    "f2: + gradient through bound": "mmnet_f2",
    "f3: + gamma 1.8": "mmnet_f3",
    "f4: + LSTM p (full v1)": "mmnet_f4",
}
FINAL = {
    "m_v0: v0 step 1.0": "mmnet_m_v0",
    "m_v1b: LSTM p, const bound": "mmnet_m_v1b",
    "m_f3: HVP bound only (fixed)": "mmnet_m_f3",
    "m_f4: full v1 (fixed)": "mmnet_m_f4",
    "m_f4g: full v1 + gradient loss": "mmnet_m_f4g",
}
LAM = {
    "lambda=0.1": "mmnet_l_0p1",
    "lambda=0.3": "mmnet_l_0p3",
    "lambda=1": "mmnet_l_1",
    "lambda=3": "mmnet_l_3",
    "lambda=10": "mmnet_l_10",
}
EQ = {
    "m_f4: with 1/2": "mmnet_m_f4",
    "lambda=1 no 1/2 (p params unscaled)": "mmnet_l_1",
    "l_eq: no 1/2, p params halved": "mmnet_l_eq",
}
V0_GROUP = ("v0 (step 0.5)", "v0 (step 0.25)", "v0 (step 1.0)")


def oracle_scale_rmse(traj, truth):
    a = (traj * truth).sum(axis=(1, 2), keepdims=True) / np.maximum((traj ** 2).sum(axis=(1, 2), keepdims=True), 1e-12)
    return float(np.sqrt(((a * traj - truth) ** 2).mean(axis=(0, 1))).mean())


def diagnostics(model, windows, device, stats):
    model.record_diag = True
    with torch.no_grad():
        model(make_batch(windows, device, stats))
    model.record_diag = False
    trace = model.diag["trace"]
    cost = torch.stack([t["cost"] for t in trace]).cpu().numpy()
    steps = cost[1:] <= cost[:-1] * (1 + 1e-6) + 1e-8
    out = {"monotone_step_frac": float(steps.mean()), "monotone_window_frac": float(steps.all(axis=0).mean()),
           "cost_ratio_median": float(np.median(cost[-1] / np.maximum(cost[0], 1e-12))),
           "p_mean": float(np.mean([t["p_mean"] for t in trace[:-1]])),
           "frac_at_p_min": float(np.mean([t["at_min"] for t in trace[:-1]]))}
    if trace[0].get("bar") is not None:
        out["bar_mean"] = float(np.mean([t["bar"].mean().item() for t in trace[:-1]]))
        out["frac_at_bar"] = float(np.mean([t["at_bar"] for t in trace[:-1]]))
    return out


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def write_tables(results, a):
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, f"mmnet_{a.set}_obs{a.obs_interval}")
    if not a.render_only:
        json.dump(results, open(stem + ".json", "w"), indent=2)
    lines = []
    for c in a.cases:
        lines += [f"### {c.upper()} (obs every {a.obs_interval} steps, {a.num_test} test windows)", "",
                  "| Variant | Params | RMSE | EV | CRPSS (= MAE skill) | RMSE (oracle scale) | Val RMSE | Monotone windows | Cost ratio | mean p | at bound | Eval s |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, r in results[c].items():
            label = name if name != "v0-tuned" else f"v0-tuned = {r['selected']}"
            lines.append(f"| {label} | {r['params']} | {fmt(r['rmse'])} | {fmt(r['ev'])} | {fmt(r['mae_skill'])} | "
                         f"{fmt(r['rmse_oracle_scale'])} | {fmt(r['val_rmse'])} | {fmt(r['monotone_window_frac'], 2)} | "
                         f"{fmt(r['cost_ratio_median'])} | {fmt(r['p_mean'])} | {fmt(r.get('frac_at_bar'), 2)} | {fmt(r['eval_seconds'], 1)} |")
        lines.append("")
    open(stem + ".md", "w").write("\n".join(lines))
    print("\n".join(lines))
    print(f"saved {stem}.json/.md")


def main():
    p = argparse.ArgumentParser(description="Evaluate the MM-Net variant ladder on L63")
    p.add_argument("--cases", nargs="+", default=["s0", "s1"])
    p.add_argument("--obs-interval", type=int, default=DEFAULT_OBS_INTERVAL)
    p.add_argument("--num-test", type=int, default=200)
    p.add_argument("--num-val", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--prefix", default="L63B")
    p.add_argument("--set", default="variants", choices=["variants", "fixes", "final", "lam", "eq"])
    p.add_argument("--out", default=OUT_DIR)
    p.add_argument("--render-only", action="store_true", help="rebuild the markdown table from the saved json")
    p.add_argument("--skip", nargs="*", default=[], help="variant directory suffixes to skip, e.g. mmnet_v1cos")
    a = p.parse_args()
    if a.render_only:
        stem = os.path.join(a.out, f"mmnet_{a.set}_obs{a.obs_interval}")
        results = json.load(open(stem + ".json"))
        a.cases = list(results)
        a.num_test = 200
        write_tables(results, a)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = load_norm_stats(NORM_STATS)
    val = {c: make_dataset(c, 99, a.num_val, a.obs_interval) for c in a.cases}
    test = {c: make_dataset(c, 123 if c == "s0" else 131, a.num_test, a.obs_interval) for c in a.cases}
    clim = {c: climatology(np.stack([w["true_state"].numpy() for w in test[c].windows])) for c in a.cases}
    results = {c: {} for c in a.cases}

    variants = {"variants": VARIANTS, "fixes": FIXES, "final": FINAL, "lam": LAM, "eq": EQ}[a.set]
    for name, d in variants.items():
        if d in a.skip:
            continue
        exp = os.path.join(EXP, f"{a.prefix}_{d}")
        ckpt = os.path.join(exp, "checkpoints", "stage1_best.ckpt")
        if not os.path.exists(ckpt):
            print(f"skip {name}: no checkpoint", flush=True)
            continue
        model, _ = load_model(ckpt, os.path.join(exp, "resolved_config.yaml"), device=device)
        n_params = sum(q.numel() for q in model.parameters())
        for c in a.cases:
            t0 = time.time()
            res = run("MM-Net", {"mmnet": model}, test[c], device, stats, 1, a.batch_size)
            row = score(res, *clim[c])
            row["rmse_oracle_scale"] = oracle_scale_rmse(res["traj"], res["truth"])
            row["val_rmse"] = val_rmse(run("MM-Net", {"mmnet": model}, val[c], device, stats, 1, a.batch_size))
            row["eval_seconds"] = time.time() - t0
            row["params"] = n_params
            row.update(diagnostics(model, test[c].windows[:a.batch_size], device, stats))
            results[c][name] = row
            print(f"{c.upper()} {name:<26} RMSE {row['rmse']:.3f} EV {row['ev']:.3f} val {row['val_rmse']:.3f}", flush=True)

    for c in a.cases:
        group = {k: v for k, v in results[c].items() if k in V0_GROUP}
        if group:
            best = min(group, key=lambda k: group[k]["val_rmse"])
            results[c]["v0-tuned"] = dict(group[best], selected=best)

    write_tables(results, a)

if __name__ == "__main__":
    main()
