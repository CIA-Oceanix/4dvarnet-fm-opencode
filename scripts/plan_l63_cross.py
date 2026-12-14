"""Split the 26 cross-case trainings over 4 GPUs on 2 machines (A: 2x RTX A5000, B: 2x RTX 2070, 8 GB).
Greedy longest-first on estimated time = cost / speed. Machine B only gets the light models (memory)."""
import json
import os

COST_H = {"fdv2": 17, "fdv2physgrad": 15, "mmnet": 12, "mmnet_phys": 11, "mmnet_physgrad": 10, "unrolling_physgrad": 10,
          "fdv2phys": 10, "fdv1": 9, "unrolling_phys": 5.8, "unrolling": 5.6, "directunet": 1.7, "vanillacfm": 1.6, "sda2": 1.3}
LIGHT_FOR_B = {"directunet", "vanillacfm", "sda2", "unrolling", "unrolling_phys", "fdv1", "fdv2phys"}
GPUS = {"A0": 1.0, "A1": 1.0, "B0": 0.4, "B1": 0.4}
load = {g: 0.0 for g in GPUS}
jobs = {g: [] for g in GPUS}
for k, c in sorted(((k, c) for k in COST_H for c in ("s0", "s1t")), key=lambda kc: -COST_H[kc[0]]):
    ok = [g for g in GPUS if g[0] == "A" or k in LIGHT_FOR_B]
    g = min(ok, key=lambda g: load[g] + COST_H[k] / GPUS[g])
    load[g] += COST_H[k] / GPUS[g]
    jobs[g].append((k, c))
out = os.path.join(os.path.dirname(__file__), "..", "experiments", "l63_cross")
os.makedirs(out, exist_ok=True)
for g, js in jobs.items():
    with open(os.path.join(out, f"jobs_{g}.txt"), "w") as f:
        f.writelines(f"{k} {c}\n" for k, c in js)
print(json.dumps({g: {"jobs": len(jobs[g]), "serial_hours": round(load[g], 1)} for g in GPUS}))
