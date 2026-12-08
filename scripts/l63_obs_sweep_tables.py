import glob
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "l63_obs_sweep")
INTERVALS = (10, 20, 50, 100)
GROUPS = (("Data assimilation", ("ETKF", "EnKF", "ETKS", "Strong-4DVar", "Weak-4DVar")),
          ("Neural", ("D-Unet", "CFM", "SDA2", "D-Unet+SDA2", "MM-Net", "MM-Net-UNet", "Unrolling")))
LABEL = {"MM-Net": "MM-Net (LSTM)", "Unrolling": "Unrolling (UNet update)"}
METRICS = (("rmse", "RMSE", "min"), ("ev", "EV", "max"), ("crpss", "CRPSS", "max"), ("ss", "SS", "one"))


def load():
    R = {}
    for f in glob.glob(os.path.join(OUT, "obs*_*.json")):
        n = int(os.path.basename(f)[3:].split("_")[0])
        for case, splits in json.load(open(f)).items():
            for split, methods in splits.items():
                for m, row in methods.items():
                    R[(n, case, split, m)] = row
    return R


def best(R, n, case, split, key, mode):
    vals = {m: R[(n, case, split, m)][key] for _, ms in GROUPS for m in ms if key in R.get((n, case, split, m), {})}
    if not vals:
        return None
    score = {"min": lambda v: v, "max": lambda v: -v, "one": lambda v: abs(v - 1.0)}[mode]
    return min(vals, key=lambda m: score(vals[m]))


def table(R, n, case, splits):
    head = ["method"] + [f"{s} {lab}" if len(splits) > 1 else lab for s in splits for _, lab, _ in METRICS]
    lines = ["| " + " | ".join(head) + " |", "|:--|" + "--:|" * (len(head) - 1)]
    bests = {(s, k): best(R, n, case, s, k, mode) for s in splits for k, _, mode in METRICS}
    for gname, methods in GROUPS:
        lines.append("| *" + gname + "* |" + " |" * (len(head) - 1))
        for m in methods:
            cells = []
            for s in splits:
                row = R.get((n, case, s, m), {})
                for k, _, _ in METRICS:
                    v = row.get(k)
                    txt = "–" if v is None else f"{v:.3f}"
                    cells.append(f"**{txt}**" if v is not None and bests[(s, k)] == m else txt)
            lines.append(f"| {LABEL.get(m, m)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    R = load()
    splits = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("test",)
    out = ["# L63 obs-count sweep: RMSE, EV, CRPSS, SS", "",
           "Window = 300 steps, observed every `interval` steps. Best per column in bold (SS: closest to 1). "
           "CRPSS / SS exist only for ensemble methods; `–` = deterministic or not run.", ""]
    for case in ("s0", "s1"):
        for n in INTERVALS:
            out += [f"## {case.upper()} - obs every {n} steps ({300 // n} obs per window)", "", table(R, n, case, splits), ""]
    text = "\n".join(out)
    path = os.path.join(OUT, "results_" + "_".join(splits) + ".md")
    open(path, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
