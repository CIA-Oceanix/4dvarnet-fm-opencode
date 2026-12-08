import json
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "l63_obs_sweep")
INTERVALS = (10, 20, 50, 100)
ORDER = ("ETKF", "EnKF", "ETKS", "Strong-4DVar", "Weak-4DVar", "D-Unet", "CFM", "SDA2", "D-Unet+SDA2", "MM-Net", "MM-Net-UNet", "Unrolling")


def load(n):
    merged = {}
    for part in ("da", "neural"):
        p = os.path.join(OUT, f"obs{n}_{part}.json")
        if os.path.exists(p):
            for case, splits in json.load(open(p)).items():
                for split, methods in splits.items():
                    merged.setdefault(case, {}).setdefault(split, {}).update(methods)
    return merged


def main():
    data = {n: load(n) for n in INTERVALS}
    lines = ["# L63 obs-count sweep (300-step window; obs every `interval` steps => 300/interval obs times)", ""]
    for metric, key in (("RMSE", "rmse"), ("EV", "ev")):
        for case in ("s0", "s1"):
            for split in ("train", "val", "test"):
                lines += [f"## {metric} - {case.upper()} {split}", "",
                          "| method | " + " | ".join(f"int {n} ({300 // n} obs)" for n in INTERVALS) + " |",
                          "|---|" + "---|" * len(INTERVALS)]
                for m in ORDER:
                    cells = [data[n].get(case, {}).get(split, {}).get(m, {}).get(key) for n in INTERVALS]
                    lines.append(f"| {m} | " + " | ".join("-" if c is None else f"{c:.3f}" for c in cells) + " |")
                lines.append("")
    lines += ["## CRPSS / SS (test)", ""]
    for case in ("s0", "s1"):
        for key in ("crpss", "ss"):
            lines += [f"### {case.upper()} {key}", "", "| method | " + " | ".join(str(n) for n in INTERVALS) + " |",
                      "|---|" + "---|" * len(INTERVALS)]
            for m in ORDER:
                cells = [data[n].get(case, {}).get("test", {}).get(m, {}).get(key) for n in INTERVALS]
                lines.append(f"| {m} | " + " | ".join("-" if c is None else f"{c:.3f}" for c in cells) + " |")
            lines.append("")
    path = os.path.join(OUT, "summary.md")
    open(path, "w").write("\n".join(lines))
    print(path)


if __name__ == "__main__":
    main()
