"""Render measured audit summaries; never run models or invent missing data."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--experts", type=Path, required=True)
    args = parser.parse_args()
    structure_path = args.structure / "structure_correlations.png"
    expert_path = args.experts / "expert_oracle_headroom.png"
    if structure_path.exists() or expert_path.exists():
        raise FileExistsError("Preserve existing figures; choose new report destinations")
    table = rows(args.structure / "structure_summary.csv")
    tasks = ("denoise_15", "denoise_25", "denoise_50", "derain")
    figure, axis = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for offset, metric, color, label in ((-.18, "raw_rho", "#8b9dad", "Raw association"),
                                         (.18, "controlled_rho", "#3266a8", "Controlling severity / GT structure")):
        selected = [next(r for r in table if r["task"] == task and r["metric"] == metric) for task in tasks]
        means = np.array([float(r["mean"]) for r in selected])
        low = means - np.array([float(r["ci95_low"]) for r in selected])
        high = np.array([float(r["ci95_high"]) for r in selected]) - means
        axis.bar(np.arange(4) + offset, means, .34, yerr=np.array([low, high]), capsize=3, color=color, label=label)
    axis.axhline(0, color="black", linewidth=.8)
    axis.set_xticks(np.arange(4), ["Noise15", "Noise25", "Noise50", "Rain"])
    axis.set_ylabel("Mean within-image rank correlation (scene-bootstrap95% CI)")
    axis.set_title("HOG distortion vs restoration MSE: association, NOT causation")
    axis.set_ylim(-1, 1)
    axis.legend(loc="upper left", fontsize=8)
    figure.savefig(structure_path, dpi=180)
    plt.close(figure)

    table = [r for r in rows(args.experts / "expert_summary.csv") if r["scope"] == "family"]
    figure, axis = plt.subplots(figsize=(8, 4.4), layout="constrained")
    x = np.arange(len(table))
    for offset, key, color, label in ((-.18, "oracle_minus_current", "#8b9dad", "Oracle - current router"),
                                      (.18, "oracle_minus_best_fixed", "#3266a8", "Oracle - best fixed pair")):
        axis.bar(x + offset, [1000 * float(r[key]) for r in table], .34, color=color, label=label)
    axis.set_xticks(x, [r["name"] for r in table])
    axis.set_ylabel("PSNR headroom (milli-dB; 1 milli-dB = 0.001dB)")
    patch = json.loads((args.experts / "settings.json").read_text())["patch_size"]
    axis.set_title(f"Six fixed-bank Top-2 sets,{patch}px pilot; GT oracle is NOT deployable")
    axis.legend(fontsize=8)
    figure.savefig(expert_path, dpi=180)
    plt.close(figure)
    print(structure_path)
    print(expert_path)


if __name__ == "__main__":
    main()
