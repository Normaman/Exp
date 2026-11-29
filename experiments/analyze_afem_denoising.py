"""Read-only analysis of existing AdaIR/AFEM results; no network inference.

Create scientific comparison figures from saved PNG arrays, never generated
restoration imagery. Global scores come from original floating-point CSVs;
ROI/error/region measurements explicitly use quantized saved PNGs.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from evaluate_experiment import load_rgb, deterministic_noise
from utils.evaluation_progress import atomic_json

ROOT = Path(__file__).resolve().parents[1]
DATASET = "denoise_bsd68_sigma25"
RELATIVE = {
    "official": "frequency_validation_suite/freq-expert-ablation1-ampfix/best_decoder_latent_frequency_test/evaluations/original_exact/official--denoise_bsd68_sigma25",
    "soft_tksa40": "soft_tksa_epoch40_test_20261025/evaluations/cart_ablation_soft_tksa_soft/standard-full",
    "source": "star_encoder_selected/star-transfer-selected-v1/evaluations/cart_ablation_star_encoder_transfer_l2_joint/l2_joint-best-epoch025-full-test",
    "afem16": "bottleneck_afem/bottleneck-afem-v1/evaluations/cart_ablation_bottleneck_afem_rfem_afem/rfem_afem-last-epoch016-full-test",
    "afem26": "bottleneck_afem_continue/bottleneck-afem-high-lr-20ep-v1/evaluations/cart_ablation_bottleneck_afem_rfem_afem/rfem_afem-best-cum026-plus010-full-test",
    "afem36": "bottleneck_afem_continue/bottleneck-afem-high-lr-20ep-v1/evaluations/cart_ablation_bottleneck_afem_rfem_afem/rfem_afem-last-cum036-plus020-full-test",
}
LABELS = {"official": "Official AdaIR", "soft_tksa40": "Soft + TKSA (40)",
          "source": "Before AFEM / Star25", "afem16": "RFEM+AFEM (16)",
          "afem26": "RFEM+AFEM (26, val-best)", "afem36": "RFEM+AFEM (36, last)"}


def read_runs():
    runs, manifests = {}, {}
    protocol_fields = ("data_root", "seed", "crop_base", "rgb", "amp", "source_sha256")
    for key, relative in RELATIVE.items():
        folder = ROOT / "experiment_results" / relative
        manifest = json.loads((folder / "evaluation_manifest.json").read_text())
        if manifest["max_images"] or 25 not in manifest["denoise_sigmas"]:
            raise RuntimeError(f"Expected complete sigma25 evaluation: {folder}")
        if key != "official":
            for field in protocol_fields:
                if manifest[field] != manifests["official"][field]:
                    raise RuntimeError(f"Denoising protocol differs: {key}: {field}")
        # Only deblur may be tiled. Tasks/inventory hashes can differ because
        # official contains only noise, whereas other runs also test other tasks.
        if manifest["tile_size"] and (not manifest["tile_tasks"] or "denoise" in manifest["tile_tasks"]):
            raise RuntimeError("Denoising must use whole-image inference")
        records = [r for r in csv.DictReader((folder / "per_image_metrics.csv").open()) if r["dataset"] == DATASET]
        run = {Path(r["input"]).name: r for r in records}
        if len(run) != 68 or len(records) != 68:
            raise RuntimeError(f"Expected 68 unique noise images: {key}")
        if key != "official":
            if set(run) != set(runs["official"]):
                raise RuntimeError("Noise image sets differ")
            for name, r in run.items():
                if r["target"] != runs["official"][name]["target"]:
                    raise RuntimeError("Ground truth identities differ")
        for r in run.values():
            if not Path(r["restored"]).is_file() or not Path(r["target"]).is_file():
                raise FileNotFoundError(r)
        runs[key], manifests[key] = run, manifest
    return runs, manifests


def averages(run):
    return {metric: float(np.mean([float(r[metric]) for r in run.values()])) for metric in ("psnr", "ssim")}


def gradients(image):
    gy, gx = np.gradient(image.mean(-1))
    return np.sqrt(gy * gy + gx * gx)


def roi_from_gt(gt, size=80):
    """GT-only highest gradient-energy grid window; not chosen to favor a model."""
    h, w = gt.shape[:2]
    size = min(size, h, w)
    energy = gradients(gt)
    ys = sorted(set([*range(0, h - size + 1, 16), h - size]))
    xs = sorted(set([*range(0, w - size + 1, 16), w - size]))
    _, top, left = max((energy[y:y+size, x:x+size].mean(), y, x) for y in ys for x in xs)
    return int(top), int(left), size


def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.


def case_figure(name, selection, runs, output):
    gt = load_rgb(Path(runs["official"][name]["target"]))
    noisy = deterministic_noise(gt, 25, name, 0).astype(np.float32) / 255.
    gt = gt.astype(np.float32) / 255.
    keys = ("gt", "noisy", "official", "source", "afem26", "afem36")
    images = {"gt": gt, "noisy": noisy, **{key: rgb(runs[key][name]["restored"]) for key in keys[2:]}}
    if any(im.shape != gt.shape for im in images.values()):
        raise RuntimeError("Image shape/crop mismatch")
    y, x, size = roi_from_gt(gt)
    fig, axes = plt.subplots(3, 6, figsize=(18, 9.6), constrained_layout=True)
    for j, key in enumerate(keys):
        im = images[key]
        label = {"gt": "GT", "noisy": "Noisy input (sigma25)"}.get(key, LABELS.get(key))
        if key in runs:
            r = runs[key][name]
            label += f"\n{float(r['psnr']):.4f} dB / {float(r['ssim']):.6f}"
        axes[0, j].imshow(im, interpolation="nearest")
        axes[0, j].add_patch(Rectangle((x, y), size, size, fill=False, edgecolor="#ff9000", linewidth=1.2))
        axes[0, j].set_title(label, fontsize=10)
        crop = im[y:y+size, x:x+size]
        axes[1, j].imshow(crop, interpolation="nearest")
        axes[1, j].set_title("Identical GT-selected ROI", fontsize=9)
        err = np.abs(crop - gt[y:y+size, x:x+size]).mean(-1) * 255
        axes[2, j].imshow(err, cmap="magma", vmin=0, vmax=24, interpolation="nearest")
        axes[2, j].set_title(f"ROI abs error; MAE={err.mean():.3f}/255", fontsize=9)
        for i in range(3):
            axes[i, j].axis("off")
    change = float(runs["afem26"][name]["psnr"]) - float(runs["source"][name]["psnr"])
    fig.suptitle(f"BSD68 {name}: {selection}; AFEM26 - before AFEM = {change:+.5f} dB\n"
                 "Actual saved RGB PNGs; no smoothing/sharpening. Error colors fixed at 0..24/255. "
                 "Global scores: original float CSV; ROI errors: quantized PNGs.", fontsize=11)
    path = output / f"case_{selection}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return dict(image=name, selection=selection, path=str(path), roi=dict(top=y, left=x, size=size),
                delta_psnr_afem26_vs_source=change)


def interventions():
    records = []
    roots = [ROOT / "experiment_results/bottleneck_afem/bottleneck-afem-v1/rfem_afem",
             ROOT / "experiment_results/bottleneck_afem_continue/bottleneck-afem-high-lr-20ep-v1/rfem_afem"]
    for root in roots:
        for path in sorted(root.glob("interventions-*.json")):
            rows = json.loads(path.read_text())["records"]
            grouped = defaultdict(list)
            for r in rows:
                if r["task"] == "denoise_25" and "delta_psnr" in r:
                    grouped[r["mode"]].append(r)
            for mode, items in grouped.items():
                records.append(dict(epoch=int(path.stem.rsplit("-", 1)[-1]), mode=mode, n=len(items),
                    mean_delta_psnr=float(np.mean([r["delta_psnr"] for r in items])),
                    mean_output_change_rms=float(np.mean([r["output_change_rms"] for r in items])),
                    source=str(path)))
    return records


def region_analysis(runs):
    totals = defaultdict(list)
    for name in sorted(runs["official"]):
        gt = load_rgb(Path(runs["official"][name]["target"])).astype(np.float32) / 255.
        energy = gradients(gt)
        lower, upper = np.quantile(energy, [.25, .75])
        masks = {"flat_bottom25": energy <= lower, "structure_top25": energy > upper}
        for key in runs:
            im = rgb(runs[key][name]["restored"])
            err = ((im - gt) ** 2).mean(-1)
            gy, gx = np.gradient(im - gt, axis=(0, 1))
            grad_err = (gy * gy + gx * gx).mean(-1)
            for region, mask in masks.items():
                if mask.any():
                    totals[key, region, "mse"].append(float(err[mask].mean()))
                    totals[key, region, "gradient_mse"].append(float(grad_err[mask].mean()))
    return [dict(arm=k, region=r, metric=m, mean=float(np.mean(v)), n=len(v)) for (k, r, m), v in totals.items()]


def overview(runs, audit, output):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    keys = list(runs)
    scores = [averages(runs[k])["psnr"] for k in keys]
    colors = ["#73839c", "#508cc5", "#508cc5", "#df9b43", "#bc6dd0", "#bc6dd0"]
    axes[0, 0].bar(np.arange(len(keys)), np.array(scores) - 31.34, bottom=31.34, color=colors)
    axes[0, 0].set_xticks(range(len(keys)), ["Official", "Soft+TKSA40", "Star25", "AFEM16", "AFEM26", "AFEM36"], rotation=22)
    axes[0, 0].set_ylim(31.34, 31.39)
    axes[0, 0].set_ylabel("PSNR (dB); truncated y-axis")
    axes[0, 0].set_title("BSD68 sigma25, all 68 images; original float metrics")
    for i, s in enumerate(scores):
        axes[0, 0].text(i, s + .0005, f"{s:.4f}", ha="center", fontsize=9)
    names = sorted(runs["source"], key=lambda n: float(runs["afem26"][n]["psnr"]) - float(runs["source"][n]["psnr"]))
    for key, color in (("afem26", "#9a43bd"), ("afem36", "#dd792f")):
        values = [float(runs[key][n]["psnr"]) - float(runs["source"][n]["psnr"]) for n in names]
        axes[0, 1].plot(values, ".-", color=color, linewidth=1, label=LABELS[key])
    axes[0, 1].axhline(0, color="black", linewidth=.8)
    axes[0, 1].set_title("Per-image change vs BEFORE AFEM; not vs official")
    axes[0, 1].set_xlabel("68 images sorted by AFEM26 change")
    axes[0, 1].set_ylabel("Delta PSNR (dB)")
    axes[0, 1].legend(fontsize=8)
    for mode, label in (("bypass_all", "Bypass RFEM+AFEM"), ("bypass_afem", "Bypass AFEM only"),
                        ("flat_groups", "Flatten frequency-group gains"), ("shuffle_gains", "Misalign gain positions")):
        selected = [r for r in audit if r["mode"] == mode]
        axes[1, 0].plot([r["epoch"] for r in selected], [r["mean_delta_psnr"] for r in selected], "o-", label=label)
    axes[1, 0].axhline(0, color="black", linewidth=.8)
    axes[1, 0].set_title("Existing holdout interventions: ONLY 2 noise crops/event")
    axes[1, 0].set_xlabel("AFEM training epoch (high LR begins after16)")
    axes[1, 0].set_ylabel("Intervention - native PSNR (dB)")
    axes[1, 0].legend(fontsize=7)
    parent = ROOT / "experiment_results/bottleneck_afem/bottleneck-afem-v1/rfem_afem"
    continued = ROOT / "experiment_results/bottleneck_afem_continue/bottleneck-afem-high-lr-20ep-v1/rfem_afem"
    initial = json.loads((parent / "initial_validation.json").read_text())
    history = [(0, initial)]
    for root in (parent, continued):
        history.extend((int(p.stem.rsplit("-", 1)[-1]), json.loads(p.read_text())) for p in root.glob("validation-*.json"))
    history.sort()
    axes[1, 1].plot([e for e, r in history], [r["metrics"]["denoise_25"]["psnr"] for e, r in history], "o-", markersize=3)
    axes[1, 1].axhline(initial["metrics"]["denoise_25"]["psnr"], color="gray", linestyle="--", label="Before AFEM")
    axes[1, 1].axvline(16, color="#ce6532", linestyle=":", label="Raise original-weight LR")
    axes[1, 1].set_title("Separate fixed100 crop validation; NOT BSD68 test")
    axes[1, 1].set_xlabel("AFEM training epoch")
    axes[1, 1].set_ylabel("Crop validation PSNR (dB)")
    axes[1, 1].legend(fontsize=8)
    fig.suptitle("AdaIR improvement history: bottleneck RFEM+AFEM denoising audit\n"
                 "Observed checkpoint differences include continued backbone training; not isolated AFEM causal gains.", fontsize=12)
    fig.savefig(output / "overview.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "visualizations/afem_denoise_audit")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Keep prior evidence intact; choose a new --output: {args.output}")
    runs, manifests = read_runs()
    args.output.mkdir(parents=True)
    audit = interventions()
    summary = {k: averages(run) for k, run in runs.items()}
    pairs = []
    for name in sorted(runs["source"]):
        row = dict(image=name)
        for key in runs:
            row.update({key + "_" + m: float(runs[key][name][m]) for m in ("psnr", "ssim")})
        for key in ("afem16", "afem26", "afem36"):
            row[key + "_delta_vs_source"] = row[key + "_psnr"] - row["source_psnr"]
        pairs.append(row)
    ordered = sorted(pairs, key=lambda r: (r["afem26_delta_vs_source"], r["image"]))
    cases = [case_figure(r["image"], tag, runs, args.output) for r, tag in
             [(ordered[-1], "largest_gain"), (ordered[len(ordered)//2], "median"), (ordered[0], "largest_drop")]]
    overview(runs, audit, args.output)
    regions = region_analysis(runs)
    for filename, rows in (("paired_test_metrics.csv", pairs), ("interventions.csv", audit), ("png_region_metrics.csv", regions)):
        with (args.output / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    atomic_json(args.output / "evidence.json", dict(
        summary=summary, cases=cases, source_runs=RELATIVE, manifests=manifests,
        notes=["No model inference or training; source results and PNGs untouched.",
               "All 68 paired test images, seed0 sigma25, whole-image FP32 RGB, center crop multiple16.",
               "Test-selected extremes illustrate behavior only; never use them for training or checkpoint selection.",
               "ROI selected from GT gradient energy only, same region for all models; no enhancement.",
               "CSV metrics use original float predictions. Error maps/region metrics use quantized saved PNGs.",
               "Interventions use two training-side holdout crops: sensitivity evidence, not population/causal proof.",
               "RFEM+AFEM vs Star25 includes additional all-backbone training; not an AFEM-only ablation."]))
    print(json.dumps(dict(output=str(args.output), summary=summary, cases=cases), indent=2))


if __name__ == "__main__":
    main()
