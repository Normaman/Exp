"""Visualize the existing official, CRUR-v4 and partial CRUR-v5 results."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = PROJECT_ROOT / "experiment_results/original/official-adair5d-quick"
DEFAULT_V4 = (
    PROJECT_ROOT
    / "experiment_results/crur_v4/official-crur-v4-haar-frozen-24-seed20260909-quick"
)
DEFAULT_V5 = (
    PROJECT_ROOT
    / "experiment_results/crur_v5/official-crur-v5-hierarchical-frozen-30-seed20260909-quick"
)
DEFAULT_V5_LOG = (
    PROJECT_ROOT
    / "experiment_logs/official-crur-v5-hierarchical-frozen-30-seed20260909/version_0/metrics.csv"
)

DATASET_LABELS = {
    "enhance_lol": "LOL-v1",
    "denoise_bsd68_sigma15": "BSD68 σ=15",
    "denoise_bsd68_sigma25": "BSD68 σ=25",
    "denoise_bsd68_sigma50": "BSD68 σ=50",
    "derain_rain100l": "Rain100L",
}
COLORS = {"Official": "#697386", "CRUR-v4": "#57a0d3", "CRUR-v5 e17": "#e76f51"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def summary_map(directory: Path) -> dict[str, dict[str, str]]:
    return {
        row["dataset"]: row
        for row in read_rows(directory / "summary_metrics.csv")
        if row["dataset"] != "macro_average"
    }


def per_image_map(directory: Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["dataset"], row["input"]): row
        for row in read_rows(directory / "per_image_metrics.csv")
    }


def finish_figure(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"saved {path}")


def plot_metric_comparison(
    baseline_dir: Path, v4_dir: Path, v5_dir: Path, output_dir: Path
) -> None:
    summaries = {
        "Official": summary_map(baseline_dir),
        "CRUR-v4": summary_map(v4_dir),
        "CRUR-v5 e17": summary_map(v5_dir),
    }
    datasets = list(DATASET_LABELS)
    labels = [DATASET_LABELS[name] for name in datasets]
    x = np.arange(len(datasets))
    width = 0.25
    figure, axes = plt.subplots(3, 1, figsize=(12, 12), constrained_layout=True)

    for offset, (model_name, rows) in zip((-width, 0.0, width), summaries.items()):
        values = [float(rows[name]["psnr"]) for name in datasets]
        axes[0].bar(
            x + offset,
            values,
            width,
            label=model_name,
            color=COLORS[model_name],
        )
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].set_title("Standard-test PSNR (CRUR-v5 checkpoint: epoch 17)")
    axes[0].legend(ncol=3)

    baseline = summaries["Official"]
    for offset, model_name in ((-width / 2, "CRUR-v4"), (width / 2, "CRUR-v5 e17")):
        deltas = [
            float(summaries[model_name][name]["psnr"])
            - float(baseline[name]["psnr"])
            for name in datasets
        ]
        bars = axes[1].bar(
            x + offset,
            deltas,
            width,
            label=model_name,
            color=COLORS[model_name],
        )
        axes[1].bar_label(bars, fmt="%+.4f", fontsize=8, padding=2)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("ΔPSNR vs Official (dB)")
    axes[1].legend(ncol=2)

    for offset, model_name in ((-width / 2, "CRUR-v4"), (width / 2, "CRUR-v5 e17")):
        deltas = [
            float(summaries[model_name][name]["ssim"])
            - float(baseline[name]["ssim"])
            for name in datasets
        ]
        axes[2].bar(
            x + offset,
            np.asarray(deltas) * 1000,
            width,
            label=model_name,
            color=COLORS[model_name],
        )
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_ylabel("ΔSSIM vs Official (×10⁻³)")
    axes[2].set_xlabel("Dataset")
    axes[2].legend(ncol=2)

    for axis in axes:
        axis.set_xticks(x, labels)
        axis.grid(axis="y", alpha=0.2)
    finish_figure(figure, output_dir / "metric_comparison.png")


def epoch_rows(log_path: Path) -> list[dict[str, str]]:
    return [row for row in read_rows(log_path) if row.get("train_loss_epoch")]


def values(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.asarray(
        [float(row[key]) if row.get(key) not in (None, "") else np.nan for row in rows]
    )


def add_training_stages(axis: plt.Axes) -> None:
    axis.axvspan(-0.5, 11.5, color="#8ecae6", alpha=0.10, label="specialists")
    axis.axvspan(11.5, 16.5, color="#ffb703", alpha=0.10, label="router")
    axis.axvspan(16.5, 29.5, color="#90be6d", alpha=0.10, label="joint")
    axis.axvline(11.5, color="#777", linestyle="--", linewidth=0.8)
    axis.axvline(16.5, color="#777", linestyle="--", linewidth=0.8)
    axis.grid(alpha=0.2)


def plot_training_dynamics(log_path: Path, output_dir: Path) -> None:
    rows = epoch_rows(log_path)
    epochs = values(rows, "epoch")
    figure, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    task_keys = {
        "denoise σ15": "train_l1_denoise_15",
        "denoise σ25": "train_l1_denoise_25",
        "denoise σ50": "train_l1_denoise_50",
        "derain": "train_l1_derain",
        "dehaze": "train_l1_dehaze",
        "deblur": "train_l1_deblur",
        "enhance": "train_l1_enhance",
    }
    for label, key in task_keys.items():
        axes[0, 0].plot(epochs, values(rows, key), marker="o", markersize=2, label=label)
    axes[0, 0].set_title("Per-task training L1")
    axes[0, 0].set_ylabel("L1")
    axes[0, 0].legend(ncol=2, fontsize=8)

    axes[0, 1].plot(
        epochs, values(rows, "utility_oracle_gain") * 1e4, label="oracle gain"
    )
    axes[0, 1].axhline(
        (0.02 / 255.0) * 1e4,
        color="black",
        linestyle=":",
        label="minimum useful gain",
    )
    axes[0, 1].set_title("Counterfactual expert potential")
    axes[0, 1].set_ylabel("Normalized L1 gain (×10⁻⁴)")
    useful_axis = axes[0, 1].twinx()
    useful_axis.plot(
        epochs,
        values(rows, "utility_useful_fraction") * 100,
        color="#e76f51",
        label="useful fraction",
    )
    useful_axis.set_ylabel("Useful pixels (%)")
    axes[0, 1].legend(loc="upper left", fontsize=8)
    useful_axis.legend(loc="upper right", fontsize=8)

    axes[1, 0].plot(
        epochs,
        values(rows, "utility_global_route_accuracy") * 100,
        label="global family accuracy",
    )
    axes[1, 0].plot(
        epochs,
        values(rows, "utility_route_accuracy") * 100,
        label="local utility accuracy",
    )
    axes[1, 0].set_title("Hierarchical routing accuracy")
    axes[1, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].set_ylim(0, 100)
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].plot(
        epochs,
        values(rows, "utility_task_leakage") * 1e4,
        label="off-task leakage",
        color="#d62828",
    )
    axes[1, 1].set_title("Cross-task expert leakage")
    axes[1, 1].set_ylabel("Mean correction magnitude (×10⁻⁴)")
    axes[1, 1].legend(fontsize=8)

    for axis in axes.flat:
        add_training_stages(axis)
        axis.set_xlabel("Epoch")
    finish_figure(figure, output_dir / "training_dynamics_v5_epoch17.png")


def plot_routing_dynamics(log_path: Path, output_dir: Path) -> None:
    rows = epoch_rows(log_path)
    epochs = values(rows, "epoch")
    expert_names = ("identity", "denoise", "derain", "dehaze", "deblur", "enhance")
    colors = ("#adb5bd", "#457b9d", "#e63946", "#f4a261", "#6a4c93", "#2a9d8f")
    figure, axes = plt.subplots(2, 1, figsize=(13, 8), constrained_layout=True)
    for axis, prefix, title in (
        (axes[0], "utility_route_load_", "Predicted local route load"),
        (axes[1], "utility_oracle_load_", "Counterfactual oracle load"),
    ):
        loads = np.vstack([values(rows, prefix + name) for name in expert_names]) * 100
        axis.stackplot(epochs, loads, labels=expert_names, colors=colors, alpha=0.85)
        axis.set_title(title)
        axis.set_ylabel("Pixel load (%)")
        axis.set_ylim(0, 100)
        add_training_stages(axis)
    axes[1].set_xlabel("Epoch")
    axes[0].legend(ncol=6, loc="upper center", fontsize=8)
    finish_figure(figure, output_dir / "routing_dynamics_v5_epoch17.png")


def crop_array(image: np.ndarray, base: int = 16) -> np.ndarray:
    height, width = image.shape[:2]
    crop_h, crop_w = height % base, width % base
    top, left = crop_h // 2, crop_w // 2
    return image[top : height - crop_h + top, left : width - crop_w + left]


def load_rgb(path: str | Path) -> np.ndarray:
    return crop_array(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0)


def deterministic_noise(clean: np.ndarray, sigma: int, key: str) -> np.ndarray:
    digest = hashlib.sha256(f"0:{sigma}:{key}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    noisy = clean * 255.0 + rng.standard_normal(clean.shape) * sigma
    return np.clip(noisy, 0, 255).astype(np.uint8).astype(np.float32) / 255.0


def selected_examples(
    dataset: str,
    baseline: dict[tuple[str, str], dict[str, str]],
    candidate: dict[tuple[str, str], dict[str, str]],
) -> list[tuple[str, dict[str, str], float]]:
    ranked = []
    for key, row in candidate.items():
        if key[0] != dataset or key not in baseline:
            continue
        delta = float(row["psnr"]) - float(baseline[key]["psnr"])
        ranked.append((row["input"], row, delta))
    ranked.sort(key=lambda item: item[2])
    indices = (len(ranked) - 1, len(ranked) // 2, 0)
    labels = ("best", "median", "worst")
    return [(labels[i], ranked[index][1], ranked[index][2]) for i, index in enumerate(indices)]


def qualitative_comparison(
    dataset: str,
    baseline_dir: Path,
    v4_dir: Path,
    v5_dir: Path,
    output_dir: Path,
) -> None:
    baseline = per_image_map(baseline_dir)
    v4 = per_image_map(v4_dir)
    v5 = per_image_map(v5_dir)
    examples = selected_examples(dataset, baseline, v5)
    columns = (
        "Degraded input",
        "Official AdaIR",
        "CRUR-v4",
        "CRUR-v5 e17",
        "Ground truth",
        "Official error",
        "V5 error",
    )
    figure, axes = plt.subplots(3, len(columns), figsize=(22, 10), constrained_layout=True)

    for row_index, (rank, v5_row, delta) in enumerate(examples):
        key = (dataset, v5_row["input"])
        target = load_rgb(v5_row["target"])
        if dataset.startswith("denoise_"):
            sigma = int(dataset.rsplit("sigma", 1)[1])
            degraded = deterministic_noise(target, sigma, Path(v5_row["input"]).name)
        else:
            degraded = load_rgb(v5_row["input"])
        official = load_rgb(baseline[key]["restored"])
        restored_v4 = load_rgb(v4[key]["restored"])
        restored_v5 = load_rgb(v5_row["restored"])
        height = min(image.shape[0] for image in (target, degraded, official, restored_v4, restored_v5))
        width = min(image.shape[1] for image in (target, degraded, official, restored_v4, restored_v5))
        target, degraded, official, restored_v4, restored_v5 = (
            image[:height, :width]
            for image in (target, degraded, official, restored_v4, restored_v5)
        )
        official_error = np.abs(official - target).mean(axis=2)
        v5_error = np.abs(restored_v5 - target).mean(axis=2)
        vmax = max(float(np.percentile(official_error, 99)), float(np.percentile(v5_error, 99)), 1e-4)
        panels = (degraded, official, restored_v4, restored_v5, target)
        for column, image in enumerate(panels):
            axes[row_index, column].imshow(np.clip(image, 0, 1))
        axes[row_index, 5].imshow(official_error, cmap="inferno", vmin=0, vmax=vmax)
        axes[row_index, 6].imshow(v5_error, cmap="inferno", vmin=0, vmax=vmax)
        filename = Path(v5_row["input"]).name
        axes[row_index, 0].set_ylabel(
            f"{rank}: {filename}\nΔPSNR={delta:+.4f} dB", fontsize=9
        )
        for column in range(len(columns)):
            axes[row_index, column].set_xticks([])
            axes[row_index, column].set_yticks([])
    for column, title in enumerate(columns):
        axes[0, column].set_title(title)
    figure.suptitle(
        f"{DATASET_LABELS[dataset]}: matched qualitative comparison (partial v5, epoch 17)",
        fontsize=14,
    )
    finish_figure(figure, output_dir / f"qualitative_{dataset}.png")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--v4", type=Path, default=DEFAULT_V4)
    parser.add_argument("--v5", type=Path, default=DEFAULT_V5)
    parser.add_argument("--v5-log", type=Path, default=DEFAULT_V5_LOG)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiment_visualizations/crur_v5_epoch17",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    for directory in (args.baseline, args.v4, args.v5):
        if not (directory / "summary_metrics.csv").is_file():
            raise FileNotFoundError(directory / "summary_metrics.csv")
    if not args.v5_log.is_file():
        raise FileNotFoundError(args.v5_log)

    plot_metric_comparison(args.baseline, args.v4, args.v5, args.output_dir)
    plot_training_dynamics(args.v5_log, args.output_dir)
    plot_routing_dynamics(args.v5_log, args.output_dir)
    for dataset in (
        "enhance_lol",
        "denoise_bsd68_sigma50",
        "derain_rain100l",
    ):
        qualitative_comparison(
            dataset, args.baseline, args.v4, args.v5, args.output_dir
        )


if __name__ == "__main__":
    main()
