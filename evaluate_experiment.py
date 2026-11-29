"""Evaluate an AdaIR experiment on the standard five restoration tasks."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

import torch

from utils.model_factory import MODEL_MODULES, build_model
from utils.evaluation_progress import atomic_json, evaluation_protocol, load_progress, protocol_digest


IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def image_paths(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def crop_array(image: np.ndarray, base: int = 16) -> np.ndarray:
    height, width = image.shape[:2]
    crop_h, crop_w = height % base, width % base
    top, left = crop_h // 2, crop_w // 2
    return image[top : height - crop_h + top, left : width - crop_w + left]


def load_rgb(path: Path) -> np.ndarray:
    return crop_array(np.array(Image.open(path).convert("RGB"), copy=True))


def to_tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
    return (
        torch.from_numpy(np.ascontiguousarray(image))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
        / 255.0
    )


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    tile = min(tile, length)
    stride = tile - overlap
    if stride <= 0:
        raise ValueError("Tile overlap must be smaller than tile size")
    return list(range(0, max(length - tile, 0), stride)) + [length - tile]


def restore(
    model: torch.nn.Module,
    image: torch.Tensor,
    tile_size: int,
    overlap: int,
    tile_batch_size: int = 1,
) -> torch.Tensor:
    if not tile_size:
        return model(image)
    if tile_size % 8:
        raise ValueError("--tile-size must be divisible by 8")
    _, _, height, width = image.shape
    tile = min(tile_size, height, width)
    output = torch.zeros_like(image)
    weight = torch.zeros_like(image)
    positions = [
        (top, left)
        for top in tile_starts(height, tile, overlap)
        for left in tile_starts(width, tile, overlap)
    ]
    if tile_batch_size < 1:
        raise ValueError("--tile-batch-size must be at least 1")
    for start in range(0, len(positions), tile_batch_size):
        batch_positions = positions[start : start + tile_batch_size]
        patches = torch.cat(
            [image[..., top : top + tile, left : left + tile] for top, left in batch_positions],
            dim=0,
        )
        restored_batch = model(patches)
        for index, (top, left) in enumerate(batch_positions):
            restored = restored_batch[index : index + 1]
            output[..., top : top + tile, left : left + tile] += restored
            weight[..., top : top + tile, left : left + tile] += 1
    return output / weight.clamp_min(1)


def clean_state_dict(payload: dict) -> dict[str, torch.Tensor]:
    state = payload.get("state_dict", payload)
    cleaned = {}
    for key, value in state.items():
        if key.startswith("net."):
            key = key[4:]
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod.") :]
        if isinstance(value, torch.Tensor):
            cleaned[key] = value
    return cleaned


def resolve_variant(payload: dict, requested: str) -> str:
    if requested != "auto":
        return requested
    variant = payload.get("hyper_parameters", {}).get("model_variant")
    if variant not in MODEL_MODULES:
        raise ValueError(
            "Checkpoint does not record model_variant; pass --model-variant explicitly"
        )
    return variant


def load_checkpoint(path: Path) -> dict:
    # PyTorch 2.6+ defaults to weights_only=True, while PyTorch 1.x does not
    # accept that keyword. These experiments load trusted local checkpoints.
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def find_target(task: str, input_path: Path, target_dir: Path) -> Path:
    if task == "dehaze":
        stem = input_path.stem.split("_")[0]
        candidates = [target_dir / f"{stem}{suffix}" for suffix in (".png", ".jpg", ".bmp")]
    else:
        candidates = [target_dir / input_path.name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No target for {input_path}")


def deterministic_noise(clean: np.ndarray, sigma: int, key: str, seed: int) -> np.ndarray:
    digest = hashlib.sha256(f"{seed}:{sigma}:{key}".encode()).digest()
    image_seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(image_seed)
    noisy = clean.astype(np.float32) + rng.standard_normal(clean.shape) * sigma
    return np.clip(noisy, 0, 255).astype(np.uint8)


def tensor_to_rgb(tensor: torch.Tensor) -> np.ndarray:
    return tensor.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()


def metrics(restored: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    height = min(restored.shape[0], target.shape[0])
    width = min(restored.shape[1], target.shape[1])
    restored, target = restored[:height, :width], target[:height, :width]
    return (
        float(peak_signal_noise_ratio(target, restored, data_range=1.0)),
        float(structural_similarity(target, restored, data_range=1.0, channel_axis=-1)),
    )


def save_rgb(path: Path, image: np.ndarray, compress_level: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image_uint8 = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(image_uint8, mode="RGB").save(
        path, format="PNG", compress_level=compress_level
    )


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize_rows(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["dataset"]].append(row)
    summary = []
    for dataset, dataset_rows in grouped.items():
        summary.append(
            {
                "dataset": dataset,
                "num_images": len(dataset_rows),
                "psnr": sum(row["psnr"] for row in dataset_rows) / len(dataset_rows),
                "ssim": sum(row["ssim"] for row in dataset_rows) / len(dataset_rows),
            }
        )
    if summary:
        summary.append(
            {
                "dataset": "macro_average",
                "num_images": sum(row["num_images"] for row in summary),
                "psnr": sum(row["psnr"] for row in summary) / len(summary),
                "ssim": sum(row["ssim"] for row in summary) / len(summary),
            }
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="Checkpoint to evaluate (not required with --identity-baseline).",
    )
    parser.add_argument(
        "--identity-baseline",
        action="store_true",
        help="Measure degraded inputs directly against targets without loading a model.",
    )
    parser.add_argument(
        "--model-variant", choices=("auto", *sorted(MODEL_MODULES)), default="auto"
    )
    parser.add_argument("--data-root", type=Path, default=Path("/home/ecust/project/data/test"))
    parser.add_argument("--output-root", type=Path, default=Path("experiment_results"))
    parser.add_argument(
        "--result-name",
        default=None,
        help="Optional result subdirectory name; defaults to the checkpoint stem.",
    )
    parser.add_argument(
        "--tasks", nargs="+", choices=("denoise", "derain", "dehaze", "deblur", "enhance"),
        default=["denoise", "derain", "dehaze", "deblur", "enhance"],
    )
    parser.add_argument("--denoise-sigmas", nargs="+", type=int, default=[15, 25, 50])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--tile-size", type=int, default=0)
    parser.add_argument("--tile-overlap", type=int, default=32)
    parser.add_argument(
        "--tile-tasks",
        nargs="+",
        choices=("denoise", "derain", "dehaze", "deblur", "enhance"),
        default=None,
        help=(
            "Apply tiling only to these tasks. If omitted, --tile-size applies "
            "to every task for backward compatibility."
        ),
    )
    parser.add_argument(
        "--tile-batch-size",
        type=int,
        default=1,
        help="Number of equally sized tiles evaluated per forward pass (default: 1).",
    )
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--resume-evaluation", action="store_true",
                        help="Validate checkpoint/protocol and atomically save/resume per-image progress.")
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Save restored images as lossless PNG files under the result directory.",
    )
    parser.add_argument(
        "--png-compress-level",
        type=int,
        choices=range(10),
        default=1,
        metavar="0-9",
        help="PNG compression level used with --save-images (default: 1, faster).",
    )
    return parser


@torch.inference_mode()
def main() -> None:
    args = build_parser().parse_args()
    if not args.identity_baseline and args.ckpt is None:
        raise ValueError("--ckpt is required unless --identity-baseline is used")
    if args.tile_tasks and not args.tile_size:
        raise ValueError("--tile-tasks requires a non-zero --tile-size")
    device = torch.device("cpu")
    if not args.identity_baseline and not args.cpu:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use --cpu only for a smoke test")
        torch.cuda.set_device(args.cuda)
        device = torch.device(f"cuda:{args.cuda}")

    model = None
    if args.identity_baseline:
        variant = "input_baseline"
    else:
        payload = load_checkpoint(args.ckpt)
        variant = resolve_variant(payload, args.model_variant)
        checkpoint_hparams = payload.get("hyper_parameters", {})
        model = build_model(
            variant, decoder=True,
            num_experts=checkpoint_hparams.get("cart_num_experts", 4),
        ).to(device)
        if variant.startswith("cart_") and checkpoint_hparams.get("model_variant") != variant:
            incompatible = model.load_state_dict(
                clean_state_dict(payload), strict=False
            )
            invalid_missing = [
                key for key in incompatible.missing_keys
                if not key.startswith(model.allowed_missing_from_original())
            ]
            if invalid_missing or incompatible.unexpected_keys:
                raise RuntimeError(
                    "CART checkpoint mismatch: "
                    f"missing={invalid_missing}, "
                    f"unexpected={incompatible.unexpected_keys}"
                )
        else:
            model.load_state_dict(clean_state_dict(payload), strict=True)
        model.eval()

    default_result_name = "standard_test_inputs" if args.identity_baseline else args.ckpt.stem
    result_dir = args.output_root / variant / (args.result_name or default_result_name)
    rows: list[dict] = []
    completed_images = set()
    progress_protocol = None
    if args.resume_evaluation:
        progress_protocol = evaluation_protocol(args, variant)
        rows, completed_images = load_progress(result_dir, progress_protocol)
        if rows:
            print(f"Resuming {len(rows)} verified image metrics and saved PNGs from {result_dir}")
    amp_enabled = args.amp and device.type == "cuda"
    per_image_fields = ["dataset", "input", "target"]
    if args.save_images:
        per_image_fields.append("restored")
    per_image_fields.extend(["psnr", "ssim"])

    def save_progress(completed_dataset: str | None = None) -> list[dict]:
        summary = summarize_rows(rows)
        write_csv(result_dir / "per_image_metrics.csv", rows, per_image_fields)
        write_csv(
            result_dir / "summary_metrics.csv",
            summary,
            ["dataset", "num_images", "psnr", "ssim"],
        )
        if completed_dataset is not None:
            completed = next(
                row for row in summary if row["dataset"] == completed_dataset
            )
            print(
                f"\nCompleted {completed_dataset}: n={completed['num_images']}, "
                f"PSNR={completed['psnr']:.4f}, SSIM={completed['ssim']:.6f}; "
                "metrics updated on disk"
            )
        return summary

    def evaluate_one(
        task: str,
        dataset: str,
        input_path: Path,
        target_path: Path,
        degraded: np.ndarray,
        clean: np.ndarray,
    ):
        if (dataset, str(input_path)) in completed_images:
            return
        clean_rgb = clean.astype(np.float32) / 255.0
        if args.identity_baseline:
            restored_rgb = degraded.astype(np.float32) / 255.0
        else:
            degraded_tensor = to_tensor(degraded, device)
            tile_size = args.tile_size
            if args.tile_tasks is not None and task not in args.tile_tasks:
                tile_size = 0
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                restored = restore(
                    model,
                    degraded_tensor,
                    tile_size,
                    args.tile_overlap,
                    args.tile_batch_size,
                )
            restored_rgb = tensor_to_rgb(restored.float())
        psnr, ssim = metrics(restored_rgb, clean_rgb)
        row = {
            "dataset": dataset,
            "input": str(input_path),
            "target": str(target_path),
            "psnr": psnr,
            "ssim": ssim,
        }
        if args.save_images:
            restored_path = result_dir / "restored_images" / dataset / f"{input_path.stem}.png"
            save_rgb(restored_path, restored_rgb, args.png_compress_level)
            row["restored"] = str(restored_path)
        rows.append(row)
        completed_images.add((dataset, str(input_path)))
        if args.resume_evaluation:
            save_progress()

    paired = {
        "derain": ("derain_rain100l", "derain/Rain100L/input", "derain/Rain100L/target"),
        "enhance": ("enhance_lol", "enhance/lol/input", "enhance/lol/target"),
        "dehaze": ("dehaze_sots", "dehaze/input", "dehaze/target"),
        # Keep the much slower high-resolution GoPro evaluation last.
        "deblur": ("deblur_gopro", "deblur/gopro/input", "deblur/gopro/target"),
    }
    evaluation_order = ("enhance", "denoise", "derain", "dehaze", "deblur")
    for task in evaluation_order:
        if task not in args.tasks:
            continue
        if task == "denoise":
            clean_dir = args.data_root / "denoise/bsd68"
            files = image_paths(clean_dir)
            if args.max_images:
                files = files[: args.max_images]
            for sigma in args.denoise_sigmas:
                dataset = f"denoise_bsd68_sigma{sigma}"
                for clean_path in tqdm(files, desc=dataset):
                    clean = load_rgb(clean_path)
                    degraded = deterministic_noise(clean, sigma, clean_path.name, args.seed)
                    evaluate_one(
                        "denoise", dataset, clean_path, clean_path, degraded, clean
                    )
                save_progress(dataset)
            continue

        dataset, input_relative, target_relative = paired[task]
        input_dir = args.data_root / input_relative
        target_dir = args.data_root / target_relative
        files = image_paths(input_dir)
        if args.max_images:
            files = files[: args.max_images]
        for input_path in tqdm(files, desc=dataset):
            target_path = find_target(task, input_path, target_dir)
            evaluate_one(
                task,
                dataset,
                input_path,
                target_path,
                load_rgb(input_path),
                load_rgb(target_path),
            )
        save_progress(dataset)

    summary = save_progress()
    if progress_protocol is not None:
        atomic_json(result_dir / "evaluation_complete.json",
                    dict(protocol_sha256=protocol_digest(progress_protocol), num_images=len(rows)))
    print(f"\nmodel_variant={variant}")
    for row in summary:
        print(
            f"{row['dataset']}: n={row['num_images']}, "
            f"PSNR={row['psnr']:.4f}, SSIM={row['ssim']:.6f}"
        )
    print(f"Saved metrics to {result_dir}")


if __name__ == "__main__":
    main()
