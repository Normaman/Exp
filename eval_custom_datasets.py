"""
Run AdaIR on paired low-light datasets and report IQA metrics.

Default datasets:
  /home/ecust/project/data/SDDSPR_val/dark -> /home/ecust/project/data/SDDSPR_val/gt
  /home/ecust/project/data/spacecraft_ds/dark -> /home/ecust/project/data/spacecraft_ds/gt

Example:
  python eval_custom_datasets.py --ckpt ckpt/adair5d.ckpt --cuda 0

Optional dependencies for all requested metrics:
  pip install pyiqa lpips scikit-image
"""

import argparse
import csv
import importlib
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
FR_METRICS = ("psnr", "ssim", "lpips", "unique")
NR_METRICS = ("nima", "tres", "hyperiqa", "niqe", "brisque")
ALL_METRICS = FR_METRICS + NR_METRICS


def crop_img(image: np.ndarray, base: int = 16) -> np.ndarray:
    h, w = image.shape[:2]
    crop_h = h % base
    crop_w = w % base
    top = crop_h // 2
    left = crop_w // 2
    return image[top : h - crop_h + top, left : w - crop_w + left]


def center_crop_pair(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    h = min(a.shape[-2], b.shape[-2])
    w = min(a.shape[-1], b.shape[-1])
    return a[..., :h, :w], b[..., :h, :w]


def image_to_tensor(path: Path, crop_base: int = 16) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    array = np.asarray(image).astype(np.float32) / 255.0
    array = crop_img(array, crop_base)
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    array = tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(array)


def iter_images(root: Path) -> List[Path]:
    if root.is_file() and root.suffix.lower() in IMAGE_EXTENSIONS:
        return [root]
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def find_gt(input_path: Path, input_root: Path, gt_root: Path) -> Optional[Path]:
    rel = input_path.relative_to(input_root)
    direct = gt_root / rel
    if direct.exists():
        return direct

    stem_matches = sorted(
        p for p in gt_root.rglob("*") if p.is_file() and p.stem == input_path.stem
    )
    return stem_matches[0] if stem_matches else None


def import_adair(model_module: str):
    module = importlib.import_module(model_module)
    return getattr(module, "AdaIR")


def strip_checkpoint_state(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if "state_dict" in state:
        state = state["state_dict"]

    cleaned = {}
    for key, value in state.items():
        if key.startswith("net."):
            key = key[4:]
        if key.startswith("_") or key.startswith("loss_fn"):
            continue
        cleaned[key] = value
    return cleaned


def load_model(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    AdaIR = import_adair(args.model_module)
    model = AdaIR(decoder=True).to(device)
    checkpoint = torch.load(args.ckpt, map_location="cpu")
    state_dict = strip_checkpoint_state(checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Missing keys ignored: {len(missing)}")
    if unexpected:
        print(f"Unexpected keys ignored: {len(unexpected)}")
    model.eval()
    return model


def metric_to_float(value) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().mean().cpu())
    return float(np.asarray(value).mean())


class MetricRunner:
    def __init__(self, names: Sequence[str], device: torch.device):
        self.names = tuple(name.lower() for name in names)
        self.device = device
        self.skimage_metrics = None
        self.pyiqa = None
        self.pyiqa_metrics = {}
        self.lpips_fallback = None

        if "psnr" in self.names or "ssim" in self.names:
            try:
                from skimage.metrics import peak_signal_noise_ratio, structural_similarity

                self.skimage_metrics = (peak_signal_noise_ratio, structural_similarity)
            except Exception as exc:
                raise RuntimeError(
                    "PSNR/SSIM require scikit-image. Install with: pip install scikit-image"
                ) from exc

        pyiqa_names = [m for m in self.names if m not in ("psnr", "ssim")]
        if pyiqa_names:
            try:
                import pyiqa

                self.pyiqa = pyiqa
                for name in pyiqa_names:
                    self.pyiqa_metrics[name] = pyiqa.create_metric(
                        name, as_loss=False, device=device
                    )
            except Exception as exc:
                if "lpips" in pyiqa_names:
                    self.lpips_fallback = self._make_lpips_fallback(device)
                    for name in pyiqa_names:
                        if name != "lpips":
                            raise RuntimeError(
                                f"Metric '{name}' requires pyiqa. Install with: pip install pyiqa"
                            ) from exc
                else:
                    raise RuntimeError(
                        "Requested no-reference/IQA metrics require pyiqa. "
                        "Install with: pip install pyiqa"
                    ) from exc

    @staticmethod
    def _make_lpips_fallback(device: torch.device):
        try:
            import lpips

            model = lpips.LPIPS(net="alex").to(device)
            model.eval()
            return model
        except Exception as exc:
            raise RuntimeError(
                "LPIPS requires either pyiqa or lpips. Install with: pip install pyiqa lpips"
            ) from exc

    def compute(self, restored: torch.Tensor, gt: torch.Tensor) -> Dict[str, float]:
        restored, gt = center_crop_pair(restored.clamp(0, 1), gt.clamp(0, 1))
        results = {}

        if "psnr" in self.names or "ssim" in self.names:
            psnr_fn, ssim_fn = self.skimage_metrics
            out_np = restored.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
            gt_np = gt.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
            if "psnr" in self.names:
                results["psnr"] = float(psnr_fn(gt_np, out_np, data_range=1.0))
            if "ssim" in self.names:
                results["ssim"] = float(
                    ssim_fn(gt_np, out_np, data_range=1.0, channel_axis=-1)
                )

        for name, metric in self.pyiqa_metrics.items():
            with torch.no_grad():
                try:
                    value = metric(restored, gt)
                except TypeError:
                    value = metric(restored)
            results[name] = metric_to_float(value)

        if self.lpips_fallback is not None:
            with torch.no_grad():
                results["lpips"] = metric_to_float(
                    self.lpips_fallback(restored * 2 - 1, gt * 2 - 1)
                )

        return results


def parse_dataset(spec: str, data_root: Path) -> Tuple[str, Path, Path]:
    parts = spec.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "Dataset spec must be name:input_subdir:gt_subdir"
        )
    name, input_part, gt_part = parts
    root = Path(name)
    if not root.is_absolute():
        root = data_root / root
    return name, root / input_part, root / gt_part


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: Sequence[Dict[str, object]], metric_names: Sequence[str]) -> Dict[str, float]:
    summary = {}
    for metric in metric_names:
        values = [
            float(row[metric])
            for row in rows
            if row.get(metric) not in (None, "", "nan")
        ]
        summary[metric] = float(np.mean(values)) if values else float("nan")
    return summary


@torch.no_grad()
def evaluate_dataset(
    model: torch.nn.Module,
    metric_runner: MetricRunner,
    dataset_name: str,
    input_root: Path,
    gt_root: Path,
    output_root: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    files = iter_images(input_root)
    if args.max_images:
        files = files[: args.max_images]
    if not files:
        raise FileNotFoundError(f"No images found in {input_root}")

    result_dir = output_root / dataset_name / "restored"
    result_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    skipped = 0

    for input_path in tqdm(files, desc=dataset_name):
        gt_path = find_gt(input_path, input_root, gt_root)
        if gt_path is None:
            skipped += 1
            print(f"Skip without GT: {input_path}")
            continue

        degraded = image_to_tensor(input_path, args.crop_base).to(device)
        gt = image_to_tensor(gt_path, args.crop_base).to(device)
        restored = model(degraded).clamp(0, 1)
        gt, restored = center_crop_pair(gt, restored)

        out_rel = input_path.relative_to(input_root).with_suffix(".png")
        out_path = result_dir / out_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tensor_to_image(restored).save(out_path)

        metric_values = metric_runner.compute(restored, gt)
        row = {
            "dataset": dataset_name,
            "input": str(input_path),
            "gt": str(gt_path),
            "restored": str(out_path),
        }
        row.update(metric_values)
        rows.append(row)

    summary = {
        "dataset": dataset_name,
        "num_images": len(rows),
        "num_skipped": skipped,
    }
    summary.update(summarize(rows, metric_runner.names))
    return rows, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate AdaIR on SDDSPR and Spacecraft-DS with FR/NR IQA metrics."
    )
    parser.add_argument("--data-root", type=Path, default=Path("/home/ecust/project/data"))
    parser.add_argument(
        "--dataset",
        action="append",
        default=["SDDSPR_val:dark:gt", "spacecraft_ds:dark:gt"],
        help="Dataset spec: name_or_abs_root:input_subdir:gt_subdir. Repeatable.",
    )
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt/adair5d.ckpt"))
    parser.add_argument("--output", type=Path, default=Path("AdaIR_metric_results"))
    parser.add_argument("--model-module", default="net.model_original")
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--crop-base", type=int, default=16)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(ALL_METRICS),
        choices=list(ALL_METRICS),
        help="Metrics to compute.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.cpu:
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. Use --cpu or run in your GPU env.")
        torch.cuda.set_device(args.cuda)
        device = torch.device(f"cuda:{args.cuda}")

    model = load_model(args, device)
    metric_runner = MetricRunner(args.metrics, device)

    all_rows = []
    summaries = []
    for spec in args.dataset:
        dataset_name, input_root, gt_root = parse_dataset(spec, args.data_root)
        print(f"Evaluating {dataset_name}: {input_root} -> {gt_root}")
        rows, summary = evaluate_dataset(
            model, metric_runner, dataset_name, input_root, gt_root, args.output, device, args
        )
        all_rows.extend(rows)
        summaries.append(summary)

        fields = ["dataset", "input", "gt", "restored"] + list(metric_runner.names)
        write_csv(args.output / dataset_name / "per_image_metrics.csv", rows, fields)

    summary_fields = ["dataset", "num_images", "num_skipped"] + list(metric_runner.names)
    write_csv(args.output / "summary_metrics.csv", summaries, summary_fields)
    write_csv(
        args.output / "all_per_image_metrics.csv",
        all_rows,
        ["dataset", "input", "gt", "restored"] + list(metric_runner.names),
    )

    print("\nSummary")
    for summary in summaries:
        metrics = ", ".join(
            f"{name}={summary[name]:.6g}" for name in metric_runner.names
        )
        print(
            f"{summary['dataset']}: n={summary['num_images']}, "
            f"skipped={summary['num_skipped']}, {metrics}"
        )
    print(f"\nSaved results to: {args.output}")


if __name__ == "__main__":
    main()
