#!/usr/bin/env python3
"""Create a deterministic, paired mini training dataset for AdaIR."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path("/home/ecust/project/data/Train")
DEFAULT_OUTPUT = PROJECT_ROOT / "data_reduced"
DEFAULT_LISTS = PROJECT_ROOT / "data_dir"
IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png"}


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def image_files(path: Path) -> list[Path]:
    return sorted(
        item for item in path.iterdir()
        if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
    )


def haze_parameters(relative_path: str) -> tuple[str, float, float]:
    parts = Path(relative_path).stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected dehaze filename: {relative_path}")
    return parts[0], float(parts[1]), float(parts[2])


def choose_haze_variant(
    candidates: list[str], target_airlight: float, target_beta: float
) -> str:
    return min(
        candidates,
        key=lambda item: (
            abs(haze_parameters(item)[2] - target_beta),
            abs(haze_parameters(item)[1] - target_airlight),
            item,
        ),
    )


def evenly_spaced(items: list[Path], count: int) -> list[Path]:
    if len(items) <= count:
        return items
    indices = [round(i * (len(items) - 1) / (count - 1)) for i in range(count)]
    if len(set(indices)) != count:
        raise RuntimeError(f"Could not choose {count} unique positions from {len(items)} items")
    return [items[index] for index in indices]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--lists", type=Path, default=DEFAULT_LISTS)
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--denoise-bmp", type=int, default=600)
    parser.add_argument("--deblur-per-sequence", type=int, default=20)
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    lists = args.lists.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Source dataset does not exist: {source}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    build_dir = Path(tempfile.mkdtemp(prefix=".data_reduced_build_", dir=output.parent))
    rng = random.Random(args.seed)
    manifest_rows: list[dict[str, str]] = []
    copied_destinations: set[Path] = set()
    copied_bytes = 0

    def copy_image(source_path: Path, relative_destination: Path) -> None:
        nonlocal copied_bytes
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        destination = build_dir / relative_destination
        if destination in copied_destinations:
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination)
        copied_destinations.add(destination)
        copied_bytes += source_path.stat().st_size

    def add_manifest(
        task: str,
        sample_id: str,
        input_source: Path,
        target_source: Path,
        input_relative: Path,
        target_relative: Path,
        selection: str,
    ) -> None:
        manifest_rows.append(
            {
                "task": task,
                "sample_id": sample_id,
                "input_source": str(input_source),
                "target_source": str(target_source),
                "input_relative": input_relative.as_posix(),
                "target_relative": target_relative.as_posix(),
                "selection": selection,
            }
        )

    try:
        # Denoising: keep the entire 400-image JPG source and a seeded BMP sample.
        denoise_source = source / "Denoise"
        denoise_jpg = [p for p in image_files(denoise_source) if p.suffix.lower() in {".jpg", ".jpeg"}]
        denoise_bmp = [p for p in image_files(denoise_source) if p.suffix.lower() == ".bmp"]
        if len(denoise_jpg) != 400:
            raise RuntimeError(f"Expected 400 denoise JPG files, found {len(denoise_jpg)}")
        if len(denoise_bmp) < args.denoise_bmp:
            raise RuntimeError(f"Only {len(denoise_bmp)} denoise BMP files are available")
        selected_bmp = sorted(rng.sample(denoise_bmp, args.denoise_bmp))
        selected_denoise = sorted(denoise_jpg + selected_bmp)
        for source_path in selected_denoise:
            relative = Path("Train/Denoise") / source_path.name
            copy_image(source_path, relative)
            reason = "all_jpg_source" if source_path.suffix.lower() in {".jpg", ".jpeg"} else "seeded_bmp_sample"
            add_manifest("denoise", source_path.stem, source_path, source_path, relative, relative, reason)
        print(f"Denoise: copied {len(selected_denoise)} clean images", flush=True)

        # Deraining: retain all pairs because this task is already small.
        rain_entries = read_lines(lists / "rainy/rainTrain.txt")
        for relative_name in sorted(rain_entries):
            input_source = source / "Derain" / relative_name
            suffix = relative_name.split("rain-")[-1]
            target_source = source / "Derain/gt" / f"norain-{suffix}"
            input_relative = Path("Train/Derain") / relative_name
            target_relative = Path("Train/Derain/gt") / f"norain-{suffix}"
            copy_image(input_source, input_relative)
            copy_image(target_source, target_relative)
            add_manifest(
                "derain", Path(relative_name).stem, input_source, target_source,
                input_relative, target_relative, "retain_all_small_dataset",
            )
        print(f"Derain: copied {len(rain_entries)} pairs", flush=True)

        # Dehazing: cover every available scene with one weak and one strong variant.
        haze_entries = read_lines(lists / "hazy/hazy_outside.txt")
        haze_by_scene: dict[str, list[str]] = defaultdict(list)
        for relative_name in haze_entries:
            scene, _, _ = haze_parameters(relative_name)
            haze_by_scene[scene].append(relative_name)

        scenes = sorted(haze_by_scene)
        rng.shuffle(scenes)
        airlights = [0.8, 0.85, 0.9, 0.95, 1.0]
        weak_betas = [0.04, 0.06, 0.08]
        strong_betas = [0.12, 0.16, 0.20]
        selected_haze: list[str] = []
        haze_targets_copied: set[Path] = set()
        for index, scene in enumerate(scenes):
            candidates = haze_by_scene[scene]
            weak_candidates = [p for p in candidates if haze_parameters(p)[2] <= 0.08]
            strong_candidates = [p for p in candidates if haze_parameters(p)[2] >= 0.12]
            if not weak_candidates or not strong_candidates:
                ordered = sorted(candidates, key=lambda p: (haze_parameters(p)[2], p))
                weak_candidates = weak_candidates or ordered[: max(1, len(ordered) // 2)]
                strong_candidates = strong_candidates or ordered[max(1, len(ordered) // 2) :]
            weak = choose_haze_variant(
                weak_candidates, airlights[index % len(airlights)], weak_betas[index % len(weak_betas)]
            )
            strong = choose_haze_variant(
                strong_candidates,
                airlights[(index + 2) % len(airlights)],
                strong_betas[index % len(strong_betas)],
            )
            for strength, relative_name in (("weak", weak), ("strong", strong)):
                input_source = source / "Dehaze" / relative_name
                target_source = source / "Dehaze/original" / f"{scene}{input_source.suffix}"
                input_relative = Path("Train/Dehaze") / relative_name
                target_relative = Path("Train/Dehaze/original") / target_source.name
                copy_image(input_source, input_relative)
                copy_image(target_source, target_relative)
                haze_targets_copied.add(target_relative)
                selected_haze.append(relative_name)
                add_manifest(
                    "dehaze", f"{scene}-{strength}", input_source, target_source,
                    input_relative, target_relative, f"scene_{strength}_haze",
                )
        selected_haze.sort()
        print(
            f"Dehaze: copied {len(selected_haze)} variants for {len(scenes)} scenes",
            flush=True,
        )

        # Deblurring: sample uniformly over time within every video sequence.
        blur_source = source / "Deblur/blur"
        sharp_source = source / "Deblur/sharp"
        sequences: dict[str, list[Path]] = defaultdict(list)
        frame_pattern = re.compile(r"^(.*)_([0-9]{6})$")
        for source_path in image_files(blur_source):
            match = frame_pattern.match(source_path.stem)
            if not match:
                raise ValueError(f"Unexpected deblur filename: {source_path.name}")
            sequences[match.group(1)].append(source_path)
        selected_deblur: list[Path] = []
        for sequence in sorted(sequences):
            frames = sorted(sequences[sequence], key=lambda p: int(frame_pattern.match(p.stem).group(2)))
            selected_deblur.extend(evenly_spaced(frames, args.deblur_per_sequence))
        for input_source in selected_deblur:
            target_source = sharp_source / input_source.name
            input_relative = Path("Train/Deblur/blur") / input_source.name
            target_relative = Path("Train/Deblur/sharp") / target_source.name
            copy_image(input_source, input_relative)
            copy_image(target_source, target_relative)
            add_manifest(
                "deblur", input_source.stem, input_source, target_source,
                input_relative, target_relative, "temporal_uniform_sample",
            )
        print(
            f"Deblur: copied {len(selected_deblur)} pairs across {len(sequences)} sequences",
            flush=True,
        )

        # Low-light enhancement: retain every pair because the dataset is small.
        low_source = source / "Enhance/low"
        gt_source = source / "Enhance/gt"
        enhance_files = image_files(low_source)
        for input_source in enhance_files:
            target_source = gt_source / input_source.name
            input_relative = Path("Train/Enhance/low") / input_source.name
            target_relative = Path("Train/Enhance/gt") / target_source.name
            copy_image(input_source, input_relative)
            copy_image(target_source, target_relative)
            add_manifest(
                "enhance", input_source.stem, input_source, target_source,
                input_relative, target_relative, "retain_all_small_dataset",
            )
        print(f"Enhance: copied {len(enhance_files)} pairs", flush=True)

        # Write loader-compatible lists.
        list_contents = {
            Path("lists/noisy/denoise.txt"): [p.name for p in selected_denoise],
            Path("lists/rainy/rainTrain.txt"): sorted(rain_entries),
            Path("lists/hazy/hazy_outside.txt"): selected_haze,
        }
        for relative_path, entries in list_contents.items():
            destination = build_dir / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text("\n".join(entries) + "\n", encoding="utf-8")

        manifest_path = build_dir / "manifest.csv"
        with manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
            writer.writeheader()
            writer.writerows(manifest_rows)

        # Verify every copied image and enforce the model's minimum crop size.
        verified = 0
        for image_path in sorted(copied_destinations):
            with Image.open(image_path) as image:
                width, height = image.size
                if width < 128 or height < 128:
                    raise RuntimeError(f"Image is smaller than 128x128: {image_path} ({width}x{height})")
                image.verify()
            verified += 1

        degradation_counts = {
            "denoise_15": len(selected_denoise),
            "denoise_25": len(selected_denoise),
            "denoise_50": len(selected_denoise),
            "derain": len(rain_entries),
            "dehaze": len(selected_haze),
            "deblur": len(selected_deblur),
            "enhance": len(enhance_files),
        }
        max_count = max(degradation_counts.values())
        epoch_samples = int(max_count * len(degradation_counts) * 0.375)
        batch_size = 8
        accumulation = 4
        batches = epoch_samples // batch_size
        metadata = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": str(source),
            "seed": args.seed,
            "strategy": "mini-v1",
            "physical_image_files": verified,
            "copied_bytes": copied_bytes,
            "copied_gib": round(copied_bytes / (1024 ** 3), 3),
            "manifest_samples": len(manifest_rows),
            "degradation_counts": degradation_counts,
            "estimated_sampler_samples_per_epoch": epoch_samples,
            "estimated_batches_per_epoch_at_batch_size_8": batches,
            "estimated_optimizer_steps_at_accumulate_4": math.ceil(batches / accumulation),
            "dehaze_scenes": len(scenes),
            "deblur_sequences": len(sequences),
        }
        (build_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (build_dir / "README.md").write_text(
            "# AdaIR reduced training dataset (mini-v1)\n\n"
            "Generated deterministically by `scripts/create_reduced_dataset.py`.\n\n"
            "Training paths:\n\n"
            "```text\n"
            "--data_file_dir data_reduced/lists/\n"
            "--denoise_dir data_reduced/Train/Denoise/\n"
            "--derain_dir data_reduced/Train/Derain/\n"
            "--dehaze_dir data_reduced/Train/Dehaze/\n"
            "--gopro_dir data_reduced/Train/Deblur/\n"
            "--enhance_dir data_reduced/Train/Enhance/\n"
            "```\n",
            encoding="utf-8",
        )

        build_dir.rename(output)
        print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)
        print(f"Created reduced dataset at: {output}", flush=True)
    except Exception:
        shutil.rmtree(build_dir, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
