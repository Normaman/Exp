"""Validated, atomic per-image progress for the offline experiment queue."""

import csv
import hashlib
import json
import math
from pathlib import Path


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def protocol_digest(protocol):
    return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()


def evaluation_protocol(args, variant):
    root = Path(args.data_root).resolve()
    # Metadata inventory detects ordinary dataset changes without hashing all
    # image bytes. It is not a proof against edits preserving size AND mtime.
    folders = {"denoise": ("denoise/bsd68",),
               "derain": ("derain/Rain100L/input", "derain/Rain100L/target"),
               "enhance": ("enhance/lol/input", "enhance/lol/target"),
               "dehaze": ("dehaze/input", "dehaze/target"),
               "deblur": ("deblur/gopro/input", "deblur/gopro/target")}
    inventory = []
    for task in sorted(args.tasks):
        for folder in folders[task]:
            directory = root / folder
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            for path in sorted(directory.iterdir()):
                if path.is_file():
                    stat = path.stat()
                    inventory.append((str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    workspace = Path(__file__).resolve().parents[1]
    sources = [workspace / "evaluate_experiment.py", workspace / "utils/model_factory.py",
               Path(__file__).resolve(), *sorted((workspace / "net").glob("*.py"))]
    return dict(version=1, variant=variant, checkpoint_sha256=(
                    file_digest(args.ckpt) if args.ckpt is not None else None),
                data_root=str(root), inventory_sha256=protocol_digest(inventory),
                source_sha256=protocol_digest([(str(p.relative_to(workspace)), file_digest(p)) for p in sources]),
                tasks=sorted(args.tasks), denoise_sigmas=args.denoise_sigmas, seed=args.seed,
                max_images=args.max_images, tile_size=args.tile_size, tile_overlap=args.tile_overlap,
                tile_tasks=sorted(args.tile_tasks or []), tile_batch_size=args.tile_batch_size,
                amp=args.amp, cpu=args.cpu, save_images=args.save_images,
                crop_base=16, rgb=True)


def load_progress(directory, protocol):
    directory = Path(directory)
    manifest = directory / "evaluation_manifest.json"
    if manifest.is_file():
        if json.loads(manifest.read_text()) != protocol:
            raise RuntimeError(f"Evaluation protocol/checkpoint/data/code changed: {directory}. Use a new suite tag.")
    else:
        if directory.exists() and any(directory.iterdir()):
            raise RuntimeError(f"Cannot adopt existing results without a matching manifest: {directory}")
        atomic_json(manifest, protocol)
    metrics = directory / "per_image_metrics.csv"
    if not metrics.is_file():
        return [], set()
    with metrics.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = set()
    for row in rows:
        key = (row["dataset"], row["input"])
        if key in keys:
            raise RuntimeError(f"Duplicate saved image metric: {key}")
        keys.add(key)
        for metric in ("psnr", "ssim"):
            row[metric] = float(row[metric])
            if not math.isfinite(row[metric]):
                raise RuntimeError(f"Nonfinite saved metric: {key}")
        if protocol["save_images"] and not Path(row.get("restored", "")).is_file():
            raise RuntimeError(f"Saved PNG is missing for {key}; preserve results and use a new suite tag.")
    return rows, keys
