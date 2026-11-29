"""Opt-in registration and provenance for the single-layer sparse ablation."""

import os
from pathlib import Path

from .model import ARMS

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {arm: f"cart_ablation_sparse_attention_{arm}" for arm in ARMS}
FREQUENCY_DEFINITION = "original_integer_mask_fp32_fft"
VERSION = 1


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        module = "experiments.sparse_attention.model"
        if variant in MODEL_MODULES and MODEL_MODULES[variant] != module:
            raise RuntimeError(f"Conflicting model registration: {variant}")
        MODEL_MODULES[variant] = module


def source_digest():
    from utils.evaluation_progress import file_digest, protocol_digest
    sources = [*sorted(Path(__file__).parent.glob("*.py")),
               *sorted((ROOT / "experiments/context_spatial").glob("*.py")),
               ROOT / "experiments/official_msfn/data.py",
               ROOT / "experiments/official_msfn/run.py",
               *sorted((ROOT / "experiments/rgb_kba").glob("*.py")),
               *sorted((ROOT / "net").glob("*.py")),
               *sorted((ROOT / "utils").glob("*.py")),
               ROOT / "train_experiment.py", ROOT / "evaluate_experiment.py",
               ROOT / "scripts/run_sparse_attention_study.sh"]
    return protocol_digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in sources])


def training_data_digest():
    """Track lists by content and reduced-image inventory by target/size/mtime.

    This detects ordinary dataset changes; it does not hash all image bytes.
    os.walk follows the task-directory links used by this project's lists.
    """
    from utils.evaluation_progress import file_digest, protocol_digest
    inventory, lists = [], []
    for folder in (ROOT / "data_reduced/Train", ROOT / "data_reduced/lists"):
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        seen = set()
        for directory, subdirs, filenames in os.walk(folder, followlinks=True):
            stat = Path(directory).stat()
            key = (stat.st_dev, stat.st_ino)
            if key in seen:
                subdirs[:] = []
                continue
            seen.add(key)
            subdirs.sort()
            for name in sorted(filenames):
                path = Path(directory) / name
                stat = path.stat()
                inventory.append((str(path.relative_to(ROOT)), str(path.resolve()),
                                  stat.st_size, stat.st_mtime_ns))
                if folder.name == "lists" and path.suffix == ".txt":
                    lists.append((str(path.relative_to(ROOT)), file_digest(path)))
    if not lists or not inventory:
        raise RuntimeError("Empty reduced training data/list fingerprint")
    return protocol_digest(dict(inventory=inventory, lists=lists))


def setup():
    register()
    from utils import evaluation_progress as progress
    previous = progress.evaluation_protocol
    if getattr(previous, "_sparse_attention_protocol", False):
        return

    def protocol(args, variant):
        result = previous(args, variant)
        result["sparse_attention_source_sha256"] = source_digest()
        result["sparse_attention_version"] = VERSION
        return result

    protocol._sparse_attention_protocol = True
    progress.evaluation_protocol = protocol
