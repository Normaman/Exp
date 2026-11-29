"""Opt-in models and provenance; never changes active experiments on disk."""

from pathlib import Path

from .model import ARMS

VARIANTS = {arm: f"cart_ablation_official_msfn_{arm}" for arm in ARMS}


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        module = "experiments.official_msfn.model"
        if variant in MODEL_MODULES and MODEL_MODULES[variant] != module:
            raise RuntimeError(f"Conflicting model registration: {variant}")
        MODEL_MODULES[variant] = module


def setup():
    register()
    from utils import evaluation_progress as progress
    original = progress.evaluation_protocol
    if getattr(original, "_official_msfn_protocol", False):
        return

    def protocol(args, variant):
        result = original(args, variant)
        paths = sorted(Path(__file__).parent.glob("*.py")) + [
            Path(__file__).parents[1] / "rgb_msfn/operators.py"]
        result["official_msfn_source_sha256"] = progress.protocol_digest([
            (str(p), progress.file_digest(p)) for p in paths])
        return result

    protocol._official_msfn_protocol = True
    progress.evaluation_protocol = protocol
