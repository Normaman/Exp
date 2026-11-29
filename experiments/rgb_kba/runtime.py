"""Opt-in registration and evaluation fingerprints; old studies are untouched."""

from pathlib import Path

from utils.model_factory import MODEL_MODULES
from .model import ARMS

VARIANTS = {arm: f"cart_ablation_rgb_kba_{arm}" for arm in ARMS}


def register():
    from experiments.restoration_state.runtime import register as register_rgb
    register_rgb()
    for variant in VARIANTS.values():
        module = "experiments.rgb_kba.model"
        if variant in MODEL_MODULES and MODEL_MODULES[variant] != module:
            raise RuntimeError(f"Conflicting model variant: {variant}")
        MODEL_MODULES[variant] = module


def setup():
    register()
    from utils import evaluation_progress
    if getattr(evaluation_progress.evaluation_protocol, "_rgb_kba_protocol", False):
        return
    from experiments.restoration_state.runtime import setup as setup_rgb
    setup_rgb()
    original = evaluation_progress.evaluation_protocol

    def protocol(args, variant):
        result = original(args, variant)
        directory = Path(__file__).parent
        result["rgb_kba_source_sha256"] = evaluation_progress.protocol_digest([
            (path.name, evaluation_progress.file_digest(path))
            for path in sorted(directory.glob("*.py"))])
        return result

    protocol._rgb_kba_protocol = True
    evaluation_progress.evaluation_protocol = protocol
