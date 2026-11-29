"""Process-local registration; no changes to shared model registries on disk."""

from pathlib import Path

from .model import ARMS

VARIANTS = {arm: f"cart_ablation_rgb_msfn_{arm}" for arm in ARMS}


def register():
    from experiments.restoration_state.runtime import register as register_rgb
    from utils.model_factory import MODEL_MODULES
    register_rgb()
    for variant in VARIANTS.values():
        module = "experiments.rgb_msfn.model"
        if variant in MODEL_MODULES and MODEL_MODULES[variant] != module:
            raise RuntimeError(f"Conflicting model registration: {variant}")
        MODEL_MODULES[variant] = module


def setup():
    register()
    from experiments.restoration_state.runtime import setup as setup_rgb
    from utils import evaluation_progress as progress
    if getattr(progress.evaluation_protocol, "_rgb_msfn_protocol", False):
        return
    setup_rgb()
    original = progress.evaluation_protocol

    def protocol(args, variant):
        result = original(args, variant)
        result["rgb_msfn_source_sha256"] = progress.protocol_digest([
            (p.name, progress.file_digest(p)) for p in sorted(Path(__file__).parent.glob("*.py"))])
        return result

    protocol._rgb_msfn_protocol = True
    progress.evaluation_protocol = protocol
