"""Process-local registration; leaves running legacy experiments untouched."""

from pathlib import Path

from utils.model_factory import MODEL_MODULES
from .model import ARMS

VARIANTS = {arm: f"cart_ablation_state_{arm}" for arm in ARMS}


def register():
    for variant in VARIANTS.values():
        module = "experiments.restoration_state.model"
        if variant in MODEL_MODULES and MODEL_MODULES[variant] != module:
            raise RuntimeError(f"Conflicting registration: {variant}")
        MODEL_MODULES[variant] = module


def setup():
    register()
    from utils import evaluation_progress
    original = evaluation_progress.evaluation_protocol
    if getattr(original, "_restoration_state_protocol", False):
        return

    def protocol(args, variant):
        result = original(args, variant)
        result["restoration_state_source_sha256"] = evaluation_progress.protocol_digest([
            (p.name, evaluation_progress.file_digest(p))
            for p in sorted(Path(__file__).parent.glob("*.py"))])
        return result

    protocol._restoration_state_protocol = True
    evaluation_progress.evaluation_protocol = protocol
