"""Opt-in registration and provenance, no edits to shared legacy registries."""

from pathlib import Path
from .model import ARMS, SCOPES

VARIANTS = {(scope, arm): f"cart_ablation_wavelet_{scope}_{arm}" for scope in SCOPES for arm in ARMS}


def register():
    from experiments.official_msfn.runtime import register as register_official
    register_official()  # Reused controls retain their native checkpoint variant.
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        module = "experiments.aflb_wavelet.model"
        if variant in MODEL_MODULES and MODEL_MODULES[variant] != module:
            raise RuntimeError(f"Conflicting model registration: {variant}")
        MODEL_MODULES[variant] = module


def setup():
    register()
    from utils import evaluation_progress as progress
    previous = progress.evaluation_protocol
    if getattr(previous, "_aflb_wavelet_protocol", False):
        return

    def protocol(args, variant):
        result = previous(args, variant)
        result["aflb_wavelet_source_sha256"] = progress.protocol_digest([
            (p.name, progress.file_digest(p)) for p in sorted(Path(__file__).parent.glob("*.py"))])
        return result

    protocol._aflb_wavelet_protocol = True
    progress.evaluation_protocol = protocol
