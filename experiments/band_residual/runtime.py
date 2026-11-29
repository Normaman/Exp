"""Process-local model registration and dependency fingerprints."""

from pathlib import Path

from .model import ARMS

VARIANTS = {arm: f"cart_ablation_band_residual_{arm}" for arm in ARMS}
ROOT = Path(__file__).resolve().parents[2]


def source_paths():
    return [*sorted(Path(__file__).parent.glob("*.py")),
            ROOT / "experiments/restoration_state/model.py",
            ROOT / "experiments/rgb_kba/operators.py",
            ROOT / "experiments/official_msfn/data.py",
            ROOT / "train_experiment.py", ROOT / "evaluate_experiment.py",
            ROOT / "scripts/run_band_residual_study.sh",
            *sorted((ROOT / "net").glob("*.py")), *sorted((ROOT / "utils").glob("*.py"))]


def register():
    from utils.model_factory import MODEL_MODULES
    from experiments.restoration_state.runtime import register as register_state
    register_state()
    for variant in VARIANTS.values():
        module = "experiments.band_residual.model"
        if variant in MODEL_MODULES and MODEL_MODULES[variant] != module:
            raise RuntimeError(f"Conflicting model registration: {variant}")
        MODEL_MODULES[variant] = module


def setup():
    register()
    from utils import evaluation_progress as progress
    original = progress.evaluation_protocol
    if getattr(original, "_band_residual_protocol", False):
        return

    def protocol(args, variant):
        result = original(args, variant)
        result["band_residual_source_sha256"] = progress.protocol_digest([
            (str(p.relative_to(ROOT)), progress.file_digest(p)) for p in source_paths()])
        return result

    protocol._band_residual_protocol = True
    progress.evaluation_protocol = protocol
