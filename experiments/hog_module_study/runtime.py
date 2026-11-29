"""Opt-in registration: never edit shared factory or old suite fingerprints."""

from pathlib import Path

from utils.model_factory import MODEL_MODULES


VARIANTS = {arm: f"cart_ablation_hog_{arm}" for arm in ("baseline", "attention", "diff", "both")}


def register():
    for variant in VARIANTS.values():
        module = "experiments.hog_module_study.model"
        if variant in MODEL_MODULES and MODEL_MODULES[variant] != module:
            raise RuntimeError(f"Conflicting model registration: {variant}")
        MODEL_MODULES[variant] = module


def install_evaluation_provenance():
    from utils import evaluation_progress
    original = evaluation_progress.evaluation_protocol
    if getattr(original, "_hog_study_protocol", False):
        return

    def protocol(args, variant):
        result = original(args, variant)
        directory = Path(__file__).resolve().parent
        paths = sorted(directory.glob("*.py")) + [directory / "THIRD_PARTY_LICENSE.txt"]
        result["hog_module_source_sha256"] = evaluation_progress.protocol_digest([
            (path.name, evaluation_progress.file_digest(path)) for path in paths])
        return result

    protocol._hog_study_protocol = True
    evaluation_progress.evaluation_protocol = protocol


def setup():
    register()
    install_evaluation_provenance()
