"""Opt-in A/B/C study; importing does not start training."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .model import ARMS
    for arm in ARMS:
        key = "cart_ablation_fre_reset_" + arm
        module = "experiments.fre_reset_ablation.model"
        if key in MODEL_MODULES and MODEL_MODULES[key] != module:
            raise RuntimeError("Conflicting reset-study model registration")
        MODEL_MODULES[key] = module
