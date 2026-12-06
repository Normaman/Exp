"""Conditional analysis / restoration / inverse synthesis; opt-in only."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        key = "cart_ablation_lifting_recovery_" + arm
        module = "experiments.lifting_recovery.model"
        if key in MODEL_MODULES and MODEL_MODULES[key] != module:
            raise RuntimeError("Conflicting lifting registration")
        MODEL_MODULES[key] = module
