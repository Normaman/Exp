"""Opt-in wide-value/local-matching Fre replacement; never trains on import."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        name = "cart_ablation_joint_band_recovery_v2_"+arm
        module = "experiments.joint_band_recovery_v2.model"
        if name in MODEL_MODULES and MODEL_MODULES[name] != module:
            raise RuntimeError("Conflicting V2 model registration")
        MODEL_MODULES[name] = module
