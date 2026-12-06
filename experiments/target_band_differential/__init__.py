"""Opt-in target-band differential Fre replacement; no training on import."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        name="cart_ablation_target_band_differential_"+arm
        module="experiments.target_band_differential.model"
        if name in MODEL_MODULES and MODEL_MODULES[name]!=module:
            raise RuntimeError("Conflicting differential model registration")
        MODEL_MODULES[name]=module
