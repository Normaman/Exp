"""Opt-in target-band split-band Fre replacement; no training on import."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        name="cart_ablation_split_band_recovery_"+arm
        module="experiments.split_band_recovery.model"
        if name in MODEL_MODULES and MODEL_MODULES[name]!=module:
            raise RuntimeError("Conflicting split-band model registration")
        MODEL_MODULES[name]=module
