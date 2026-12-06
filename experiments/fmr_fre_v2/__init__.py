"""Opt-in FMRNet-inspired mutual-revision Fre replacement; no training on import."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        name="cart_ablation_fmr_fre_v2_"+arm
        module="experiments.fmr_fre_v2.model"
        if name in MODEL_MODULES and MODEL_MODULES[name]!=module:
            raise RuntimeError("Conflicting FMR model registration")
        MODEL_MODULES[name]=module


