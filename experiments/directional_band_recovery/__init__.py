"""Opt-in DAWN-inspired full-Fre replacement; never trains on import."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        key = 'cart_ablation_directional_band_recovery_' + arm
        module = 'experiments.directional_band_recovery.model'
        if MODEL_MODULES.get(key) not in (None, module):
            raise RuntimeError('Model registry collision')
        MODEL_MODULES[key] = module
