"""Opt-in complete wavelet Fre replacement; importing never launches work."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        name = 'cart_ablation_band_channel_recovery_' + arm
        module = 'experiments.band_channel_recovery.model'
        if MODEL_MODULES.get(name) not in (None, module):
            raise RuntimeError('Model registry collision')
        MODEL_MODULES[name] = module
