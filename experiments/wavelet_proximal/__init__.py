"""Opt-in wavelet dictionary restoration; importing never launches work."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        key = 'cart_ablation_wavelet_proximal_' + arm
        module = 'experiments.wavelet_proximal.model'
        if MODEL_MODULES.get(key) not in (None, module):
            raise RuntimeError('Model registry collision')
        MODEL_MODULES[key] = module
