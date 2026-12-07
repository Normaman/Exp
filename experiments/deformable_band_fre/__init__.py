"""Opt-in source-compatible fixed/deformable cross-band sampling study."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        key = 'cart_ablation_deformable_band_fre_' + arm
        module = 'experiments.deformable_band_fre.model'
        if MODEL_MODULES.get(key) not in (None, module):
            raise RuntimeError('Model registry collision')
        MODEL_MODULES[key] = module
