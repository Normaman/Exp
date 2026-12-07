"""Opt-in, paired neighbor-offset reparameterization experiment."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        key = 'cart_ablation_deformable_band_reparam_' + arm
        module = 'experiments.deformable_band_reparam.model'
        if MODEL_MODULES.get(key) not in (None, module):
            raise RuntimeError('Model registry collision')
        MODEL_MODULES[key] = module
