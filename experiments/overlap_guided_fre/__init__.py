"""Opt-in observation-guided overlapping spatial recovery, not X-Restormer reproduction."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        name = 'cart_ablation_overlap_guided_fre_' + arm
        module = 'experiments.overlap_guided_fre.model'
        if MODEL_MODULES.get(name) not in (None, module):
            raise RuntimeError('Model registry collision')
        MODEL_MODULES[name] = module
