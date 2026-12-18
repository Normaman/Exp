"""Opt-in ConverseNet-inspired recovery experiment; never runs on import."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        name = 'cart_ablation_converse_fre_' + arm
        module = 'experiments.converse_fre.model'
        if MODEL_MODULES.get(name) not in (None, module):
            raise RuntimeError('Model registry collision')
        MODEL_MODULES[name] = module
