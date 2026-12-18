"""Opt-in HINT-inspired encoder-stage adaptation, not official HINT reproduction."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        name = 'cart_ablation_hint_stage_encoder_' + arm
        module = 'experiments.hint_stage_encoder.model'
        if MODEL_MODULES.get(name) not in (None, module):
            raise RuntimeError('Model registry collision')
        MODEL_MODULES[name] = module
