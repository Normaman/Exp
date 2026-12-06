"""Opt-in local-demand supervision pilot; no automatic execution."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        name='cart_ablation_local_visual_guidance_'+arm
        module='experiments.local_visual_guidance.model'
        if MODEL_MODULES.get(name) not in (None,module):
            raise RuntimeError('Model registry collision')
        MODEL_MODULES[name]=module
