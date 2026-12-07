"""Opt-in grouped local recovery with current-feature channel relations."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        name='cart_ablation_channel_kernel_fre_'+arm
        module='experiments.channel_kernel_fre.model'
        if MODEL_MODULES.get(name) not in (None,module):raise RuntimeError('Model registry collision')
        MODEL_MODULES[name]=module
