"""Isolated full-Fre kernel replacement pilot, not an official AdaptIR reproduction."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        name='cart_ablation_afem_fre_replace_'+arm
        module='experiments.afem_fre_replace.model'
        if MODEL_MODULES.get(name) not in (None,module):raise RuntimeError('Model registry collision')
        MODEL_MODULES[name]=module
