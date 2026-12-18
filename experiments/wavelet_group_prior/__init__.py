"""Independent group-prior study. Importing never launches training."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    from .operators import ARMS
    for arm in ARMS:
        key = 'cart_ablation_wavelet_group_prior_' + arm
        module = 'experiments.wavelet_group_prior.model'
        if MODEL_MODULES.get(key) not in (None, module):
            raise RuntimeError('Model registry collision')
        MODEL_MODULES[key] = module
