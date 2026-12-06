"""Scale-safe opt-in A/B/C; old reset experiment remains unchanged."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    for arm in ("A", "B", "C"):
        key = "cart_ablation_fre_scale_reset_" + arm
        module = "experiments.fre_scale_reset.model"
        if key in MODEL_MODULES and MODEL_MODULES[key] != module:
            raise RuntimeError("Conflicting scale-reset model registration")
        MODEL_MODULES[key] = module
