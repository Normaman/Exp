"""Explicitly launched, three-scale cross-band kernel recovery study."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    for arm in ("dynamic", "full"):
        key = "cart_ablation_cross_band_kernel_" + arm
        module = "experiments.cross_band_kernel.model"
        if key in MODEL_MODULES and MODEL_MODULES[key] != module:
            raise RuntimeError("Model registration conflict")
        MODEL_MODULES[key] = module
