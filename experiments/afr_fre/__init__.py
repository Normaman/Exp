"""AFRNet-inspired Fre replacements, isolated from historical model registries."""


def register_models():
    """Register only in the explicitly launched experiment's Python process."""
    from utils.model_factory import MODEL_MODULES
    for arm in ("afrm", "scb", "full"):
        key = f"cart_ablation_afr_fre_{arm}"
        value = "experiments.afr_fre.model"
        if key in MODEL_MODULES and MODEL_MODULES[key] != value:
            raise RuntimeError(f"Model registration conflict: {key}")
        MODEL_MODULES[key] = value
