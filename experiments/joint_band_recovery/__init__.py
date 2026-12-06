"""Opt-in complete Fre recovery replacement; no experiment runs on import."""


def register_models():
    from utils.model_factory import MODEL_MODULES
    for arm in ("joint","intra"):
        key = "cart_ablation_joint_band_recovery_"+arm
        module = "experiments.joint_band_recovery.model"
        if key in MODEL_MODULES and MODEL_MODULES[key] != module:
            raise RuntimeError("Conflicting joint-band model registration")
        MODEL_MODULES[key] = module
