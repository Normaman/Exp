"""Controlled E3 skip write-back experiment."""

ARMS = ("uniform", "directional")
PREFIX = "e3_directional_writeback_"


def register_models():
    from utils.model_factory import MODEL_MODULES

    for arm in ARMS:
        MODEL_MODULES["cart_ablation_" + PREFIX + arm] = __name__ + ".model"
