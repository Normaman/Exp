"""Three-arm study of role separation inside the full E3 stage."""

ARMS = ("baseline", "fused", "separate")
PREFIX = "e3_dual_stream_"
MODES = ("native", "swap_outputs", "fused_outputs", "recovery_for_both")


def register_models():
    from utils.model_factory import MODEL_MODULES

    for arm in ARMS:
        MODEL_MODULES["cart_ablation_" + PREFIX + arm] = __name__ + ".model"
