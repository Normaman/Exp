"""Explicit CART backbone scopes, separate from frequency/adaptation parameters."""

from __future__ import annotations

import math


CART_BACKBONE_SCOPES = ("legacy", "frozen", "decoder", "decoder_latent", "all")
DECODER_PREFIXES = (
    "up4_3.", "reduce_chan_level3.", "decoder_level3.",
    "up3_2.", "reduce_chan_level2.", "decoder_level2.",
    "up2_1.", "decoder_level1.", "refinement.", "output.",
)
ENCODER_PREFIXES = (
    "patch_embed.", "encoder_level1.", "down1_2.", "encoder_level2.",
    "down2_3.", "encoder_level3.", "down3_4.", "latent.",
)


def is_cart_main_backbone_parameter(name: str) -> bool:
    return name.startswith(DECODER_PREFIXES + ENCODER_PREFIXES)


def resolve_cart_backbone_scope(scope: str, freeze_backbone: bool) -> str:
    if scope not in CART_BACKBONE_SCOPES:
        raise ValueError(f"Unsupported CART backbone scope: {scope}")
    if scope == "legacy":
        return "frozen" if freeze_backbone else "all"
    if freeze_backbone and scope not in {"frozen"}:
        raise ValueError("Do not combine --freeze-backbone with a non-frozen explicit CART scope")
    return scope


def cart_backbone_trainable(name: str, scope: str) -> bool:
    if scope == "all":
        return True
    if scope == "frozen":
        return False
    if scope == "decoder":
        return name.startswith(DECODER_PREFIXES)
    if scope == "decoder_latent":
        return name.startswith(DECODER_PREFIXES + ("down3_4.", "latent."))
    raise ValueError("Resolve the legacy CART scope before checking parameters")


def validate_cart_backbone_options(variant, scope, learning_rate, freeze_backbone):
    if not variant.startswith("cart_"):
        if scope != "legacy" or learning_rate is not None:
            raise ValueError("CART backbone scope/LR options require a cart_ model variant")
        return
    resolve_cart_backbone_scope(scope, freeze_backbone)
    if learning_rate is not None and (not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("CART backbone learning rate must be finite/positive")
    if scope in {"decoder", "decoder_latent", "all"} and learning_rate is None:
        raise ValueError("Explicit CART unfreezing requires --cart-backbone-lr")
