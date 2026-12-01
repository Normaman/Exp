"""Central model selection for controlled AdaIR experiments."""

from __future__ import annotations

import importlib


MODEL_MODULES = {
    # Default baseline is mathematically equivalent for 128px training patches
    # but bypasses the original zero-mask FFT. Use original_exact for auditing.
    "original": "net.model_original_runtime",
    "original_exact": "net.model_original",
    "performance": "net.model_performance",
    "performance_v2": "net.model_performance_v2",
    "crur": "net.model_crur",
    "crur_v2": "net.model_crur_v2",
    "crur_v3": "net.model_crur_v3",
    "crur_v4": "net.model_crur_v4",
    "crur_v5": "net.model_crur_v5",
    "crur_v6": "net.model_crur_v6",
    "dcfr": "net.model_dcfr",
    "dcfr_v2": "net.model_dcfr_v2",
    "dcfr_v3": "net.model_dcfr_v3",
    "cart_mask": "net.model_cart",
    "cart_task": "net.model_cart",
    "cart_full": "net.model_cart",
    "cart_expert_top1": "net.model_cart_expert",
    "cart_expert_top2": "net.model_cart_expert",
    "cart_expert_stable_top2": "net.model_cart_expert_v2",
    "cart_expert_v2_top2": "net.model_cart_expert_v2",
    "cart_residual_single": "net.model_cart_residual",
    "cart_residual_uniform": "net.model_cart_residual",
    "cart_residual_specialize": "net.model_cart_residual",
    "cart_residual_routed": "net.model_cart_residual",
    "cart_residual_star_single": "net.model_cart_residual_star",
    "cart_residual_star_uniform": "net.model_cart_residual_star",
    "cart_residual_star_specialize": "net.model_cart_residual_star",
    "cart_residual_star_routed": "net.model_cart_residual_star",
    "cart_residual_star_v2_routed": "net.model_cart_residual_star_v2",
    "cart_ablation_original": "net.model_frequency_expert_ablation",
    "cart_ablation_frequency": "net.model_frequency_expert_ablation",
    "cart_ablation_frequency_fixed": "net.model_frequency_expert_ablation",
    "cart_ablation_experts": "net.model_frequency_expert_ablation",
    "cart_ablation_fourier_order_control": "experiments.fourier_order.model",
    "cart_ablation_fourier_order_raster": "experiments.fourier_order.model",
    "cart_ablation_fourier_order_zigzag": "experiments.fourier_order.model",
    "cart_ablation_frequency_relation_control": "experiments.frequency_relation.model",
    "cart_ablation_frequency_relation_spatial": "experiments.frequency_relation.model",
    "cart_ablation_frequency_relation_spectral": "experiments.frequency_relation.model",
    "cart_ablation_local_band_transfer_baseline": "experiments.local_band_transfer.model",
    "cart_ablation_local_band_transfer_control": "experiments.local_band_transfer.model",
    "cart_ablation_local_band_transfer_proposal": "experiments.local_band_transfer.model",
    "cart_ablation_fre_replace_v2_control": "experiments.local_band_transfer_v2.model",
    "cart_ablation_fre_replace_v2_proposal": "experiments.local_band_transfer_v2.model",
    "cart_capacity_top2": "net.model_cart_hetero",
    "cart_hetero_top2": "net.model_cart_hetero",
    "cart_hetero_multiscale_top2": "net.model_cart_hetero",
    "lightweight": "net.model",
}


def build_model(variant: str, *, decoder: bool = True, num_experts: int = 4):
    try:
        module_name = MODEL_MODULES[variant]
    except KeyError as exc:
        choices = ", ".join(sorted(MODEL_MODULES))
        raise ValueError(f"Unknown model variant '{variant}'. Choose from: {choices}") from exc
    module = importlib.import_module(module_name)
    if variant.startswith("cart_ablation_"):
        return module.AdaIR(decoder=decoder, num_experts=num_experts,
                            configuration=variant.removeprefix("cart_ablation_"))
    if variant.startswith("cart_residual_"):
        if num_experts != 4:
            raise ValueError("Residual experiments require the four-expert V2 carrier")
        if variant == "cart_residual_star_v2_routed":
            return module.AdaIR(decoder=decoder, num_experts=4, top_k=2, band_statistics=True)
        return module.AdaIR(decoder=decoder, num_experts=4, top_k=2,
                            band_statistics=True, residual_mode=variant.rsplit("_", 1)[-1])
    if variant in {"cart_expert_stable_top2", "cart_expert_v2_top2"}:
        return module.AdaIR(
            decoder=decoder, num_experts=num_experts, top_k=2,
            band_statistics=variant == "cart_expert_v2_top2",
        )
    if variant in {"cart_capacity_top2", "cart_hetero_top2", "cart_hetero_multiscale_top2"}:
        return module.AdaIR(
            decoder=decoder, num_experts=num_experts, top_k=2,
            expert_scales=("fre2", "fre3") if "multiscale" in variant else ("fre2",),
            heterogeneous=variant != "cart_capacity_top2",
        )
    if variant in {"cart_expert_top1", "cart_expert_top2"}:
        return module.AdaIR(
            decoder=decoder, num_experts=num_experts,
            top_k=1 if variant.endswith("top1") else 2,
        )
    if variant.startswith("cart_"):
        conditioning = variant.removeprefix("cart_")
        return module.AdaIR(decoder=decoder, conditioning=conditioning)
    return module.AdaIR(decoder=decoder)
