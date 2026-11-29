"""Benefit-aware CRUR with an exactly preserving pretrained AdaIR path."""

from __future__ import annotations

import torch
import torch.nn as nn

from net.model_crur import AdaIR as CRURAdaIR
from net.model_crur import RestorationUtilityRouter


class BenefitAwareUtilityRouter(RestorationUtilityRouter):
    """Route heterogeneous corrections with independently learnable gates."""

    def __init__(self, dim: int, image_channels: int, bias: bool):
        super().__init__(dim=dim, image_channels=image_channels, bias=bias)
        del self.residual_scale

        # One gate per candidate avoids the cancellation that kept the single
        # CRUR-v2 gate near zero. tanh bounds every correction during training.
        self.expert_gates = nn.Parameter(
            torch.zeros(len(self.experts), 1, 1)
        )
        nn.init.normal_(self.router[-1].weight, std=1e-3)
        nn.init.zeros_(self.router[-1].bias)

    def forward(
        self,
        feature: torch.Tensor,
        degraded: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if degraded.shape[-2:] != feature.shape[-2:]:
            degraded = torch.nn.functional.interpolate(
                degraded,
                size=feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        expert_features = torch.stack(
            [expert(feature) for expert in self.experts], dim=1
        )
        scaled_experts = expert_features * self.expert_scale.unsqueeze(0)
        probabilities = self.router(
            torch.cat((feature, degraded), dim=1)
        ).softmax(dim=1)
        gates = self.expert_gates.tanh().view(
            1, len(self.experts), 1, 1, 1
        )
        routed_residual = (
            scaled_experts * gates * probabilities.unsqueeze(2)
        ).sum(dim=1)
        return feature + routed_residual, scaled_experts, probabilities


class AdaIR(CRURAdaIR):
    """Official AdaIR plus benefit-aware, task-specialized residual experts."""

    def __init__(
        self,
        inp_channels: int = 3,
        out_channels: int = 3,
        dim: int = 48,
        num_blocks: list[int] = [4, 6, 6, 8],
        num_refinement_blocks: int = 4,
        heads: list[int] = [1, 2, 4, 8],
        ffn_expansion_factor: float = 2.66,
        bias: bool = False,
        LayerNorm_type: str = "WithBias",
        decoder: bool = True,
    ):
        super().__init__(
            inp_channels=inp_channels,
            out_channels=out_channels,
            dim=dim,
            num_blocks=num_blocks,
            num_refinement_blocks=num_refinement_blocks,
            heads=heads,
            ffn_expansion_factor=ffn_expansion_factor,
            bias=bias,
            LayerNorm_type=LayerNorm_type,
            decoder=decoder,
        )
        self.utility_router = BenefitAwareUtilityRouter(
            dim=dim * 2,
            image_channels=inp_channels,
            bias=bias,
        )
