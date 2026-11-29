"""Counterfactual Restoration-Utility Routing for AdaIR.

The router does not predict a degradation class.  Instead, three heterogeneous
residual experts propose local corrections and the router predicts which
correction is useful at each spatial location.  Training-only counterfactual
outputs allow the router to be supervised by actual restoration error.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.model_original_runtime import AdaIR as OriginalAdaIR


class IdentityExpert(nn.Module):
    """Represent the counterfactual choice of applying no correction."""

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(feature)


class LocalDetailExpert(nn.Module):
    """Combine small receptive fields for noise and texture correction."""

    def __init__(self, dim: int, bias: bool):
        super().__init__()
        self.conv3 = nn.Conv2d(
            dim, dim, 3, padding=1, groups=dim, bias=bias
        )
        self.conv5 = nn.Conv2d(
            dim, dim, 5, padding=2, groups=dim, bias=bias
        )
        self.project = nn.Conv2d(dim * 2, dim, 1, bias=bias)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        local3 = F.gelu(self.conv3(feature))
        local5 = F.gelu(self.conv5(feature))
        return self.project(torch.cat((local3, local5), dim=1))


class DirectionalStructureExpert(nn.Module):
    """Use horizontal and vertical strip filters for rain and motion cues."""

    def __init__(self, dim: int, bias: bool):
        super().__init__()
        self.horizontal = nn.Conv2d(
            dim, dim, (1, 9), padding=(0, 4), groups=dim, bias=bias
        )
        self.vertical = nn.Conv2d(
            dim, dim, (9, 1), padding=(4, 0), groups=dim, bias=bias
        )
        self.project = nn.Conv2d(dim * 2, dim, 1, bias=bias)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        horizontal = F.gelu(self.horizontal(feature))
        vertical = F.gelu(self.vertical(feature))
        return self.project(torch.cat((horizontal, vertical), dim=1))


class GlobalPhotometricExpert(nn.Module):
    """Fuse broad spatial context and channel statistics for haze/low light."""

    def __init__(self, dim: int, bias: bool):
        super().__init__()
        hidden = max(dim // 4, 16)
        self.context_project = nn.Conv2d(dim, dim, 1, bias=bias)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        # A separable 15x15 box filter is mathematically the same spatial
        # operator as a square average pool, but avoids the very slow 225-tap
        # full-resolution CUDA kernel.
        context = F.avg_pool2d(
            feature, kernel_size=(1, 15), stride=1, padding=(0, 7)
        )
        context = F.avg_pool2d(
            context, kernel_size=(15, 1), stride=1, padding=(7, 0)
        )
        return self.context_project(context) * self.channel_gate(feature)


@dataclass
class RoutingOutput:
    restored: torch.Tensor
    base_restored: torch.Tensor
    candidate_restorations: torch.Tensor
    route_probabilities: torch.Tensor


class RestorationUtilityRouter(nn.Module):
    """Spatially mix heterogeneous experts without degradation labels."""

    def __init__(self, dim: int, image_channels: int, bias: bool):
        super().__init__()
        self.experts = nn.ModuleList(
            (
                IdentityExpert(),
                LocalDetailExpert(dim, bias),
                DirectionalStructureExpert(dim, bias),
                GlobalPhotometricExpert(dim, bias),
            )
        )
        hidden = max(dim // 2, 32)
        self.router = nn.Sequential(
            nn.Conv2d(dim + image_channels, hidden, 3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, len(self.experts), 1, bias=True),
        )
        # Uniform routing is an unbiased starting point. Unlike the previous
        # band gate, this layer receives direct counterfactual supervision.
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)

        # Small non-zero per-expert LayerScale keeps the initial network close
        # to AdaIR while allowing every expert to receive gradients immediately.
        self.expert_scale = nn.Parameter(
            torch.full((len(self.experts), dim, 1, 1), 5e-2)
        )

        # ReZero-style safety gate.  A newly attached router must reproduce a
        # pretrained AdaIR exactly before fine-tuning; the candidate experts
        # can still learn through the training-only counterfactual outputs.
        self.residual_scale = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        feature: torch.Tensor,
        degraded: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if degraded.shape[-2:] != feature.shape[-2:]:
            degraded = F.interpolate(
                degraded,
                size=feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        expert_features = torch.stack(
            [expert(feature) for expert in self.experts], dim=1
        )
        scaled_experts = expert_features * self.expert_scale.unsqueeze(0)
        route_logits = self.router(torch.cat((feature, degraded), dim=1))
        probabilities = route_logits.softmax(dim=1)
        routed_residual = (
            scaled_experts * probabilities.unsqueeze(2)
        ).sum(dim=1)
        return (
            feature + self.residual_scale * routed_residual,
            scaled_experts,
            probabilities,
        )


class AdaIR(OriginalAdaIR):
    """AdaIR backbone augmented with counterfactual utility routing."""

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
        self.utility_router = RestorationUtilityRouter(
            dim=dim * 2,
            image_channels=inp_channels,
            bias=bias,
        )

    def _decode_features(self, inp_img: torch.Tensor) -> torch.Tensor:
        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(inp_enc_level3)

        inp_enc_level4 = self.down3_4(out_enc_level3)
        latent = self.latent(inp_enc_level4)
        if self.decoder:
            latent = self.fre1(inp_img, latent)

        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = torch.cat((inp_dec_level3, out_enc_level3), dim=1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self.decoder_level3(inp_dec_level3)
        if self.decoder:
            out_dec_level3 = self.fre2(inp_img, out_dec_level3)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat((inp_dec_level2, out_enc_level2), dim=1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2)
        if self.decoder:
            out_dec_level2 = self.fre3(inp_img, out_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat((inp_dec_level1, out_enc_level1), dim=1)
        decoded = self.decoder_level1(inp_dec_level1)
        return self.refinement(decoded)

    def _route(
        self,
        inp_img: torch.Tensor,
        *,
        counterfactuals: bool,
    ) -> torch.Tensor | RoutingOutput:
        base_feature = self._decode_features(inp_img)
        routed_feature, expert_features, probabilities = self.utility_router(
            base_feature, inp_img
        )
        restored = self.output(routed_feature) + inp_img
        if not counterfactuals:
            return restored

        base_restored = self.output(base_feature) + inp_img
        candidates = torch.stack(
            [
                self.output(base_feature + expert_features[:, index]) + inp_img
                for index in range(expert_features.shape[1])
            ],
            dim=1,
        )
        return RoutingOutput(
            restored=restored,
            base_restored=base_restored,
            candidate_restorations=candidates,
            route_probabilities=probabilities,
        )

    def forward(
        self,
        inp_img: torch.Tensor,
        noise_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del noise_emb
        output = self._route(inp_img, counterfactuals=False)
        assert isinstance(output, torch.Tensor)
        return output

    def forward_with_aux(self, inp_img: torch.Tensor) -> RoutingOutput:
        output = self._route(inp_img, counterfactuals=True)
        assert isinstance(output, RoutingOutput)
        return output
