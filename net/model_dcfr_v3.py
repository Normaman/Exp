"""DCFR-v3: local confidence maps for degradation-specific frequency experts.

DCFR-v3 initializes to the DCFR-v2 function.  A zero-initialized dense gate
adds spatially varying adjustments to the global family logits; local
confidence then controls how strongly the existing frequency experts modify
the V2 output.  Skip adapters retain the global route for a controlled first
experiment.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.model_dcfr_v2 import (
    FAMILY_NAMES,
    AdaIR as DCFRV2AdaIR,
    FreModuleV2,
    HeterogeneousFrequencyExperts,
    sparsemax,
)


class HeterogeneousFrequencyExpertsV3(HeterogeneousFrequencyExperts):
    """Fuse the existing experts with a per-location route and confidence."""

    def forward(
        self,
        embedded: torch.Tensor,
        decoder_feature: torch.Tensor,
        spatial_prior: torch.Tensor,
        global_prior: torch.Tensor,
        route: torch.Tensor,
    ) -> torch.Tensor:
        if route.ndim != 4 or route.shape[1] != len(FAMILY_NAMES):
            raise ValueError("DCFR-v3 expects local routes shaped Bx5xHxW")
        if route.shape[-2:] != decoder_feature.shape[-2:]:
            route = F.interpolate(
                route,
                size=decoder_feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        evidence = self._frequency_evidence(embedded, spatial_prior, global_prior)
        candidates = torch.stack(
            [
                expert(source, decoder_feature)
                for expert, source in zip(self.experts, evidence)
            ],
            dim=1,
        )
        confidence = self._confidence(route)
        correction = (
            candidates * route[:, :, None]
        ).sum(dim=1) * confidence
        self.latest_statistics.update(
            {
                "confidence": confidence.mean().detach(),
                "correction_l1": correction.detach().abs().mean(),
                "route_spatial_std": route.detach().std(dim=(-2, -1)).mean(),
                **{
                    f"route_{name}": route[:, index].mean().detach()
                    for index, name in enumerate(FAMILY_NAMES)
                },
            }
        )
        return correction


class FreModuleV3(FreModuleV2):
    """V2 frequency module with location-dependent expert weights."""

    def __init__(self, *args, prior_dim: int = 32, global_dim: int = 64, **kwargs):
        super().__init__(*args, prior_dim=prior_dim, global_dim=global_dim, **kwargs)
        dim = self.expert_bank.dim
        self.expert_bank = HeterogeneousFrequencyExpertsV3(
            dim, prior_dim=prior_dim, global_dim=global_dim
        )


class AdaIR(DCFRV2AdaIR):
    """DCFR-v2 plus a zero-initialized local confidence routing head."""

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
        prior_dim: int = 32,
        global_dim: int = 64,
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
            prior_dim=prior_dim,
            global_dim=global_dim,
        )
        if not decoder:
            raise ValueError("DCFR-v3 requires the AdaIR decoder")
        self.fre1 = FreModuleV3(
            dim * 8, heads[2], bias, inp_channels,
            prior_dim=prior_dim, global_dim=global_dim,
        )
        self.fre2 = FreModuleV3(
            dim * 4, heads[2], bias, inp_channels,
            prior_dim=prior_dim, global_dim=global_dim,
        )
        self.fre3 = FreModuleV3(
            dim * 2, heads[2], bias, inp_channels,
            prior_dim=prior_dim, global_dim=global_dim,
        )
        self.local_gate = nn.Conv2d(prior_dim, len(FAMILY_NAMES), 3, padding=1)
        nn.init.zeros_(self.local_gate.weight)
        nn.init.zeros_(self.local_gate.bias)
        self.latest_global_route: torch.Tensor | None = None
        self.latest_local_logits: torch.Tensor | None = None
        self.latest_local_route: torch.Tensor | None = None

    @staticmethod
    def is_adapter_parameter(name: str) -> bool:
        # The controlled continuation trains only the new local gate.  Existing
        # V2 experts, global router, and AdaIR weights stay fixed by default.
        return name.startswith("local_gate.")

    def _priors_and_route(
        self,
        image: torch.Tensor,
        family_targets: torch.Tensor | None,
        teacher_forcing: float,
    ):
        spatial, global_prior, global_logits = self.degradation_prior(image)
        global_route = self._route(
            global_logits, family_targets, teacher_forcing
        )
        local_logits = global_logits[:, :, None, None] + self.local_gate(spatial)
        local_route = sparsemax(local_logits, dim=1)
        if family_targets is not None and teacher_forcing > 0:
            local_target = F.one_hot(
                family_targets, num_classes=len(FAMILY_NAMES)
            ).to(local_route.dtype)[:, :, None, None]
            local_route = local_route.lerp(
                local_target,
                min(max(float(teacher_forcing), 0.0), 1.0),
            )
        self.latest_family_logits = global_logits
        self.latest_global_route = global_route
        self.latest_local_logits = local_logits
        self.latest_local_route = local_route
        self.latest_route = global_route
        return spatial, global_prior, local_route

    def _decode(
        self,
        image: torch.Tensor,
        encoded,
        spatial_prior: torch.Tensor,
        global_prior: torch.Tensor,
        local_route: torch.Tensor,
        *,
        adapters: bool,
    ) -> torch.Tensor:
        level1, level2, level3, latent = encoded
        global_route = self.latest_global_route
        if adapters and global_route is None:
            raise RuntimeError("DCFR-v3 global route was not evaluated")
        if adapters:
            latent = self.fre1(image, latent, spatial_prior, global_prior, local_route)
            level3 = self.skip_gate3(level3, spatial_prior, global_route)
        else:
            latent = self.fre1.forward_base(image, latent)
        decoded3 = self.up4_3(latent)
        decoded3 = self.reduce_chan_level3(torch.cat((decoded3, level3), dim=1))
        decoded3 = self.decoder_level3(decoded3)
        if adapters:
            decoded3 = self.fre2(
                image, decoded3, spatial_prior, global_prior, local_route
            )
            level2 = self.skip_gate2(level2, spatial_prior, global_route)
        else:
            decoded3 = self.fre2.forward_base(image, decoded3)
        decoded2 = self.up3_2(decoded3)
        decoded2 = self.reduce_chan_level2(torch.cat((decoded2, level2), dim=1))
        decoded2 = self.decoder_level2(decoded2)
        if adapters:
            decoded2 = self.fre3(
                image, decoded2, spatial_prior, global_prior, local_route
            )
            level1 = self.skip_gate1(level1, spatial_prior, global_route)
        else:
            decoded2 = self.fre3.forward_base(image, decoded2)
        decoded1 = self.up2_1(decoded2)
        decoded1 = self.decoder_level1(torch.cat((decoded1, level1), dim=1))
        decoded1 = self.refinement(decoded1)
        return self.output(decoded1) + image

    def adapter_diagnostics(self) -> dict[str, torch.Tensor]:
        diagnostics = super().adapter_diagnostics()
        route = self.latest_local_route
        if route is not None:
            confidence = HeterogeneousFrequencyExperts._confidence(route)
            entropy = -(
                route.clamp_min(1e-8) * route.clamp_min(1e-8).log()
            ).sum(dim=1)
            diagnostics.update(
                {
                    "dcfr_v3_local_confidence": confidence.mean().detach(),
                    "dcfr_v3_local_entropy": entropy.mean().detach(),
                    "dcfr_v3_local_route_spatial_std": route.detach()
                    .std(dim=(-2, -1))
                    .mean(),
                }
            )
        return diagnostics
