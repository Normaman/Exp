"""CRUR-v6: decoupled degradation priors and local utility gates.

The pretrained AdaIR prediction remains the identity path.  Five residual
experts propose task-specific corrections.  An image-level classifier models
the degradation family while independent sigmoid gates estimate whether each
expert is locally useful.  Their product weights the residual corrections,
which avoids the identity-versus-family competition of a single softmax.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.model_crur import RoutingOutput
from net.model_crur_v4 import BandResidualBlock, haar_dwt, haar_iwt
from net.model_crur_v5 import SmoothGainBiasExpert
from net.model_original_runtime import AdaIR as OriginalAdaIR


EXPERT_NAMES = ("identity", "denoise", "derain", "dehaze", "deblur", "enhance")


@dataclass
class DecoupledRoutingOutput(RoutingOutput):
    global_route_probabilities: torch.Tensor
    local_gate_probabilities: torch.Tensor


def _zero_last_convolution(module: nn.Module) -> None:
    convolutions = [layer for layer in module.modules() if isinstance(layer, nn.Conv2d)]
    if not convolutions:
        raise ValueError("expert must contain a Conv2d output layer")
    nn.init.zeros_(convolutions[-1].weight)
    if convolutions[-1].bias is not None:
        nn.init.zeros_(convolutions[-1].bias)


class DualDomainDenoiseExpert(nn.Module):
    """Correct noise jointly in Haar bands and full-resolution RGB space."""

    def __init__(self, hidden: int = 72):
        super().__init__()
        self.frequency_body = nn.Sequential(
            nn.Conv2d(24, hidden, 3, padding=1),
            nn.GELU(),
            BandResidualBlock(hidden),
            BandResidualBlock(hidden, dilation=2),
            nn.Conv2d(hidden, 12, 3, padding=1),
        )
        self.spatial_body = nn.Sequential(
            nn.Conv2d(9, hidden, 3, padding=1),
            nn.GELU(),
            BandResidualBlock(hidden),
            BandResidualBlock(hidden, dilation=2),
            BandResidualBlock(hidden, dilation=3),
            nn.Conv2d(hidden, 3, 3, padding=1),
        )
        self.low_frequency_scale = nn.Parameter(torch.tensor(0.1))
        self.spatial_scale = nn.Parameter(torch.tensor(0.25))
        _zero_last_convolution(self.frequency_body)
        _zero_last_convolution(self.spatial_body)

    def forward(self, degraded: torch.Tensor, restored: torch.Tensor) -> torch.Tensor:
        degraded_bands = haar_dwt(degraded)
        restored_bands = haar_dwt(restored)
        frequency_context = torch.cat(
            (*degraded_bands, *restored_bands), dim=1
        )
        predicted_bands = self.frequency_body(frequency_context).chunk(4, dim=1)
        frequency_correction = haar_iwt(
            self.low_frequency_scale.tanh() * predicted_bands[0],
            predicted_bands[1],
            predicted_bands[2],
            predicted_bands[3],
        )
        spatial_context = torch.cat(
            (degraded, restored, degraded - restored), dim=1
        )
        spatial_correction = self.spatial_body(spatial_context)
        return frequency_correction + self.spatial_scale.tanh() * spatial_correction


class MultiScaleDerainExpert(nn.Module):
    """Model sparse rain with directional and broad-context branches."""

    def __init__(self, hidden: int = 72):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(9, hidden, 3, padding=1), nn.GELU())
        self.horizontal = nn.Conv2d(
            hidden, hidden, (1, 11), padding=(0, 5), groups=hidden
        )
        self.vertical = nn.Conv2d(
            hidden, hidden, (11, 1), padding=(5, 0), groups=hidden
        )
        self.diagonal = nn.Conv2d(hidden, hidden, 7, padding=3, groups=hidden)
        self.coarse = nn.Sequential(
            BandResidualBlock(hidden, dilation=2),
            BandResidualBlock(hidden, dilation=4),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden * 4, hidden, 1),
            nn.GELU(),
            BandResidualBlock(hidden),
            BandResidualBlock(hidden, dilation=2),
            nn.Conv2d(hidden, 3, 3, padding=1),
        )
        _zero_last_convolution(self.fuse)

    def forward(self, degraded: torch.Tensor, restored: torch.Tensor) -> torch.Tensor:
        context = torch.cat((degraded, restored, degraded - restored), dim=1)
        feature = self.project(context)
        coarse = F.interpolate(
            feature, scale_factor=0.5, mode="bilinear", align_corners=False
        )
        coarse = self.coarse(coarse)
        coarse = F.interpolate(
            coarse, size=feature.shape[-2:], mode="bilinear", align_corners=False
        )
        directional = torch.cat(
            (
                self.horizontal(feature),
                self.vertical(feature),
                self.diagonal(feature),
                coarse,
            ),
            dim=1,
        )
        return self.fuse(directional)


class MultiScaleDeblurExpert(nn.Module):
    """Fuse full- and half-resolution context for long blur trajectories."""

    def __init__(self, hidden: int = 72):
        super().__init__()
        self.full_project = nn.Sequential(
            nn.Conv2d(15, hidden, 3, padding=1), nn.GELU()
        )
        self.full_body = nn.Sequential(
            BandResidualBlock(hidden),
            BandResidualBlock(hidden, dilation=2),
        )
        self.coarse_project = nn.Sequential(
            nn.Conv2d(15, hidden, 3, padding=1), nn.GELU()
        )
        self.coarse_body = nn.Sequential(
            BandResidualBlock(hidden, dilation=2),
            BandResidualBlock(hidden, dilation=3),
            BandResidualBlock(hidden, dilation=4),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden, 1),
            nn.GELU(),
            BandResidualBlock(hidden),
            BandResidualBlock(hidden, dilation=2),
            nn.Conv2d(hidden, 3, 3, padding=1),
        )
        _zero_last_convolution(self.fuse)

    @staticmethod
    def _low_pass(image: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(
            F.pad(image, (3, 3, 3, 3), mode="reflect"), 7, stride=1
        )

    def forward(self, degraded: torch.Tensor, restored: torch.Tensor) -> torch.Tensor:
        context = torch.cat(
            (
                degraded,
                restored,
                degraded - restored,
                degraded - self._low_pass(degraded),
                restored - self._low_pass(restored),
            ),
            dim=1,
        )
        full = self.full_body(self.full_project(context))
        coarse_context = F.interpolate(
            context, scale_factor=0.5, mode="bilinear", align_corners=False
        )
        coarse = self.coarse_body(self.coarse_project(coarse_context))
        coarse = F.interpolate(
            coarse, size=full.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.fuse(torch.cat((full, coarse), dim=1))


class DecoupledUtilityRouter(nn.Module):
    """Multiply a global family prior by independent local utility gates."""

    expert_names = EXPERT_NAMES

    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList(
            (
                nn.Identity(),
                DualDomainDenoiseExpert(),
                MultiScaleDerainExpert(),
                SmoothGainBiasExpert(haze=True),
                MultiScaleDeblurExpert(),
                SmoothGainBiasExpert(haze=False),
            )
        )
        self.expert_scale = nn.Parameter(torch.ones(len(self.experts) - 1, 1, 1))
        self.global_router = nn.Sequential(
            nn.Conv2d(16, 32, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(96, len(self.experts) - 1),
        )
        self.local_gate_router = nn.Sequential(
            nn.Conv2d(16, 48, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 48, 7, padding=3, groups=48),
            nn.GELU(),
            nn.Conv2d(48, len(self.experts) - 1, 1),
        )
        nn.init.normal_(self.global_router[-1].weight, std=1e-3)
        nn.init.zeros_(self.global_router[-1].bias)
        nn.init.zeros_(self.local_gate_router[-1].weight)
        # Conservative but non-saturated starting utility probability.
        nn.init.constant_(self.local_gate_router[-1].bias, -2.0)

    @staticmethod
    def _context(degraded: torch.Tensor, restored: torch.Tensor) -> torch.Tensor:
        degraded_bands = haar_dwt(degraded)
        restored_bands = haar_dwt(restored)
        size = degraded.shape[-2:]
        energies = []
        for bands in (degraded_bands, restored_bands):
            for band in bands[1:]:
                energy = band.abs().mean(dim=1, keepdim=True)
                energies.append(
                    F.interpolate(energy, size=size, mode="bilinear", align_corners=False)
                )
        low_difference = (degraded_bands[0] - restored_bands[0]).abs().mean(
            dim=1, keepdim=True
        )
        low_difference = F.interpolate(
            low_difference, size=size, mode="bilinear", align_corners=False
        )
        return torch.cat(
            (degraded, restored, (degraded - restored).abs(), *energies, low_difference),
            dim=1,
        )

    def forward(
        self, degraded: torch.Tensor, base_restored: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        corrections = torch.stack(
            [expert(degraded, base_restored) for expert in self.experts[1:]], dim=1
        )
        corrections = corrections * self.expert_scale.view(1, -1, 1, 1, 1)

        context = self._context(degraded, base_restored)
        global_probabilities = self.global_router(context).softmax(dim=1)
        gate_logits = self.local_gate_router(context)
        gate_logits = F.avg_pool2d(
            F.pad(gate_logits, (2, 2, 2, 2), mode="replicate"), 5, stride=1
        )
        local_gates = gate_logits.sigmoid()
        expert_weights = global_probabilities.unsqueeze(-1).unsqueeze(-1) * local_gates
        expert_weight_sum = expert_weights.sum(dim=1, keepdim=True)
        identity_weight = (1.0 - expert_weight_sum).clamp_min(0.0)
        route_probabilities = torch.cat((identity_weight, expert_weights), dim=1)
        routed_correction = (
            corrections * expert_weights.unsqueeze(2)
        ).sum(dim=1)
        correction_stack = torch.cat(
            (torch.zeros_like(base_restored).unsqueeze(1), corrections), dim=1
        )
        return (
            base_restored + routed_correction,
            correction_stack,
            route_probabilities,
            global_probabilities,
            local_gates,
        )


class AdaIR(OriginalAdaIR):
    """Official AdaIR plus decoupled counterfactual residual experts."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.utility_router = DecoupledUtilityRouter()

    def _route(self, inp_img: torch.Tensor, *, counterfactuals: bool):
        base_restored = super().forward(inp_img)
        restored, corrections, routes, global_probabilities, local_gates = (
            self.utility_router(inp_img, base_restored)
        )
        if not counterfactuals:
            return restored
        return DecoupledRoutingOutput(
            restored=restored,
            base_restored=base_restored,
            candidate_restorations=base_restored.unsqueeze(1) + corrections,
            route_probabilities=routes,
            global_route_probabilities=global_probabilities,
            local_gate_probabilities=local_gates,
        )

    def forward(
        self, inp_img: torch.Tensor, noise_emb: torch.Tensor | None = None
    ) -> torch.Tensor:
        del noise_emb
        return self._route(inp_img, counterfactuals=False)

    def forward_with_aux(self, inp_img: torch.Tensor) -> DecoupledRoutingOutput:
        output = self._route(inp_img, counterfactuals=True)
        assert isinstance(output, DecoupledRoutingOutput)
        return output
