"""CRUR-v5: globally identified, locally routed restoration experts."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.model_crur import RoutingOutput
from net.model_crur_v4 import BandResidualBlock, HighFrequencyDetailExpert, haar_dwt, haar_iwt
from net.model_original_runtime import AdaIR as OriginalAdaIR


@dataclass
class HierarchicalRoutingOutput(RoutingOutput):
    global_route_probabilities: torch.Tensor
    local_route_probabilities: torch.Tensor


def _zero_last_convolution(module: nn.Module) -> None:
    convolutions = [layer for layer in module.modules() if isinstance(layer, nn.Conv2d)]
    if not convolutions:
        raise ValueError("expert must contain a Conv2d output layer")
    nn.init.zeros_(convolutions[-1].weight)
    if convolutions[-1].bias is not None:
        nn.init.zeros_(convolutions[-1].bias)


class DenoiseExpert(nn.Module):
    """Predict an RGB correction strictly from high-frequency Haar bands."""

    def __init__(self):
        super().__init__()
        self.body = HighFrequencyDetailExpert(hidden=72)

    def forward(self, degraded: torch.Tensor, restored: torch.Tensor) -> torch.Tensor:
        degraded_bands = haar_dwt(degraded)
        restored_bands = haar_dwt(restored)
        context = torch.cat((*degraded_bands[1:], *restored_bands[1:]), dim=1)
        high_bands = self.body(context).chunk(3, dim=1)
        return haar_iwt(torch.zeros_like(high_bands[0]), *high_bands)


class DerainExpert(nn.Module):
    """Full-resolution directional expert for rain streaks of arbitrary angle."""

    def __init__(self, hidden: int = 72):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(9, hidden, 3, padding=1), nn.GELU())
        self.horizontal = nn.Conv2d(
            hidden, hidden, (1, 11), padding=(0, 5), groups=hidden
        )
        self.vertical = nn.Conv2d(
            hidden, hidden, (11, 1), padding=(5, 0), groups=hidden
        )
        self.diagonal = nn.Conv2d(
            hidden, hidden, 7, padding=3, groups=hidden
        )
        self.body = nn.Sequential(
            nn.Conv2d(hidden * 3, hidden, 1),
            nn.GELU(),
            BandResidualBlock(hidden),
            BandResidualBlock(hidden, dilation=2),
            BandResidualBlock(hidden, dilation=4),
            nn.Conv2d(hidden, 3, 3, padding=1),
        )
        _zero_last_convolution(self.body)

    def forward(self, degraded: torch.Tensor, restored: torch.Tensor) -> torch.Tensor:
        feature = self.project(
            torch.cat((degraded, restored, degraded - restored), dim=1)
        )
        directional = torch.cat(
            (
                self.horizontal(feature),
                self.vertical(feature),
                self.diagonal(feature),
            ),
            dim=1,
        )
        return self.body(directional)


class SmoothGainBiasExpert(nn.Module):
    """Estimate a smooth, content-dependent photometric RGB correction."""

    def __init__(self, *, haze: bool, hidden: int = 72):
        super().__init__()
        self.haze = haze
        self.body = nn.Sequential(
            nn.Conv2d(11, hidden, 3, padding=1),
            nn.GELU(),
            BandResidualBlock(hidden, dilation=2),
            BandResidualBlock(hidden, dilation=4),
            BandResidualBlock(hidden, dilation=6),
            nn.Conv2d(hidden, 6, 3, padding=1),
        )
        _zero_last_convolution(self.body)

    def forward(self, degraded: torch.Tensor, restored: torch.Tensor) -> torch.Tensor:
        luminance_degraded = degraded.mean(dim=1, keepdim=True)
        luminance_restored = restored.mean(dim=1, keepdim=True)
        context = torch.cat(
            (
                degraded,
                restored,
                degraded - restored,
                luminance_degraded,
                luminance_restored,
            ),
            dim=1,
        )
        # Work at half resolution and synthesize with bilinear interpolation so
        # illumination/transmission corrections cannot form patch boundaries.
        context = F.interpolate(
            context, scale_factor=0.5, mode="bilinear", align_corners=False
        )
        gain_bias = self.body(context)
        gain_bias = F.interpolate(
            gain_bias,
            size=restored.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        gain, bias = gain_bias.chunk(2, dim=1)
        reference = degraded if self.haze else restored
        return reference * torch.tanh(gain) + bias


class DeblurExpert(nn.Module):
    """Multi-scale full-RGB expert that can restore both edges and ringing."""

    def __init__(self, hidden: int = 72):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(15, hidden, 3, padding=1), nn.GELU())
        self.body = nn.Sequential(
            BandResidualBlock(hidden),
            BandResidualBlock(hidden, dilation=2),
            BandResidualBlock(hidden, dilation=3),
            BandResidualBlock(hidden, dilation=4),
            nn.Conv2d(hidden, 3, 3, padding=1),
        )
        _zero_last_convolution(self.body)

    @staticmethod
    def _low_pass(image: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(
            F.pad(image, (3, 3, 3, 3), mode="reflect"), 7, stride=1
        )

    def forward(self, degraded: torch.Tensor, restored: torch.Tensor) -> torch.Tensor:
        degraded_high = degraded - self._low_pass(degraded)
        restored_high = restored - self._low_pass(restored)
        context = torch.cat(
            (
                degraded,
                restored,
                degraded - restored,
                degraded_high,
                restored_high,
            ),
            dim=1,
        )
        return self.body(self.project(context))


class HierarchicalRestorationRouter(nn.Module):
    """Combine a degradation-level prior with counterfactual local utility."""

    expert_names = ("identity", "denoise", "derain", "dehaze", "deblur", "enhance")

    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList(
            (
                nn.Identity(),
                DenoiseExpert(),
                DerainExpert(),
                SmoothGainBiasExpert(haze=True),
                DeblurExpert(),
                SmoothGainBiasExpert(haze=False),
            )
        )
        self.expert_scale = nn.Parameter(torch.ones(len(self.experts), 1, 1))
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
        self.router = nn.Sequential(
            nn.Conv2d(16, 48, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 48, 7, padding=3, groups=48),
            nn.GELU(),
            nn.Conv2d(48, len(self.experts), 1),
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.router[-1].bias.data[0] = 1.0
        nn.init.normal_(self.global_router[-1].weight, std=1e-3)
        nn.init.zeros_(self.global_router[-1].bias)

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
        corrections = [torch.zeros_like(base_restored)]
        corrections.extend(
            expert(degraded, base_restored) for expert in self.experts[1:]
        )
        correction_stack = torch.stack(corrections, dim=1)
        correction_stack = correction_stack * self.expert_scale.view(1, -1, 1, 1, 1)

        context = self._context(degraded, base_restored)
        global_logits = self.global_router(context)
        local_logits = self.router(context)
        local_logits = F.avg_pool2d(
            F.pad(local_logits, (2, 2, 2, 2), mode="replicate"), 5, stride=1
        )
        global_probabilities = global_logits.softmax(dim=1)
        local_probabilities = local_logits.softmax(dim=1)
        # Global logits only choose among degradation families. Their centered
        # prior is added to the five non-identity paths; local utility alone
        # decides whether a pixel should retain the official identity output.
        global_prior = global_logits - global_logits.mean(dim=1, keepdim=True)
        combined_logits = torch.cat(
            (
                local_logits[:, :1],
                local_logits[:, 1:]
                + global_prior.unsqueeze(-1).unsqueeze(-1),
            ),
            dim=1,
        )
        probabilities = combined_logits.softmax(dim=1)
        routed_correction = (
            correction_stack * probabilities.unsqueeze(2)
        ).sum(dim=1)
        return (
            base_restored + routed_correction,
            correction_stack,
            probabilities,
            global_probabilities,
            local_probabilities,
        )


class AdaIR(OriginalAdaIR):
    """Official AdaIR plus five blind, hierarchically routed task experts."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.utility_router = HierarchicalRestorationRouter()

    def _route(self, inp_img: torch.Tensor, *, counterfactuals: bool):
        base_restored = super().forward(inp_img)
        restored, corrections, probabilities, global_probabilities, local_probabilities = (
            self.utility_router(inp_img, base_restored)
        )
        if not counterfactuals:
            return restored
        return HierarchicalRoutingOutput(
            restored=restored,
            base_restored=base_restored,
            candidate_restorations=base_restored.unsqueeze(1) + corrections,
            route_probabilities=probabilities,
            global_route_probabilities=global_probabilities,
            local_route_probabilities=local_probabilities,
        )

    def forward(
        self, inp_img: torch.Tensor, noise_emb: torch.Tensor | None = None
    ) -> torch.Tensor:
        del noise_emb
        return self._route(inp_img, counterfactuals=False)

    def forward_with_aux(self, inp_img: torch.Tensor) -> HierarchicalRoutingOutput:
        output = self._route(inp_img, counterfactuals=True)
        assert isinstance(output, HierarchicalRoutingOutput)
        return output
