"""CRUR-v4: output-space Haar frequency experts for pretrained AdaIR."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.model_crur import RoutingOutput
from net.model_original_runtime import AdaIR as OriginalAdaIR


def haar_dwt(image: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Orthonormal 2D Haar transform returning LL, LH, HL and HH bands."""

    if image.shape[-2] % 2 or image.shape[-1] % 2:
        raise ValueError("Haar transform requires even spatial dimensions")
    a = image[..., 0::2, 0::2]
    b = image[..., 0::2, 1::2]
    c = image[..., 1::2, 0::2]
    d = image[..., 1::2, 1::2]
    return (
        (a + b + c + d) * 0.5,
        (-a - b + c + d) * 0.5,
        (-a + b - c + d) * 0.5,
        (a - b - c + d) * 0.5,
    )


def haar_iwt(
    ll: torch.Tensor,
    lh: torch.Tensor,
    hl: torch.Tensor,
    hh: torch.Tensor,
) -> torch.Tensor:
    """Inverse orthonormal 2D Haar transform."""

    if not (ll.shape == lh.shape == hl.shape == hh.shape):
        raise ValueError("all Haar bands must have the same shape")
    a = (ll - lh - hl + hh) * 0.5
    b = (ll - lh + hl - hh) * 0.5
    c = (ll + lh - hl - hh) * 0.5
    d = (ll + lh + hl + hh) * 0.5
    output = torch.empty(
        *ll.shape[:-2],
        ll.shape[-2] * 2,
        ll.shape[-1] * 2,
        dtype=ll.dtype,
        device=ll.device,
    )
    output[..., 0::2, 0::2] = a
    output[..., 0::2, 1::2] = b
    output[..., 1::2, 0::2] = c
    output[..., 1::2, 1::2] = d
    return output


def _zero_module_output(module: nn.Module) -> None:
    final = module[-1]
    if not isinstance(final, nn.Conv2d):
        raise TypeError("expert must end in Conv2d")
    nn.init.zeros_(final.weight)
    if final.bias is not None:
        nn.init.zeros_(final.bias)


class BandResidualBlock(nn.Module):
    """Increase band-space capacity without normalization-induced color shifts."""

    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.GELU(),
            nn.Conv2d(
                channels,
                channels,
                3,
                padding=dilation,
                dilation=dilation,
            ),
        )
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return feature + self.scale * self.body(feature)


class HighFrequencyDetailExpert(nn.Module):
    """Predict all three high-frequency Haar correction bands."""

    def __init__(self, hidden: int = 72):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(18, hidden, 3, padding=1),
            nn.GELU(),
            BandResidualBlock(hidden),
            BandResidualBlock(hidden),
            nn.Conv2d(hidden, 9, 3, padding=1),
        )
        _zero_module_output(self.body)

    def forward(self, high_context: torch.Tensor) -> torch.Tensor:
        return self.body(high_context)


class DirectionalFrequencyExpert(nn.Module):
    """Model rain and blur through horizontal/vertical band interactions."""

    def __init__(self, hidden: int = 72):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(18, hidden, 1),
            nn.GELU(),
        )
        self.horizontal = nn.Conv2d(
            hidden, hidden, (1, 9), padding=(0, 4), groups=hidden
        )
        self.vertical = nn.Conv2d(
            hidden, hidden, (9, 1), padding=(4, 0), groups=hidden
        )
        self.output = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden, 1),
            nn.GELU(),
            BandResidualBlock(hidden),
            BandResidualBlock(hidden, dilation=2),
            nn.Conv2d(hidden, 9, 3, padding=1),
        )
        _zero_module_output(self.output)

    def forward(self, high_context: torch.Tensor) -> torch.Tensor:
        feature = self.project(high_context)
        return self.output(
            torch.cat((self.horizontal(feature), self.vertical(feature)), dim=1)
        )


class LowFrequencyPhotometricExpert(nn.Module):
    """Predict a smooth low-frequency correction for haze and low light."""

    def __init__(self, hidden: int = 72):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(9, hidden, 3, padding=1),
            nn.GELU(),
            BandResidualBlock(hidden, dilation=2),
            BandResidualBlock(hidden, dilation=4),
            nn.Conv2d(hidden, 3, 3, padding=1),
        )
        _zero_module_output(self.body)

    def forward(self, low_context: torch.Tensor) -> torch.Tensor:
        return self.body(low_context)


class HaarRestorationUtilityRouter(nn.Module):
    """Generate and spatially route RGB corrections in disjoint Haar bands."""

    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList(
            (
                nn.Identity(),
                HighFrequencyDetailExpert(),
                DirectionalFrequencyExpert(),
                LowFrequencyPhotometricExpert(),
            )
        )
        self.expert_scale = nn.Parameter(torch.ones(4, 1, 1))
        self.expert_gates = nn.Parameter(torch.zeros(4, 1, 1))
        self.router = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 4, 1),
        )
        nn.init.normal_(self.router[-1].weight, std=1e-3)
        nn.init.zeros_(self.router[-1].bias)

    @staticmethod
    def _router_context(
        degraded: torch.Tensor,
        restored: torch.Tensor,
        degraded_bands: tuple[torch.Tensor, ...],
        restored_bands: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        size = degraded.shape[-2:]
        high_energies = []
        for bands in (degraded_bands, restored_bands):
            for band in bands[1:]:
                energy = band.abs().mean(dim=1, keepdim=True)
                high_energies.append(
                    F.interpolate(energy, size=size, mode="bilinear", align_corners=False)
                )
        low_difference = (degraded_bands[0] - restored_bands[0]).abs().mean(
            dim=1, keepdim=True
        )
        low_difference = F.interpolate(
            low_difference, size=size, mode="bilinear", align_corners=False
        )
        return torch.cat(
            (
                degraded,
                restored,
                (degraded - restored).abs(),
                *high_energies,
                low_difference,
            ),
            dim=1,
        )

    def forward(
        self,
        degraded: torch.Tensor,
        base_restored: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        degraded_bands = haar_dwt(degraded)
        restored_bands = haar_dwt(base_restored)
        high_context = torch.cat(
            (*degraded_bands[1:], *restored_bands[1:]), dim=1
        )
        low_context = torch.cat(
            (
                degraded_bands[0],
                restored_bands[0],
                degraded_bands[0] - restored_bands[0],
            ),
            dim=1,
        )

        detail_bands = self.experts[1](high_context).chunk(3, dim=1)
        directional_bands = self.experts[2](high_context).chunk(3, dim=1)
        photometric_low = self.experts[3](low_context)
        zero_low = torch.zeros_like(photometric_low)
        # Bilinear synthesis is used for the low-frequency branch instead of
        # critically sampled inverse-Haar synthesis.  It keeps illumination
        # and haze corrections smooth and avoids 2x2 blocking artifacts.
        photometric_correction = F.interpolate(
            photometric_low * 0.5,
            size=base_restored.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        corrections = torch.stack(
            (
                torch.zeros_like(base_restored),
                haar_iwt(zero_low, *detail_bands),
                haar_iwt(zero_low, *directional_bands),
                photometric_correction,
            ),
            dim=1,
        )
        corrections = corrections * self.expert_scale.view(1, 4, 1, 1, 1)

        context = self._router_context(
            degraded, base_restored, degraded_bands, restored_bands
        )
        route_logits = self.router(context)
        route_logits = F.avg_pool2d(
            F.pad(route_logits, (2, 2, 2, 2), mode="replicate"),
            kernel_size=5,
            stride=1,
        )
        probabilities = route_logits.softmax(dim=1)
        gates = self.expert_gates.tanh().view(1, 4, 1, 1, 1)
        routed_correction = (
            corrections * gates * probabilities.unsqueeze(2)
        ).sum(dim=1)
        return base_restored + routed_correction, corrections, probabilities


class AdaIR(OriginalAdaIR):
    """AdaIR with blind, output-space frequency correction experts."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.utility_router = HaarRestorationUtilityRouter()

    def _route(self, inp_img: torch.Tensor, *, counterfactuals: bool):
        base_restored = super().forward(inp_img)
        restored, corrections, probabilities = self.utility_router(
            inp_img, base_restored
        )
        if not counterfactuals:
            return restored
        candidates = base_restored.unsqueeze(1) + corrections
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
        return self._route(inp_img, counterfactuals=False)

    def forward_with_aux(self, inp_img: torch.Tensor) -> RoutingOutput:
        output = self._route(inp_img, counterfactuals=True)
        assert isinstance(output, RoutingOutput)
        return output
