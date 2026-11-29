"""DCFR: degradation-conditioned continuous frequency routing for AdaIR.

This variant preserves every parameter and operation of the official AdaIR
backbone, then adds two zero-initialized feature adapters:

* a resolution-independent, differentiable soft FFT partition at each of the
  three decoder scales; and
* degradation-conditioned purification gates on the encoder skip features.

Consequently, loading an official AdaIR checkpoint produces exactly the
official prediction before the new modules are trained.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.model_original_runtime import AdaIR as OriginalAdaIR
from net.model_original_runtime import FreModule as OriginalFreModule


@dataclass
class DCFRValidationOutput:
    """Adapted and official-backbone predictions from a shared encoder pass."""

    restored: torch.Tensor
    base_restored: torch.Tensor


class DegradationPriorEncoder(nn.Module):
    """Extract one global degradation token and one spatial degradation map."""

    def __init__(self, spatial_dim: int = 32, global_dim: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, spatial_dim, 3, stride=2, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(
                spatial_dim,
                spatial_dim,
                3,
                stride=2,
                padding=1,
                groups=spatial_dim,
                bias=False,
            ),
            nn.Conv2d(spatial_dim, spatial_dim, 1, bias=False),
            nn.GELU(),
        )
        self.global_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(spatial_dim, global_dim),
            nn.GELU(),
        )
        self.family_head = nn.Linear(global_dim, 5)

    def forward(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spatial = self.body(image)
        global_prior = self.global_head(spatial)
        return spatial, global_prior, self.family_head(global_prior)


class ContinuousFrequencyRouter(nn.Module):
    """Route complex spectra through conditioned low/high soft bands.

    The predicted ellipse is defined in normalized frequency coordinates, so
    its behavior does not depend on a magic pixel threshold or crop size.
    Multiplication happens in the complex domain and ``irfft2`` restores the
    signed spatial signal without taking an absolute value.
    """

    def __init__(self, dim: int, prior_dim: int = 32, global_dim: int = 64):
        super().__init__()
        self.dim = dim
        self.latest_statistics: dict[str, torch.Tensor] = {}
        # x/y cutoffs, transition softness, and ellipse orientation.
        self.band_predictor = nn.Linear(global_dim, 4)
        nn.init.zeros_(self.band_predictor.weight)
        nn.init.zeros_(self.band_predictor.bias)

        self.channel_router = nn.Linear(global_dim, dim * 2)
        nn.init.zeros_(self.channel_router.weight)
        nn.init.zeros_(self.channel_router.bias)

        hidden = max(prior_dim // 2, 8)
        self.spatial_router = nn.Sequential(
            nn.Conv2d(prior_dim + 2, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 2, 1),
        )
        nn.init.zeros_(self.spatial_router[-1].weight)
        nn.init.zeros_(self.spatial_router[-1].bias)

        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, bias=False),
        )
        # Exact official-AdaIR behavior at initialization while retaining a
        # direct gradient for the final projection on the first update.
        nn.init.zeros_(self.fuse[-1].weight)

    def band_parameters(self, global_prior: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.band_predictor(global_prior)
        cutoff_x = 0.08 + 0.42 * raw[:, 0].sigmoid()
        cutoff_y = 0.08 + 0.42 * raw[:, 1].sigmoid()
        softness = 0.02 + 0.18 * raw[:, 2].sigmoid()
        angle = (math.pi / 2.0) * raw[:, 3].tanh()
        return {
            "cutoff_x": cutoff_x,
            "cutoff_y": cutoff_y,
            "softness": softness,
            "angle": angle,
        }

    def soft_masks(
        self,
        global_prior: torch.Tensor,
        height: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return complementary Bx1xHx(W//2+1) soft spectral masks."""

        parameters = self.band_parameters(global_prior)
        dtype = global_prior.dtype
        device = global_prior.device
        frequency_y = torch.fft.fftfreq(height, device=device, dtype=dtype)
        frequency_x = torch.fft.rfftfreq(width, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(frequency_y, frequency_x, indexing="ij")
        grid_x = grid_x.unsqueeze(0)
        grid_y = grid_y.unsqueeze(0)

        cosine = parameters["angle"].cos().view(-1, 1, 1)
        sine = parameters["angle"].sin().view(-1, 1, 1)
        rotated_x = cosine * grid_x + sine * grid_y
        rotated_y = -sine * grid_x + cosine * grid_y
        radius = torch.sqrt(
            (rotated_x / parameters["cutoff_x"].view(-1, 1, 1)).square()
            + (rotated_y / parameters["cutoff_y"].view(-1, 1, 1)).square()
            + 1e-12
        )
        low = torch.sigmoid(
            (1.0 - radius) / parameters["softness"].view(-1, 1, 1)
        ).unsqueeze(1)
        return low, 1.0 - low

    def forward(
        self,
        embedded_image: torch.Tensor,
        decoder_feature: torch.Tensor,
        spatial_prior: torch.Tensor,
        global_prior: torch.Tensor,
    ) -> torch.Tensor:
        batch, _, height, width = embedded_image.shape
        # Arbitrary-size half-precision CUDA FFT is unsupported. Keeping only
        # the spectral transform in fp32 is both stable and AMP-compatible.
        spectrum = torch.fft.rfft2(embedded_image.float(), norm="ortho")
        low_mask, high_mask = self.soft_masks(
            global_prior.float(), height=height, width=width
        )
        band_parameters = self.band_parameters(global_prior.float())
        self.latest_statistics = {
            "cutoff_x": band_parameters["cutoff_x"].mean().detach(),
            "cutoff_y": band_parameters["cutoff_y"].mean().detach(),
            "softness": band_parameters["softness"].mean().detach(),
            "angle_abs": band_parameters["angle"].abs().mean().detach(),
            "low_mask_fraction": low_mask.mean().detach(),
        }
        low = torch.fft.irfft2(
            spectrum * low_mask, s=(height, width), norm="ortho"
        ).to(embedded_image.dtype)
        high = torch.fft.irfft2(
            spectrum * high_mask, s=(height, width), norm="ortho"
        ).to(embedded_image.dtype)

        channel_gains = 2.0 * self.channel_router(global_prior).sigmoid()
        channel_gains = channel_gains.view(batch, 2, self.dim, 1, 1)

        resized_prior = F.interpolate(
            spatial_prior,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        feature_statistics = torch.cat(
            (
                decoder_feature.mean(dim=1, keepdim=True),
                decoder_feature.amax(dim=1, keepdim=True),
            ),
            dim=1,
        )
        spatial_gains = 2.0 * self.spatial_router(
            torch.cat((resized_prior, feature_statistics), dim=1)
        ).sigmoid()

        low = low * channel_gains[:, 0] * spatial_gains[:, 0:1]
        high = high * channel_gains[:, 1] * spatial_gains[:, 1:2]
        return self.fuse(torch.cat((low, high), dim=1))


class FreModule(OriginalFreModule):
    """Official FMoM followed by a zero-initialized continuous adapter."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        bias: bool,
        in_dim: int = 3,
        prior_dim: int = 32,
        global_dim: int = 64,
    ):
        super().__init__(dim, num_heads=num_heads, bias=bias, in_dim=in_dim)
        self.adapter = ContinuousFrequencyRouter(
            dim, prior_dim=prior_dim, global_dim=global_dim
        )
        self.latest_correction_l1 = torch.tensor(0.0)

    def forward_base(self, image: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        return super().forward(image, feature)

    def forward(
        self,
        image: torch.Tensor,
        feature: torch.Tensor,
        spatial_prior: torch.Tensor,
        global_prior: torch.Tensor,
    ) -> torch.Tensor:
        base = self.forward_base(image, feature)
        resized_image = F.interpolate(
            image,
            size=feature.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        embedded = self.conv1(resized_image)
        correction = self.adapter(
            embedded, base, spatial_prior=spatial_prior, global_prior=global_prior
        )
        self.latest_correction_l1 = correction.detach().abs().mean()
        return base + correction


class DegradationAwareSkipGate(nn.Module):
    """Bounded, zero-initialized purification of an encoder skip feature."""

    def __init__(self, dim: int, prior_dim: int = 32, global_dim: int = 64):
        super().__init__()
        self.latest_modulation_l1 = torch.tensor(0.0)
        hidden = max(dim // 4, 16)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(prior_dim + 2, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1),
        )
        self.global_gate = nn.Linear(global_dim, dim)
        nn.init.zeros_(self.spatial_gate[-1].weight)
        nn.init.zeros_(self.spatial_gate[-1].bias)
        nn.init.zeros_(self.global_gate.weight)
        nn.init.zeros_(self.global_gate.bias)

    def forward(
        self,
        skip: torch.Tensor,
        spatial_prior: torch.Tensor,
        global_prior: torch.Tensor,
    ) -> torch.Tensor:
        prior = F.interpolate(
            spatial_prior,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        statistics = torch.cat(
            (skip.mean(dim=1, keepdim=True), skip.amax(dim=1, keepdim=True)),
            dim=1,
        )
        logits = self.spatial_gate(torch.cat((prior, statistics), dim=1))
        logits = logits + self.global_gate(global_prior).unsqueeze(-1).unsqueeze(-1)
        # At initialization tanh(0)=0, so the official skip is unchanged.
        modulation = 0.25 * logits.tanh()
        self.latest_modulation_l1 = modulation.detach().abs().mean()
        return skip * (1.0 - modulation)


class AdaIR(OriginalAdaIR):
    """Official AdaIR with degradation-conditioned frequency routing."""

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
        )
        if not decoder:
            raise ValueError("DCFR requires the AdaIR decoder")
        self.fre1 = FreModule(
            dim * 2**3,
            num_heads=heads[2],
            bias=bias,
            in_dim=inp_channels,
            prior_dim=prior_dim,
            global_dim=global_dim,
        )
        self.fre2 = FreModule(
            dim * 2**2,
            num_heads=heads[2],
            bias=bias,
            in_dim=inp_channels,
            prior_dim=prior_dim,
            global_dim=global_dim,
        )
        self.fre3 = FreModule(
            dim * 2**1,
            num_heads=heads[2],
            bias=bias,
            in_dim=inp_channels,
            prior_dim=prior_dim,
            global_dim=global_dim,
        )
        self.degradation_prior = DegradationPriorEncoder(
            spatial_dim=prior_dim, global_dim=global_dim
        )
        self.skip_gate3 = DegradationAwareSkipGate(
            dim * 2**2, prior_dim=prior_dim, global_dim=global_dim
        )
        self.skip_gate2 = DegradationAwareSkipGate(
            dim * 2**1, prior_dim=prior_dim, global_dim=global_dim
        )
        self.skip_gate1 = DegradationAwareSkipGate(
            dim, prior_dim=prior_dim, global_dim=global_dim
        )
        self.latest_family_logits: torch.Tensor | None = None

    @staticmethod
    def is_adapter_parameter(name: str) -> bool:
        return name.startswith("degradation_prior.") or name.startswith(
            ("fre1.adapter.", "fre2.adapter.", "fre3.adapter.", "skip_gate")
        )

    def _encode(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        level1 = self.encoder_level1(self.patch_embed(image))
        level2 = self.encoder_level2(self.down1_2(level1))
        level3 = self.encoder_level3(self.down2_3(level2))
        latent = self.latent(self.down3_4(level3))
        return level1, level2, level3, latent

    def _decode(
        self,
        image: torch.Tensor,
        encoded: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        spatial_prior: torch.Tensor,
        global_prior: torch.Tensor,
        *,
        adapters: bool,
    ) -> torch.Tensor:
        level1, level2, level3, latent = encoded
        if adapters:
            latent = self.fre1(image, latent, spatial_prior, global_prior)
            level3_skip = self.skip_gate3(level3, spatial_prior, global_prior)
        else:
            latent = self.fre1.forward_base(image, latent)
            level3_skip = level3

        decoded3 = self.up4_3(latent)
        decoded3 = self.reduce_chan_level3(torch.cat((decoded3, level3_skip), dim=1))
        decoded3 = self.decoder_level3(decoded3)
        if adapters:
            decoded3 = self.fre2(image, decoded3, spatial_prior, global_prior)
            level2_skip = self.skip_gate2(level2, spatial_prior, global_prior)
        else:
            decoded3 = self.fre2.forward_base(image, decoded3)
            level2_skip = level2

        decoded2 = self.up3_2(decoded3)
        decoded2 = self.reduce_chan_level2(torch.cat((decoded2, level2_skip), dim=1))
        decoded2 = self.decoder_level2(decoded2)
        if adapters:
            decoded2 = self.fre3(image, decoded2, spatial_prior, global_prior)
            level1_skip = self.skip_gate1(level1, spatial_prior, global_prior)
        else:
            decoded2 = self.fre3.forward_base(image, decoded2)
            level1_skip = level1

        decoded1 = self.up2_1(decoded2)
        decoded1 = self.decoder_level1(torch.cat((decoded1, level1_skip), dim=1))
        decoded1 = self.refinement(decoded1)
        return self.output(decoded1) + image

    def forward(self, image: torch.Tensor, noise_emb: torch.Tensor | None = None):
        del noise_emb
        encoded = self._encode(image)
        spatial_prior, global_prior, family_logits = self.degradation_prior(image)
        self.latest_family_logits = family_logits
        return self._decode(
            image,
            encoded,
            spatial_prior,
            global_prior,
            adapters=True,
        )

    def forward_with_base(self, image: torch.Tensor) -> DCFRValidationOutput:
        """Evaluate adapted/base decoders while sharing the expensive encoder."""

        encoded = self._encode(image)
        spatial_prior, global_prior, family_logits = self.degradation_prior(image)
        self.latest_family_logits = family_logits
        base = self._decode(
            image,
            encoded,
            spatial_prior,
            global_prior,
            adapters=False,
        )
        restored = self._decode(
            image,
            encoded,
            spatial_prior,
            global_prior,
            adapters=True,
        )
        return DCFRValidationOutput(restored=restored, base_restored=base)

    def adapter_diagnostics(self) -> dict[str, torch.Tensor]:
        """Return detached scalar diagnostics from the latest adapted pass."""

        diagnostics: dict[str, torch.Tensor] = {}
        for level, module in enumerate((self.fre1, self.fre2, self.fre3), start=1):
            diagnostics[f"dcfr_frequency_correction_l1_level{level}"] = (
                module.latest_correction_l1
            )
            diagnostics.update(
                {
                    f"dcfr_{name}_level{level}": value
                    for name, value in module.adapter.latest_statistics.items()
                }
            )
        for level, module in zip(
            (3, 2, 1), (self.skip_gate3, self.skip_gate2, self.skip_gate1)
        ):
            diagnostics[f"dcfr_skip_modulation_l1_level{level}"] = (
                module.latest_modulation_l1
            )
        return diagnostics
