"""DCFR-v2: degradation-specific heterogeneous frequency experts for AdaIR.

The official AdaIR path is kept intact.  Five zero-initialized residual experts
receive deliberately different frequency representations:

* denoise: high-frequency suppression evidence;
* derain: oriented high-frequency evidence;
* dehaze: low-frequency illumination/colour evidence;
* deblur: missing-detail (high-frequency) evidence; and
* enhance: a spatial illumination prior.

A supervised degradation prior selects the experts with sparsemax.  At
inference, low routing confidence continuously falls back to the official
prediction.  Every residual is bounded and zero at initialization, so loading
the official checkpoint still reproduces the official network exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.model_original_runtime import AdaIR as OriginalAdaIR
from net.model_original_runtime import FreModule as OriginalFreModule


FAMILY_NAMES = ("denoise", "derain", "dehaze", "deblur", "enhance")


@dataclass
class DCFRV2ValidationOutput:
    restored: torch.Tensor
    base_restored: torch.Tensor


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Differentiable Euclidean projection onto the probability simplex."""

    shifted = logits - logits.amax(dim=dim, keepdim=True)
    sorted_logits, _ = shifted.sort(dim=dim, descending=True)
    cumulative = sorted_logits.cumsum(dim)
    ranks = torch.arange(
        1,
        logits.shape[dim] + 1,
        device=logits.device,
        dtype=logits.dtype,
    )
    shape = [1] * logits.ndim
    shape[dim] = -1
    ranks = ranks.view(shape)
    support = 1 + ranks * sorted_logits > cumulative
    support_size = support.sum(dim=dim, keepdim=True).clamp_min(1)
    threshold = (cumulative.gather(dim, support_size - 1) - 1) / support_size
    return (shifted - threshold).clamp_min(0)


class DegradationPriorEncoderV2(nn.Module):
    """Combine spatial evidence with mean/std statistics for robust routing."""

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
            nn.Linear(spatial_dim * 2, global_dim),
            nn.GELU(),
            nn.Linear(global_dim, global_dim),
            nn.GELU(),
        )
        self.family_head = nn.Linear(global_dim, len(FAMILY_NAMES))
        # Begin with an unbiased route.  Expert teacher forcing supplies the
        # initial expert gradients while cross entropy trains this head.
        nn.init.zeros_(self.family_head.weight)
        nn.init.zeros_(self.family_head.bias)

    def forward(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spatial = self.body(image)
        mean = spatial.mean(dim=(2, 3))
        variance = (spatial - mean[:, :, None, None]).square().mean(dim=(2, 3))
        global_prior = self.global_head(torch.cat((mean, variance.add(1e-6).sqrt()), dim=1))
        return spatial, global_prior, self.family_head(global_prior)


class BoundedExpert(nn.Module):
    """Small expert whose feature correction is bounded and initially zero."""

    def __init__(self, dim: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, bias=False),
        )
        nn.init.zeros_(self.body[-1].weight)

    def forward(self, evidence: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        return 0.10 * self.body(torch.cat((evidence, feature), dim=1)).tanh()


class HeterogeneousFrequencyExperts(nn.Module):
    """Build degradation-specific evidence and sparsely fuse expert residuals."""

    def __init__(self, dim: int, prior_dim: int = 32, global_dim: int = 64):
        super().__init__()
        self.dim = dim
        self.experts = nn.ModuleList(BoundedExpert(dim) for _ in FAMILY_NAMES)
        self.illumination_projection = nn.Sequential(
            nn.Conv2d(prior_dim, dim, 1, bias=False),
            nn.GELU(),
        )
        self.direction_predictor = nn.Linear(global_dim, 1)
        nn.init.zeros_(self.direction_predictor.weight)
        nn.init.zeros_(self.direction_predictor.bias)
        self.latest_statistics: dict[str, torch.Tensor] = {}

    @staticmethod
    def _confidence(route: torch.Tensor) -> torch.Tensor:
        random_probability = 1.0 / len(FAMILY_NAMES)
        return (
            (route.amax(dim=1, keepdim=True) - random_probability)
            / (1.0 - random_probability)
        ).clamp(0.0, 1.0)

    def _frequency_evidence(
        self,
        embedded: torch.Tensor,
        spatial_prior: torch.Tensor,
        global_prior: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        batch, _, height, width = embedded.shape
        spectrum = torch.fft.rfft2(embedded.float(), norm="ortho")
        # Frequency grids and masks stay fp32 under AMP.  Half precision FFT
        # and very small Gaussian mask values are both unreliable on CUDA.
        dtype, device = torch.float32, global_prior.device
        frequency_y = torch.fft.fftfreq(height, device=device, dtype=dtype)
        frequency_x = torch.fft.rfftfreq(width, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(frequency_y, frequency_x, indexing="ij")
        grid_x = grid_x[None]
        grid_y = grid_y[None]

        radius = (grid_x.square() + grid_y.square() + 1e-12).sqrt()
        low_mask = torch.sigmoid((0.18 - radius) / 0.035)[:, None]
        high_mask = 1.0 - low_mask

        angle = (
            (math.pi / 3.0)
            * self.direction_predictor(global_prior).float().tanh()
        )
        cosine = angle.cos().view(batch, 1, 1)
        sine = angle.sin().view(batch, 1, 1)
        rotated_y = -sine * grid_x + cosine * grid_y
        directional_mask = high_mask * torch.exp(-rotated_y.square() / (2 * 0.065**2))[:, None]

        def invert(mask: torch.Tensor) -> torch.Tensor:
            return torch.fft.irfft2(
                spectrum * mask, s=(height, width), norm="ortho"
            ).to(embedded.dtype)

        low = invert(low_mask)
        high = invert(high_mask)
        directional = invert(directional_mask)
        resized_prior = F.interpolate(
            spatial_prior,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        illumination = self.illumination_projection(resized_prior)
        self.latest_statistics = {
            "low_mask_fraction": low_mask.mean().detach(),
            "direction_angle_abs": angle.abs().mean().detach(),
        }
        # The negative signs give suppression experts the correct inductive
        # bias; their learned projections remain free to select useful channels.
        return -high, -directional, low, high, illumination

    def forward(
        self,
        embedded: torch.Tensor,
        decoder_feature: torch.Tensor,
        spatial_prior: torch.Tensor,
        global_prior: torch.Tensor,
        route: torch.Tensor,
    ) -> torch.Tensor:
        evidence = self._frequency_evidence(embedded, spatial_prior, global_prior)
        candidates = torch.stack(
            [expert(source, decoder_feature) for expert, source in zip(self.experts, evidence)],
            dim=1,
        )
        confidence = self._confidence(route)
        correction = (
            candidates * route[:, :, None, None, None]
        ).sum(dim=1) * confidence[:, :, None, None]
        self.latest_statistics.update(
            {
                "confidence": confidence.mean().detach(),
                "correction_l1": correction.detach().abs().mean(),
                **{
                    f"route_{name}": route[:, index].mean().detach()
                    for index, name in enumerate(FAMILY_NAMES)
                },
            }
        )
        return correction


class FreModuleV2(OriginalFreModule):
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
        self.expert_bank = HeterogeneousFrequencyExperts(
            dim, prior_dim=prior_dim, global_dim=global_dim
        )

    def forward_base(self, image: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        return super().forward(image, feature)

    def forward(
        self,
        image: torch.Tensor,
        feature: torch.Tensor,
        spatial_prior: torch.Tensor,
        global_prior: torch.Tensor,
        route: torch.Tensor,
    ) -> torch.Tensor:
        base = self.forward_base(image, feature)
        resized = F.interpolate(
            image, size=feature.shape[-2:], mode="bilinear", align_corners=False
        )
        embedded = self.conv1(resized)
        return base + self.expert_bank(
            embedded, base, spatial_prior, global_prior, route
        )


class HeterogeneousSkipAdapter(nn.Module):
    """Task-isolated skip residuals; denoise/derain cannot alter skip paths."""

    ACTIVE_FAMILIES = (2, 3, 4)  # dehaze, deblur, enhance

    def __init__(self, dim: int, prior_dim: int = 32):
        super().__init__()
        hidden = max(dim // 4, 16)
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(dim + prior_dim, hidden, 1, bias=False),
                nn.GELU(),
                nn.Conv2d(hidden, dim, 3, padding=1, groups=hidden, bias=False)
                if dim % hidden == 0
                else nn.Conv2d(hidden, dim, 3, padding=1, bias=False),
                nn.GELU(),
                nn.Conv2d(dim, dim, 1, bias=False),
            )
            for _ in self.ACTIVE_FAMILIES
        )
        for expert in self.experts:
            nn.init.zeros_(expert[-1].weight)
        self.latest_residual_l1 = torch.tensor(0.0)

    def forward(
        self,
        skip: torch.Tensor,
        spatial_prior: torch.Tensor,
        route: torch.Tensor,
    ) -> torch.Tensor:
        prior = F.interpolate(
            spatial_prior,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        source = torch.cat((skip, prior), dim=1)
        candidates = torch.stack(
            [0.05 * expert(source).tanh() for expert in self.experts], dim=1
        )
        active_route = torch.stack(
            [route[:, family] for family in self.ACTIVE_FAMILIES], dim=1
        )
        confidence = HeterogeneousFrequencyExperts._confidence(route)
        residual = (
            candidates * active_route[:, :, None, None, None]
        ).sum(dim=1) * confidence[:, :, None, None]
        self.latest_residual_l1 = residual.detach().abs().mean()
        return skip + residual


class AdaIR(OriginalAdaIR):
    """Official AdaIR with safe, task-specific frequency residual experts."""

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
            raise ValueError("DCFR-v2 requires the AdaIR decoder")
        self.fre1 = FreModuleV2(dim * 8, heads[2], bias, inp_channels, prior_dim, global_dim)
        self.fre2 = FreModuleV2(dim * 4, heads[2], bias, inp_channels, prior_dim, global_dim)
        self.fre3 = FreModuleV2(dim * 2, heads[2], bias, inp_channels, prior_dim, global_dim)
        self.degradation_prior = DegradationPriorEncoderV2(prior_dim, global_dim)
        self.skip_gate3 = HeterogeneousSkipAdapter(dim * 4, prior_dim)
        self.skip_gate2 = HeterogeneousSkipAdapter(dim * 2, prior_dim)
        self.skip_gate1 = HeterogeneousSkipAdapter(dim, prior_dim)
        self.latest_family_logits: torch.Tensor | None = None
        self.latest_route: torch.Tensor | None = None

    @staticmethod
    def is_adapter_parameter(name: str) -> bool:
        return name.startswith("degradation_prior.") or name.startswith(
            ("fre1.expert_bank.", "fre2.expert_bank.", "fre3.expert_bank.", "skip_gate")
        )

    @staticmethod
    def is_decoder_parameter(name: str) -> bool:
        return name.startswith(
            (
                "up4_3.", "reduce_chan_level3.", "decoder_level3.",
                "up3_2.", "reduce_chan_level2.", "decoder_level2.",
                "up2_1.", "decoder_level1.", "refinement.", "output.",
            )
        )

    def _route(
        self,
        logits: torch.Tensor,
        family_targets: torch.Tensor | None,
        teacher_forcing: float,
    ) -> torch.Tensor:
        predicted = sparsemax(logits)
        if family_targets is None or teacher_forcing <= 0:
            return predicted
        supervised = F.one_hot(
            family_targets, num_classes=len(FAMILY_NAMES)
        ).to(predicted.dtype)
        return predicted.lerp(supervised, min(max(float(teacher_forcing), 0.0), 1.0))

    def _encode(self, image: torch.Tensor):
        level1 = self.encoder_level1(self.patch_embed(image))
        level2 = self.encoder_level2(self.down1_2(level1))
        level3 = self.encoder_level3(self.down2_3(level2))
        latent = self.latent(self.down3_4(level3))
        return level1, level2, level3, latent

    def _decode(
        self,
        image: torch.Tensor,
        encoded,
        spatial_prior: torch.Tensor,
        global_prior: torch.Tensor,
        route: torch.Tensor,
        *,
        adapters: bool,
    ) -> torch.Tensor:
        level1, level2, level3, latent = encoded
        if adapters:
            latent = self.fre1(image, latent, spatial_prior, global_prior, route)
            level3 = self.skip_gate3(level3, spatial_prior, route)
        else:
            latent = self.fre1.forward_base(image, latent)
        decoded3 = self.up4_3(latent)
        decoded3 = self.reduce_chan_level3(torch.cat((decoded3, level3), dim=1))
        decoded3 = self.decoder_level3(decoded3)
        if adapters:
            decoded3 = self.fre2(image, decoded3, spatial_prior, global_prior, route)
            level2 = self.skip_gate2(level2, spatial_prior, route)
        else:
            decoded3 = self.fre2.forward_base(image, decoded3)
        decoded2 = self.up3_2(decoded3)
        decoded2 = self.reduce_chan_level2(torch.cat((decoded2, level2), dim=1))
        decoded2 = self.decoder_level2(decoded2)
        if adapters:
            decoded2 = self.fre3(image, decoded2, spatial_prior, global_prior, route)
            level1 = self.skip_gate1(level1, spatial_prior, route)
        else:
            decoded2 = self.fre3.forward_base(image, decoded2)
        decoded1 = self.up2_1(decoded2)
        decoded1 = self.decoder_level1(torch.cat((decoded1, level1), dim=1))
        decoded1 = self.refinement(decoded1)
        return self.output(decoded1) + image

    def _priors_and_route(
        self,
        image: torch.Tensor,
        family_targets: torch.Tensor | None,
        teacher_forcing: float,
    ):
        spatial, global_prior, logits = self.degradation_prior(image)
        route = self._route(logits, family_targets, teacher_forcing)
        self.latest_family_logits = logits
        self.latest_route = route
        return spatial, global_prior, route

    def forward(
        self,
        image: torch.Tensor,
        noise_emb: torch.Tensor | None = None,
        *,
        family_targets: torch.Tensor | None = None,
        teacher_forcing: float = 0.0,
    ) -> torch.Tensor:
        del noise_emb
        encoded = self._encode(image)
        spatial, global_prior, route = self._priors_and_route(
            image, family_targets, teacher_forcing
        )
        return self._decode(
            image, encoded, spatial, global_prior, route, adapters=True
        )

    def forward_with_base(
        self,
        image: torch.Tensor,
        *,
        family_targets: torch.Tensor | None = None,
        teacher_forcing: float = 0.0,
    ) -> DCFRV2ValidationOutput:
        encoded = self._encode(image)
        spatial, global_prior, route = self._priors_and_route(
            image, family_targets, teacher_forcing
        )
        # The base branch is a moving, detached safety reference in stage 2.
        with torch.no_grad():
            base = self._decode(
                image, encoded, spatial, global_prior, route, adapters=False
            )
        restored = self._decode(
            image, encoded, spatial, global_prior, route, adapters=True
        )
        return DCFRV2ValidationOutput(restored=restored, base_restored=base)

    def adapter_diagnostics(self) -> dict[str, torch.Tensor]:
        diagnostics: dict[str, torch.Tensor] = {}
        for level, module in enumerate((self.fre1, self.fre2, self.fre3), start=1):
            diagnostics.update(
                {
                    f"dcfr_v2_{name}_level{level}": value
                    for name, value in module.expert_bank.latest_statistics.items()
                }
            )
        for level, module in zip((3, 2, 1), (self.skip_gate3, self.skip_gate2, self.skip_gate1)):
            diagnostics[f"dcfr_v2_skip_residual_l1_level{level}"] = module.latest_residual_l1
        return diagnostics
