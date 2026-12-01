"""CART-inspired task-conditioned frequency modulation for AdaIR.

This is an AdaIR adaptation, not a reproduction of CART's expert routers.
The three variants support controlled ablations:
``cart_mask`` (soft normalized FFT mask), ``cart_task`` (global task cue), and
``cart_full`` (global task cue plus local band/context modulation).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.model_original import AdaIR as OriginalAdaIR
from net.model_original import FreModule as OriginalFreModule


TASK_FAMILY_NAMES = ("denoise", "derain", "dehaze", "deblur", "enhance")


class CartFreModule(OriginalFreModule):
    """Original frequency module with differentiable normalized band masks."""

    def __init__(self, dim: int, num_heads: int, bias: bool, in_dim: int,
                 conditioning: str, task_dim: int):
        super().__init__(dim, num_heads=num_heads, bias=bias, in_dim=in_dim)
        self.conditioning = conditioning
        # The legacy integer-mask predictor is checkpoint-compatible but is
        # replaced by the differentiable, normalized-frequency cutoff below.
        self.rate_conv.requires_grad_(False)
        cutoff_hidden = max(dim // 8, 8)
        self.band_cutoff = nn.Sequential(
            nn.Conv2d(dim, cutoff_hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(cutoff_hidden, 2, 1, bias=True),
        )
        nn.init.zeros_(self.band_cutoff[-1].weight)
        nn.init.zeros_(self.band_cutoff[-1].bias)

        if conditioning in {"task", "full"}:
            self.task_modulator = nn.Linear(task_dim, 2 * dim)
            nn.init.zeros_(self.task_modulator.weight)
            nn.init.zeros_(self.task_modulator.bias)
        if conditioning == "full":
            hidden = max(dim // 8, 8)
            self.local_modulator = nn.Sequential(
                nn.Conv2d(3 * dim + task_dim, hidden, 1, bias=False),
                nn.GELU(),
                nn.Conv2d(hidden, 2 * dim, 3, padding=1, bias=True),
            )
            nn.init.zeros_(self.local_modulator[-1].weight)
            nn.init.zeros_(self.local_modulator[-1].bias)
        self.latest_frequency_stats: dict[str, torch.Tensor] = {}

    @staticmethod
    def _centered_frequency(size: int, device: torch.device) -> torch.Tensor:
        freq = torch.fft.fftfreq(size, device=device, dtype=torch.float32)
        return torch.roll(freq, shifts=size // 2) * 2.0

    def fft(self, x: torch.Tensor, n: int = 128):
        del n  # The cutoff is expressed in normalized frequency, not pixels.
        embedded = self.conv1(x)
        batch, _, height, width = embedded.shape
        pooled = F.adaptive_avg_pool2d(embedded, 1)
        # Start at a non-empty, scale-normalized cutoff. The sigmoid mask keeps
        # both the mask and its learned cutoff differentiable under AMP.
        cutoff = 0.06 + 0.12 * self.band_cutoff(pooled).float().sigmoid()
        fy = self._centered_frequency(height, embedded.device).view(1, height, 1)
        fx = self._centered_frequency(width, embedded.device).view(1, 1, width)
        cutoff_y = cutoff[:, 0, 0, 0].view(batch, 1, 1).clamp_min(1e-4)
        cutoff_x = cutoff[:, 1, 0, 0].view(batch, 1, 1).clamp_min(1e-4)
        radius = ((fy / cutoff_y).square() + (fx / cutoff_x).square() + 1e-12).sqrt()
        low_mask = torch.sigmoid((1.0 - radius) / 0.12).unsqueeze(1)

        spectrum = torch.fft.fft2(embedded.float(), norm="forward", dim=(-2, -1))
        shifted = self.shift(spectrum)

        def invert(mask: torch.Tensor) -> torch.Tensor:
            spatial = self.unshift(shifted * mask)
            return torch.fft.ifft2(spatial, norm="forward", dim=(-2, -1)).abs().to(embedded.dtype)

        low = invert(low_mask)
        high = invert(1.0 - low_mask)
        self.latest_frequency_stats = {
            "low_mask_fraction": low_mask.mean().detach(),
            "cutoff_y": cutoff_y.mean().detach(),
            "cutoff_x": cutoff_x.mean().detach(),
        }
        return high, low

    def _modulate(self, low: torch.Tensor, high: torch.Tensor,
                  feature: torch.Tensor, task_feature: torch.Tensor | None):
        if task_feature is None or self.conditioning == "mask":
            return low, high
        batch, channels, _, _ = low.shape
        global_delta = self.task_modulator(task_feature).view(batch, 2, channels, 1, 1)
        delta_low, delta_high = global_delta[:, 0], global_delta[:, 1]
        if self.conditioning == "full":
            expanded_task = task_feature[:, :, None, None].expand(-1, -1, *low.shape[-2:])
            local_delta = self.local_modulator(
                torch.cat((low, high, feature, expanded_task), dim=1)
            )
            local_low, local_high = local_delta.chunk(2, dim=1)
            delta_low = delta_low + local_low
            delta_high = delta_high + local_high
        return low * (1.0 + 0.1 * delta_low.tanh()), high * (1.0 + 0.1 * delta_high.tanh())

    def forward(self, x: torch.Tensor, y: torch.Tensor,
                task_feature: torch.Tensor | None = None) -> torch.Tensor:
        height, width = y.shape[-2:]
        x = F.interpolate(x, (height, width), mode="bilinear", align_corners=False)
        high, low = self.fft(x)
        high = self.channel_cross_l(high, y)
        low = self.channel_cross_h(low, y)
        low, high = self._modulate(low, high, y, task_feature)
        if hasattr(self.frequency_refine, "forward_with_context"):
            aggregate = self.frequency_refine.forward_with_context(
                low, high, image=x, restoration=y
            )
        else:
            aggregate = self.frequency_refine(low, high)
        output = self.channel_cross_agg(y, aggregate)
        return output * self.para1 + y * self.para2


class TaskFeatureEncoder(nn.Module):
    """Summarize bottleneck low/high responses and first/second moments."""

    def __init__(self, channels: int, task_dim: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(4 * channels, task_dim),
            nn.GELU(),
            nn.Linear(task_dim, task_dim),
            nn.GELU(),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        source = latent.detach()
        low = F.avg_pool2d(source, kernel_size=3, stride=1, padding=1)
        high = source - low
        mean = source.mean(dim=(2, 3))
        std = source.var(dim=(2, 3), unbiased=False).add(1e-6).sqrt()
        low_mean = low.mean(dim=(2, 3))
        high_mean = high.abs().mean(dim=(2, 3))
        return self.projection(torch.cat((low_mean, high_mean, mean, std), dim=1))


class AdaIR(OriginalAdaIR):
    """AdaIR with a soft mask and optional CART-inspired task conditioning."""

    def __init__(self, inp_channels: int = 3, out_channels: int = 3,
                 dim: int = 48, num_blocks: list[int] = [4, 6, 6, 8],
                 num_refinement_blocks: int = 4, heads: list[int] = [1, 2, 4, 8],
                 ffn_expansion_factor: float = 2.66, bias: bool = False,
                 LayerNorm_type: str = "WithBias", decoder: bool = True,
                 conditioning: str = "full", task_dim: int = 64):
        if conditioning not in {"mask", "task", "full"}:
            raise ValueError(f"Unknown CART AdaIR conditioning mode: {conditioning}")
        super().__init__(
            inp_channels=inp_channels, out_channels=out_channels, dim=dim,
            num_blocks=num_blocks, num_refinement_blocks=num_refinement_blocks,
            heads=heads, ffn_expansion_factor=ffn_expansion_factor, bias=bias,
            LayerNorm_type=LayerNorm_type, decoder=decoder,
        )
        self.conditioning = conditioning
        self.task_dim = task_dim
        if not decoder:
            raise ValueError("CART AdaIR requires the decoder")
        self.fre1 = CartFreModule(dim * 8, heads[2], bias, inp_channels, conditioning, task_dim)
        self.fre2 = CartFreModule(dim * 4, heads[2], bias, inp_channels, conditioning, task_dim)
        self.fre3 = CartFreModule(dim * 2, heads[2], bias, inp_channels, conditioning, task_dim)
        if conditioning in {"task", "full"}:
            self.task_feature = TaskFeatureEncoder(dim * 8, task_dim)
            self.task_classifier = nn.Linear(task_dim, len(TASK_FAMILY_NAMES))
        else:
            self.task_feature = None
            self.task_classifier = None
        self.latest_task_logits: torch.Tensor | None = None
        self.latest_task_feature: torch.Tensor | None = None

    @staticmethod
    def is_adapter_parameter(name: str) -> bool:
        return name.startswith((
            "task_feature.", "task_classifier.",
            "fre1.band_cutoff.", "fre2.band_cutoff.", "fre3.band_cutoff.",
            "fre1.task_modulator.", "fre2.task_modulator.", "fre3.task_modulator.",
            "fre1.local_modulator.", "fre2.local_modulator.", "fre3.local_modulator.",
        ))

    @classmethod
    def allowed_missing_from_original(cls) -> tuple[str, ...]:
        return (
            "task_feature.", "task_classifier.",
            "fre1.band_cutoff.", "fre2.band_cutoff.", "fre3.band_cutoff.",
            "fre1.task_modulator.", "fre2.task_modulator.", "fre3.task_modulator.",
            "fre1.local_modulator.", "fre2.local_modulator.", "fre3.local_modulator.",
        )

    @staticmethod
    def is_frequency_parameter(name: str) -> bool:
        # Legacy conv/score_gen/rate_conv are retained for checkpoint loading,
        # but are not used by the corrected frequency forward path.
        return name.startswith(("fre1.", "fre2.", "fre3.")) and not any(
            f".{unused}." in name for unused in ("conv", "score_gen", "rate_conv")
        )

    def adapter_diagnostics(self) -> dict[str, torch.Tensor]:
        diagnostics = {
            f"cart_{name}_level{level}": value
            for level, module in enumerate((self.fre1, self.fre2, self.fre3), start=1)
            for name, value in module.latest_frequency_stats.items()
        }
        if self.latest_task_logits is not None:
            predictions = self.latest_task_logits.softmax(dim=1)
            diagnostics["cart_task_confidence"] = predictions.amax(dim=1).mean().detach()
            diagnostics["cart_task_entropy"] = (
                -(predictions * predictions.clamp_min(1e-8).log()).sum(dim=1).mean().detach()
            )
        return diagnostics

    def forward(self, inp_img: torch.Tensor, noise_emb=None,
                task_targets: torch.Tensor | None = None) -> torch.Tensor:
        del noise_emb, task_targets  # Targets are only used by the training loss.
        enc1 = self.encoder_level1(self.patch_embed(inp_img))
        enc2 = self.encoder_level2(self.down1_2(enc1))
        enc3 = self.encoder_level3(self.down2_3(enc2))
        latent = self.latent(self.down3_4(enc3))

        task_feature = None
        if self.task_feature is not None:
            task_feature = self.task_feature(latent)
            self.latest_task_feature = task_feature
            self.latest_task_logits = self.task_classifier(task_feature)
        else:
            self.latest_task_feature = None
            self.latest_task_logits = None

        latent = self.fre1(inp_img, latent, task_feature)
        dec3 = self.decoder_level3(
            self.reduce_chan_level3(torch.cat((self.up4_3(latent), enc3), dim=1))
        )
        dec3 = self.fre2(inp_img, dec3, task_feature)
        dec2 = self.decoder_level2(
            self.reduce_chan_level2(torch.cat((self.up3_2(dec3), enc2), dim=1))
        )
        dec2 = self.fre3(inp_img, dec2, task_feature)
        dec1 = self.decoder_level1(torch.cat((self.up2_1(dec2), enc1), dim=1))
        dec1 = self.refinement(dec1)
        return self.output(dec1) + inp_img
