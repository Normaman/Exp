"""A complete AdaIR path plus separate LL and detail image residuals.

Low/high AFLB features condition the detail operator; only the IMAGE-domain
Haar transform defines the output band constraint. This is not a KBNet replica
or a claim of content/degradation disentanglement.
"""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.restoration_state.model import CorrectionHead, analysis, synthesis
from experiments.rgb_kba.operators import KernelBasisAggregation
from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR


ARMS = ("baseline", "rgb", "coarse", "conv", "high", "joint")
VERSION = 1
NEW_PREFIXES = ("_band_residual_", "band_rgb.", "band_detail.")


def split_residual(image):
    """Return true LL/detail coordinates, interleaved by RGB channel."""
    bands = analysis(image).reshape(image.shape[0], 3, 4, *analysis_size(image))
    return bands[:, :, 0], bands[:, :, 1:].flatten(1, 2)


def analysis_size(image):
    return tuple((n + 1) // 2 for n in image.shape[-2:])


def join_bands(low, detail):
    if low.ndim != 4 or low.shape[1] != 3 or detail.shape != (
            low.shape[0], 9, *low.shape[-2:]):
        raise ValueError("Expected LL[B,3,h,w] and details[B,9,h,w]")
    return torch.cat((low[:, :, None], detail.reshape(low.shape[0], 3, 3,
                                                    *low.shape[-2:])), 2).flatten(1, 2)


class DetailCorrection(nn.Module):
    """Matched high/joint KBA controls and a similar-size fixed-conv control.

    All controls use two C->d projections. In 'high', both receive H, so every
    parameter remains active while coefficients cannot depend on L. Coefficients
    mix GROUPED linear kernel responses, without a full-resolution unfold.
    """

    def __init__(self, channels, mode, width=24, bases=8, groups=4):
        super().__init__()
        if mode not in {"conv", "high", "joint"}:
            raise ValueError(mode)
        self.mode = mode
        self.low_project = nn.Sequential(nn.Conv2d(channels, width, 1), nn.GELU())
        self.high_project = nn.Sequential(nn.Conv2d(channels, width, 1), nn.GELU())
        if mode == "conv":
            self.local = nn.Sequential(
                nn.Conv2d(2 * width, width, 1), nn.GELU(),
                nn.Conv2d(width, 2 * width, 3, padding=1), nn.GELU())
            self.output = nn.Conv2d(2 * width, 9, 1)
        else:
            self.condition = nn.Sequential(
                nn.Conv2d(2 * width, width, 1), nn.GELU(),
                nn.Conv2d(width, width, 3, padding=1, groups=width), nn.GELU(),
                nn.Conv2d(width, bases, 1))
            self.aggregate = KernelBasisAggregation(width, bases, groups)
            self.output = nn.Conv2d(width, 9, 1)
        # One zero factor only: output head learns on the first update;
        # coefficient predictor/bases start receiving gradients thereafter.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, low, high, context="normal"):
        if low.shape != high.shape or context not in {"normal", "shift", "zero"}:
            raise ValueError("Invalid band features or context intervention")
        condition_low = high if self.mode == "high" else low
        if self.mode != "high":
            if context == "shift":
                condition_low = torch.roll(condition_low, (low.shape[-2] // 2,
                                                           low.shape[-1] // 2), (-2, -1))
            elif context == "zero":
                condition_low = condition_low * 0
        ql, qh = self.low_project(condition_low), self.high_project(high)
        if self.mode == "conv":
            return self.output(self.local(torch.cat((ql, qh), 1))), None
        coefficients = self.condition(torch.cat((ql, qh), 1)).float().softmax(1)
        return self.output(self.aggregate(qh, coefficients)), coefficients


class AdaIR(FrequencyAdaIR):
    def __init__(self, *args, configuration="band_residual_joint", detail_width=24,
                 bases=8, groups=4, **kwargs):
        arm = configuration.removeprefix("band_residual_")
        if arm not in ARMS:
            raise ValueError(f"Unknown band-residual arm: {configuration}")
        super().__init__(*args, configuration="frequency_fixed", **kwargs)
        self.band_arm = arm
        self.latest_band_stats = {}
        self.register_buffer("_band_residual_arm", torch.tensor(ARMS.index(arm)))
        self.register_buffer("_band_residual_version", torch.tensor(VERSION))
        if arm != "baseline":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 13621)
                # Same final RGB-head architecture as the previous RGB study;
                # the coarse proposals, carry, feedback and auxiliary losses
                # of that THREE-stage study are deliberately not transplanted.
                self.band_rgb = CorrectionHead(self.output.in_channels)
        if arm in {"conv", "high", "joint"}:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 13622)
                self.band_detail = DetailCorrection(self.fre3.para1.numel(), arm,
                                                    detail_width, bases, groups)

    def allowed_missing_from_original(self):
        return super().allowed_missing_from_original() + NEW_PREFIXES

    def is_adapter_parameter(self, name):
        return name.startswith(("band_rgb.", "band_detail."))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        marker, version = state.get("_band_residual_arm"), state.get("_band_residual_version")
        if marker is not None and not strict and int(marker) == 0 and self.band_arm != "baseline":
            if version is None or int(version) != VERSION:
                raise RuntimeError("Incompatible band-residual baseline version")
            state.pop("_band_residual_arm")
            state.pop("_band_residual_version")
            marker = None
        if marker is not None:
            if int(marker) != ARMS.index(self.band_arm):
                raise RuntimeError("Cannot load a different band-residual arm")
            if version is None or int(version) != VERSION:
                raise RuntimeError("Incompatible band-residual version")
            required = set(self.state_dict())
        else:
            if strict or any(key.startswith(NEW_PREFIXES) for key in state):
                raise RuntimeError("Missing band-residual arm marker")
            fixed = state.get("_state_study_arm")
            if fixed is not None:
                if int(fixed) != 0 or int(state.get("_state_study_version", -1)) != 1:
                    raise RuntimeError("Initialization requires the fixed baseline, not a progressive RGB model")
                state.pop("_state_study_arm")
                state.pop("_state_study_version")
                required = {key for key in self.state_dict() if not key.startswith(NEW_PREFIXES)}
            else:
                required = {key for key in self.state_dict()
                            if not key.startswith(self.allowed_missing_from_original())}
                cutoff_keys = {key for key in self.state_dict() if ".band_cutoff." in key}
                present = cutoff_keys & state.keys()
                if present and present != cutoff_keys:
                    raise RuntimeError("Incomplete fixed-frequency cutoff tensors")
        missing = required - state.keys()
        unexpected = state.keys() - self.state_dict().keys()
        if missing or unexpected:
            raise RuntimeError(f"Incomplete/mismatched backbone: missing={sorted(missing)[:5]}, "
                               f"unexpected={sorted(unexpected)[:5]}")
        return super().load_state_dict(state, strict=strict, assign=assign)

    def _backbone(self, image):
        enc1 = self.encoder_level1(self.patch_embed(image))
        enc2 = self.encoder_level2(self.down1_2(enc1))
        enc3 = self.encoder_level3(self.down2_3(enc2))
        latent = self.fre1(image, self.latent(self.down3_4(enc3)))
        dec3 = self.decoder_level3(self.reduce_chan_level3(torch.cat((self.up4_3(latent), enc3), 1)))
        dec3 = self.fre2(image, dec3)
        dec2 = self.decoder_level2(self.reduce_chan_level2(torch.cat((self.up3_2(dec3), enc2), 1)))
        # Exactly CartFreModule(mask).forward, exposing the already-computed
        # band features before FreRefine. No hooks or second FFT/attention pass.
        module = self.fre3
        resized = F.interpolate(image, dec2.shape[-2:], mode="bilinear", align_corners=False)
        high, low = module.fft(resized)
        high, low = module.channel_cross_l(high, dec2), module.channel_cross_h(low, dec2)
        aggregate = module.frequency_refine(low, high)
        dec2 = module.channel_cross_agg(dec2, aggregate) * module.para1 + dec2 * module.para2
        final = self.refinement(self.decoder_level1(torch.cat((self.up2_1(dec2), enc1), 1)))
        return image + self.output(final), final, low, high

    def forward_with_components(self, image, context="normal"):
        if image.ndim != 4 or image.shape[1] != 3 or any(n % 8 for n in image.shape[-2:]):
            raise ValueError("Expected RGB spatial dimensions divisible by eight")
        if context not in {"normal", "zero", "shift"}:
            raise ValueError(context)
        base, features, low, high = self._backbone(image)
        zero = torch.zeros_like(image, dtype=torch.float32)
        raw, coarse, detail, weights = zero, zero, zero, None
        if self.band_arm != "baseline":
            raw = synthesis(self.band_rgb(features, analysis(image, "rgb"),
                                           analysis(base, "rgb")), image.shape[-2:], "rgb")
            ll, details = split_residual(raw)
            coarse = synthesis(join_bands(ll, torch.zeros_like(details)), image.shape[-2:])
            if self.band_arm == "rgb":
                detail = synthesis(join_bands(torch.zeros_like(ll), details), image.shape[-2:])
            elif self.band_arm in {"conv", "high", "joint"}:
                details, weights = self.band_detail(low, high, context)
                detail = synthesis(join_bands(torch.zeros_like(ll), details), image.shape[-2:])
        residual = raw if self.band_arm == "rgb" else coarse + detail
        with torch.no_grad():
            self.latest_band_stats = dict(
                band_coarse_rms=coarse.square().mean().sqrt(),
                band_detail_rms=detail.square().mean().sqrt())
            if weights is not None:
                self.latest_band_stats["band_basis_entropy"] = -(
                    weights * weights.clamp_min(1e-12).log()).sum(1).mean()
        return dict(output=base.float() + residual, base=base.float(), rgb_raw=raw,
                    coarse=coarse, detail=detail)

    def forward(self, image, noise_emb=None):
        return self.forward_with_components(image)["output"]

    def adapter_diagnostics(self):
        return {**super().adapter_diagnostics(), **self.latest_band_stats}
