"""Image-grounded progressive updates with matched RGB/frequency controls.

No target enters forward. The same heads, supervision and initialization are
used in every non-baseline arm. Haar coordinates are NOT a novelty claim.
"""

import torch
from torch import nn
from torch.nn import functional as F

from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR

ARMS = ("baseline", "rgb", "band", "demand", "no_feedback", "no_aux")
VERSION = 1


def resize(image, size):
    if image.shape[-2:] == tuple(size):
        return image
    # Downsampling suppresses aliasing; scale comparisons use this same rule.
    # CPU/CUDA antialiased resize does not uniformly support BF16/FP16.
    # Keep state transport and its gradients in FP32 under mixed precision.
    with torch.autocast(device_type=image.device.type, enabled=False):
        return F.interpolate(image.float(), size=size, mode="bilinear", align_corners=False,
                             antialias=True)


def analysis(image, basis="haar"):
    """Orthonormal 2x2 Haar, or equally sized invertible RGB packing.

    Layout is [channel, LL/LH/HL/HH, height/2, width/2]. Odd edges are
    replicated and removed by synthesis; all arithmetic stays FP32 under AMP.
    """
    image = image.float()
    h, w = image.shape[-2:]
    image = F.pad(image, (0, w % 2, 0, h % 2), mode="replicate")
    packed = F.pixel_unshuffle(image, 2)
    if basis == "rgb":
        return packed
    if basis != "haar":
        raise ValueError(basis)
    a, b, c, d = packed.reshape(image.shape[0], image.shape[1], 4,
                                image.shape[-2] // 2, image.shape[-1] // 2).unbind(2)
    return torch.stack((a+b+c+d, a-b+c-d, a+b-c-d, a-b-c+d), 2).flatten(1, 2) / 2


def synthesis(coefficients, size, basis="haar"):
    value = coefficients.float()
    if basis == "haar":
        ll, lh, hl, hh = value.reshape(value.shape[0], -1, 4, *value.shape[-2:]).unbind(2)
        value = torch.stack((ll+lh+hl+hh, ll-lh+hl-hh,
                             ll+lh-hl-hh, ll-lh-hl+hh), 2).flatten(1, 2) / 2
    elif basis != "rgb":
        raise ValueError(basis)
    return F.pixel_shuffle(value, 2)[..., :size[0], :size[1]]


class CorrectionHead(nn.Module):
    def __init__(self, dim, width=32):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(dim + 24, width, 1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width), nn.GELU(),
            nn.Conv2d(width, 12, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features, observation, state):
        return self.layers(torch.cat((resize(features, state.shape[-2:]), observation, state), 1))


class AdaIR(FrequencyAdaIR):
    def __init__(self, *args, configuration="state_demand", **kwargs):
        arm = configuration.removeprefix("state_")
        if arm not in ARMS:
            raise ValueError(f"Unknown restoration-state arm: {configuration}")
        super().__init__(*args, configuration="frequency_fixed", **kwargs)
        self.state_arm = arm
        self.basis = "rgb" if arm == "rgb" else "haar"
        self.capture_stages = False
        self.latest_stages = None
        self.register_buffer("_state_study_arm", torch.tensor(ARMS.index(arm)))
        self.register_buffer("_state_study_version", torch.tensor(VERSION))
        if arm != "baseline":
            dims = [self.fre2.para1.numel(), self.fre3.para1.numel(), self.output.in_channels]
            # Preserve data RNG across arms, including the no-module baseline.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 781)
                self.state_proposals = nn.ModuleList(nn.Conv2d(dim, 3, 1) for dim in dims[:2])
                self.state_updates = nn.ModuleList(CorrectionHead(dim) for dim in dims)
                self.state_feedback = nn.ModuleList(nn.Conv2d(12, dim, 1) for dim in dims[:2])
                # The pretrained final head already predicts a complete
                # residual. Learn how much coarse residual to carry, rather
                # than unconditionally adding the same correction twice.
                self.state_carry = nn.Parameter(torch.zeros(2))
                for module in (*self.state_proposals, *self.state_feedback):
                    nn.init.zeros_(module.weight)
                    nn.init.zeros_(module.bias)

    def allowed_missing_from_original(self):
        return super().allowed_missing_from_original() + (
            "_state_study_arm", "_state_study_version", "state_proposals.",
            "state_updates.", "state_feedback.", "state_carry")

    def is_adapter_parameter(self, name):
        return name.startswith(("state_proposals.", "state_updates.", "state_feedback.", "state_carry"))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        marker = state_dict.get("_state_study_arm")
        version = state_dict.get("_state_study_version")
        if marker is not None and int(marker) != ARMS.index(self.state_arm):
            raise RuntimeError("Cannot load a different restoration-state arm")
        if version is not None and int(version) != VERSION:
            raise RuntimeError("Incompatible restoration-state version")
        if not strict and marker is None:
            # Only complete original/B0 initialization is accepted. Never
            # silently adopt a partially missing experimental checkpoint.
            if any(key.startswith(("state_", "_state_")) for key in state_dict):
                raise RuntimeError("Experimental checkpoint missing its arm marker")
            common = [key for key in self.state_dict()
                      if not key.startswith(self.allowed_missing_from_original())]
            missing = [key for key in common if key not in state_dict]
            if missing:
                raise RuntimeError(f"Incomplete backbone: {missing[:5]}")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, image, noise_emb=None):
        del noise_emb
        output, stages = self.forward_with_stages(image)
        self.latest_stages = stages if self.capture_stages else None
        return output

    def forward_with_stages(self, image, intervention="normal"):
        if intervention not in {"normal", "zero", "spatial_shift"}:
            raise ValueError(intervention)
        if image.ndim != 4 or image.shape[1] != 3 or any(n % 8 for n in image.shape[-2:]):
            raise ValueError("Expected RGB images with spatial sizes divisible by eight")
        if self.state_arm == "baseline":
            return super().forward(image), []
        stages = []
        previous_residual = None

        def update(features, stage, proposal):
            nonlocal previous_residual
            observation = resize(image, features.shape[-2:])
            carried = (0 if previous_residual is None else
                       self.state_carry[stage - 1].tanh() * resize(previous_residual, features.shape[-2:]))
            before = observation + carried + proposal.float()
            coefficients = self.state_updates[stage](
                features, analysis(observation, self.basis), analysis(before, self.basis)).float()
            correction = synthesis(coefficients, before.shape[-2:], self.basis)
            after = before + correction
            previous_residual = after - observation
            stages.append(dict(before=before, after=after, correction=correction))
            if stage < 2:
                # Both signals are image-grounded. "Demand" is the estimated
                # correction BEFORE this update, not the unknown error after it.
                signal = previous_residual if self.state_arm in {"rgb", "band"} else correction
                feedback = self.state_feedback[stage](analysis(signal, self.basis))
                feedback = resize(feedback, features.shape[-2:])
                if self.state_arm == "no_feedback" or intervention == "zero":
                    feedback = feedback * 0
                elif intervention == "spatial_shift":
                    feedback = torch.roll(feedback, (feedback.shape[-2] // 2,
                                                      feedback.shape[-1] // 2), (-2, -1))
                features = features + feedback
            return features, after

        enc1 = self.encoder_level1(self.patch_embed(image))
        enc2 = self.encoder_level2(self.down1_2(enc1))
        enc3 = self.encoder_level3(self.down2_3(enc2))
        latent = self.fre1(image, self.latent(self.down3_4(enc3)))
        dec3 = self.decoder_level3(self.reduce_chan_level3(torch.cat((self.up4_3(latent), enc3), 1)))
        dec3 = self.fre2(image, dec3)
        dec3, _ = update(dec3, 0, self.state_proposals[0](dec3))
        dec2 = self.decoder_level2(self.reduce_chan_level2(torch.cat((self.up3_2(dec3), enc2), 1)))
        dec2 = self.fre3(image, dec2)
        dec2, _ = update(dec2, 1, self.state_proposals[1](dec2))
        dec1 = self.refinement(self.decoder_level1(torch.cat((self.up2_1(dec2), enc1), 1)))
        _, output = update(dec1, 2, self.output(dec1))
        return output, stages

    def adapter_diagnostics(self):
        result = super().adapter_diagnostics()
        if self.state_arm != "baseline":
            result.update({f"state_carry_gain_{i + 2}": gain.detach()
                           for i, gain in enumerate(self.state_carry.tanh())})
        return result
