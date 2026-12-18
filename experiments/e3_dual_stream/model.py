"""Six coupled recovery/structure blocks between the native E2 and D3/latent."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.e3_directional_writeback.operators import DIRECTIONS, adjoint, difference
from . import ARMS, MODES, PREFIX


def zero_projection(in_channels, out_channels):
    layer = nn.Conv2d(in_channels, out_channels, 1, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


class DualStreamBlock(nn.Module):
    def __init__(self, recovery, channels, width, feedback):
        super().__init__()
        self.recovery = recovery
        self.feedback = zero_projection(channels, channels) if feedback else None
        self.local_features = nn.Sequential(
            nn.Conv2d(2 * channels, width, 1),
            nn.Conv2d(width, width, 3, padding=1, groups=width),
            nn.GELU(),
        )
        self.direction_weights = nn.Conv2d(width + len(DIRECTIONS), len(DIRECTIONS), 1)
        self.structure_output = zero_projection(width, channels)

    def forward(self, recovery, structure_delta):
        if self.feedback is not None:
            recovery = recovery + self.feedback(structure_delta)
        recovery = self.recovery(recovery)
        features = self.local_features(torch.cat((recovery, structure_delta), dim=1))
        differences = [difference(features, direction) for direction in DIRECTIONS]
        evidence = [x.abs().mean(1, keepdim=True) for x in differences]
        weights = self.direction_weights(torch.cat((features, *evidence), dim=1)).sigmoid()
        local = sum(adjoint(value * weights[:, i:i + 1], direction)
                    for i, (direction, value) in enumerate(zip(DIRECTIONS, differences))) / 16
        structure_delta = structure_delta + self.structure_output(local)
        return recovery, structure_delta


class DualStreamStage(nn.Module):
    def __init__(self, source_stage, channels):
        super().__init__()
        self.blocks = nn.ModuleList(
            DualStreamBlock(block, channels, max(channels // 4, 8), feedback=i > 0)
            for i, block in enumerate(source_stage)
        )

    def forward(self, value):
        recovery, delta = value, torch.zeros_like(value)
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                recovery, delta = checkpoint(block, recovery, delta, use_reentrant=False)
            else:
                recovery, delta = block(recovery, delta)
        return recovery, delta


class AdaIR(Source):
    def __init__(self, *args, configuration=PREFIX + "separate", source_state=None, **kwargs):
        kwargs.pop("num_experts", None)
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(configuration)
        super().__init__(*args, configuration="bottleneck_afem_rfem_afem", **kwargs)
        if source_state is not None:
            super().load_state_dict(source_state, strict=True)
        self.arm = arm
        self.audit_mode = "native"
        self.collect = False
        self.stage_statistics = {}
        if self.arm != "baseline":
            channels = self.reduce_chan_level3.out_channels
            self.encoder_level3 = DualStreamStage(self.encoder_level3, channels)
        self.register_buffer("_e3_dual_stream_version", torch.tensor(1))
        self.register_buffer("_e3_dual_stream_arm", torch.tensor(ARMS.index(arm)))
        self.requires_grad_(False)
        for stage in (self.encoder_level3, self.decoder_level3, self.reduce_chan_level3):
            stage.requires_grad_(True)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if "_e3_dual_stream_version" in self._buffers:
            if (int(state.get(prefix + "_e3_dual_stream_version", -1)) != 1
                    or int(state.get(prefix + "_e3_dual_stream_arm", -1)) != ARMS.index(self.arm)):
                raise RuntimeError("Wrong E3 dual stream checkpoint version or arm")
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def set_intervention(self, mode):
        if mode not in MODES or (mode != "native" and self.arm != "separate"):
            raise ValueError("Output interventions require the separate arm")
        self.audit_mode = mode

    def adapter_diagnostics(self):
        return self.stage_statistics

    def stage_outputs(self, x):
        if self.arm == "baseline":
            recovery = self._stage(self.encoder_level3, x)
            return recovery, recovery
        recovery, delta = self.encoder_level3(x)
        if self.collect:
            self.stage_statistics = {
                "e3_structure_delta_rms": delta.detach().float().square().mean().sqrt(),
                "e3_recovery_rms": recovery.detach().float().square().mean().sqrt(),
            }
        structure = recovery + delta
        if self.arm == "fused" or self.audit_mode == "fused_outputs":
            shared = recovery + 0.5 * delta
            return shared, shared
        if self.audit_mode == "recovery_for_both":
            return recovery, recovery
        if self.audit_mode == "swap_outputs":
            return structure, recovery
        return recovery, structure

    def forward(self, image, noise_emb=None):
        with torch.no_grad():
            e1 = self._stage(self.encoder_level1, self.patch_embed(image))
            e2 = self._stage(self.encoder_level2, self.down1_2(e1))
            pre3 = self.down2_3(e2)
        deep, skip = self.stage_outputs(pre3)
        latent = self._stage(self.latent, self.down3_4(deep))
        latent = self.fre1(image, self.bottleneck_enhancer(latent))
        joined = self.reduce_chan_level3(torch.cat((self.up4_3(latent), skip), dim=1))
        d3 = self.fre2(image, self._stage(self.decoder_level3, joined))
        d2 = self.reduce_chan_level2(torch.cat((self.up3_2(d3), e2), dim=1))
        d2 = self.fre3(image, self._stage(self.decoder_level2, d2))
        d1 = self._stage(self.decoder_level1, torch.cat((self.up2_1(d2), e1), dim=1))
        return self.output(self._stage(self.refinement, d1)) + image


def optimizer_groups(net, backbone_lr, new_lr):
    inherited, added = [], []
    for name, parameter in net.named_parameters():
        if not parameter.requires_grad:
            continue
        is_added = name.startswith("encoder_level3.blocks.") and ".recovery." not in name
        (added if is_added else inherited).append(parameter)
    groups = [dict(name="e3_d3_and_join", params=inherited, lr=backbone_lr)]
    if added:
        groups.append(dict(name="e3_structure_and_feedback", params=added, lr=new_lr))
    return groups
