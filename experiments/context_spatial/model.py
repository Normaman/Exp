"""One decoder attention replacement; all four arms use ORIGINAL FFT masks.

The AMP-safe FP32 FFT carrier preserves official band semantics, including
empty low bands on small crops. No RGB, experts, soft masks or FFN replacement.
local/context are capacity matched; only their context source differs.
"""

import torch

from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from .operators import ContextSpatialAttention

ARMS = ("control", "scale", "local", "context")
VERSION = 1
MARKERS = ("_context_spatial_arm", "_context_spatial_version")
TARGET = "decoder_level1.2.attn"


class AdaIR(FrequencyAdaIR):
    def __init__(self, *args, configuration="context_spatial_context", window_batch=128, **kwargs):
        arm = configuration.removeprefix("context_spatial_")
        if arm not in ARMS:
            raise ValueError(f"Unknown context spatial arm: {arm}")
        super().__init__(*args, configuration="original", **kwargs)
        if len(self.decoder_level1) < 3:
            raise ValueError("This study requires at least three full-resolution decoder blocks")
        self.spatial_arm = arm
        self._official_keys = frozenset(self.state_dict())
        self.register_buffer(MARKERS[0], torch.tensor(ARMS.index(arm)))
        self.register_buffer(MARKERS[1], torch.tensor(VERSION))
        if arm != "control":
            previous = self.decoder_level1[2].attn
            # Keep the outer random stream and all shared initialization equal.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 104729)
                changed = ContextSpatialAttention(previous.qkv.in_channels, previous.num_heads,
                    previous.qkv.bias is not None, arm, window_batch=window_batch)
            changed.load_state_dict(previous.state_dict(), strict=False)
            self.decoder_level1[2].attn = changed
        self._new_keys = frozenset(self.state_dict()) - self._official_keys - set(MARKERS)

    def is_adapter_parameter(self, name):
        return name in self._new_keys

    def allowed_missing_from_original(self):
        return MARKERS + tuple(sorted(self._new_keys))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        if MARKERS[0] in state:
            if int(state[MARKERS[0]]) != ARMS.index(self.spatial_arm):
                raise RuntimeError("Cannot load a different context spatial arm")
            if MARKERS[1] not in state or int(state[MARKERS[1]]) != VERSION:
                raise RuntimeError("Incompatible context spatial version")
            if set(state) != set(self.state_dict()):
                raise RuntimeError("Incomplete native context spatial checkpoint")
        else:
            if strict:
                raise RuntimeError("Official initialization requires strict=False")
            if set(state) != self._official_keys:
                raise RuntimeError("Expected complete official AdaIR weights, NOT RGB/MSFN/experimental weights")
        return super().load_state_dict(state, strict=strict, assign=assign)

    def forward(self, image, noise_emb=None):
        if self.spatial_arm == "control":
            return super().forward(image, noise_emb)
        enc1 = self.encoder_level1(self.patch_embed(image))
        enc2 = self.encoder_level2(self.down1_2(enc1))
        enc3 = self.encoder_level3(self.down2_3(enc2))
        latent = self.fre1(image, self.latent(self.down3_4(enc3)))
        dec3 = self.decoder_level3(self.reduce_chan_level3(torch.cat((self.up4_3(latent), enc3), dim=1)))
        dec3 = self.fre2(image, dec3)
        dec2 = self.decoder_level2(self.reduce_chan_level2(torch.cat((self.up3_2(dec3), enc2), dim=1)))
        context = self.fre3(image, dec2)
        value = torch.cat((self.up2_1(context), enc1), dim=1)
        # Explicit arguments, not persistent forward-hook caches: reentrant and
        # checkpoint-safe, and no previous image's context can leak into a call.
        for index, block in enumerate(self.decoder_level1):
            if index == 2:
                value = value + block.attn(block.norm1(value), context)
                value = value + block.ffn(block.norm2(value))
            else:
                value = block(value)
        return self.output(self.refinement(value)) + image

    def adapter_diagnostics(self):
        if self.spatial_arm == "control":
            return {}
        return self.decoder_level1[2].attn.diagnostics()
