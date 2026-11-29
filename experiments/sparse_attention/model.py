"""Single-site attention replacement; original AdaIR bands and GDFNs intact.

Default tksa is a DRSformer-inspired sparse channel relation operator. dense
is available only as an explicit optional control, not a required rerun of
the user's already completed original-AdaIR budget control.
"""

import math

import torch

from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from .operators import SparseChannelAttention

ARMS = ("dense", "tksa")
VERSION = 1
MARKERS = ("_sparse_attention_arm", "_sparse_attention_version")
TARGET = "decoder_level1.2.attn"


class AdaIR(FrequencyAdaIR):
    def __init__(self, *args, configuration="sparse_attention_tksa", **kwargs):
        arm = configuration.removeprefix("sparse_attention_")
        if arm not in ARMS:
            raise ValueError(f"Unknown sparse attention arm: {arm}")
        super().__init__(*args, configuration="original", **kwargs)
        if len(self.decoder_level1) < 3:
            raise ValueError("This study requires at least three full-resolution decoder blocks")
        self.sparse_arm = arm
        self._official_keys = frozenset(self.state_dict())
        self.register_buffer(MARKERS[0], torch.tensor(ARMS.index(arm)))
        self.register_buffer(MARKERS[1], torch.tensor(VERSION))
        if arm == "tksa":
            previous = self.decoder_level1[2].attn
            # No shared random stream is consumed by the replacement.
            with torch.random.fork_rng(devices=[]):
                changed = SparseChannelAttention(previous.qkv.in_channels, previous.num_heads,
                                                 previous.qkv.bias is not None)
            changed.load_state_dict(previous.state_dict(), strict=False)
            self.decoder_level1[2].attn = changed
        self._new_keys = frozenset(self.state_dict()) - self._official_keys - set(MARKERS)
        self._adapter_parameters = frozenset(name for name, _ in self.named_parameters()
                                            if name in self._new_keys)

    def is_adapter_parameter(self, name):
        return name in self._adapter_parameters

    def allowed_missing_from_original(self):
        return MARKERS + tuple(sorted(self._new_keys))

    def set_sparse_progress(self, fraction):
        fraction = float(fraction)
        if not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("Sparse progress must be finite and within [0, 1]")
        if self.sparse_arm == "tksa":
            self.decoder_level1[2].attn.set_sparse_progress(fraction)

    def get_sparse_progress(self):
        return self.decoder_level1[2].attn._progress if self.sparse_arm == "tksa" else 1.0

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        if any(marker in state for marker in MARKERS):
            if not all(marker in state for marker in MARKERS):
                raise RuntimeError("Incomplete native sparse attention markers")
            if int(state[MARKERS[0]]) != ARMS.index(self.sparse_arm):
                raise RuntimeError("Cannot load a different sparse attention arm")
            if int(state[MARKERS[1]]) != VERSION:
                raise RuntimeError("Incompatible sparse attention version")
            if set(state) != set(self.state_dict()):
                raise RuntimeError("Incomplete native sparse attention checkpoint")
        else:
            if strict:
                raise RuntimeError("Official initialization requires strict=False")
            if set(state) != self._official_keys:
                raise RuntimeError("Expected complete official AdaIR weights, NOT RGB/MSFN/experimental weights")
            # Official initialization is a fresh migration, even if this
            # instance previously held a fully trained sparse checkpoint.
            if self.sparse_arm == "tksa":
                layer = self.decoder_level1[2].attn
                layer.set_sparse_progress(0)
                with torch.no_grad():
                    layer.mixture_logits.zero_()
        return super().load_state_dict(state, strict=strict, assign=assign)

    def adapter_diagnostics(self):
        return (self.decoder_level1[2].attn.diagnostics()
                if self.sparse_arm == "tksa" else {})

