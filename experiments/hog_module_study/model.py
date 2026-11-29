"""True operator replacements at decoder_level3 blocks0/1, on fixed-band B0.

No experts, no new loss, no parallel copy of the retired operators. Unchanged
AdaIR weights are reused exactly. Projection migration initializes replacement
operators but does NOT make them functionally equivalent to the originals.
"""

import hashlib

import torch

from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from .operators import HOGAttention, DynamicInteractionFFN


ARMS = ("baseline", "attention", "diff", "both")


class AdaIR(FrequencyAdaIR):
    def __init__(self, *args, configuration="hog_baseline", block_indices=(0, 1), **kwargs):
        arm = configuration.removeprefix("hog_")
        if arm not in ARMS:
            raise ValueError(f"Unknown HOG replacement arm: {configuration}")
        super().__init__(*args, configuration="frequency_fixed", **kwargs)
        self.hog_arm = arm
        indices = tuple(block_indices)
        if len(set(indices)) != len(indices) or not indices or any(
                i < 0 or i >= len(self.decoder_level3) for i in indices):
            raise ValueError("block_indices must be distinct valid decoder_level3 indices")
        self.replacements = {}
        self.register_buffer("_hog_study_arm", torch.tensor(ARMS.index(arm)))
        for index in indices:
            block = self.decoder_level3[index]
            for kind in ("attn", "ffn"):
                if not ((kind == "attn" and arm in {"attention", "both"})
                        or (kind == "ffn" and arm in {"diff", "both"})):
                    continue
                old = getattr(block, kind)
                prefix = f"decoder_level3.{index}.{kind}."
                self.replacements[prefix] = (kind, tuple(old.state_dict()))
                dim = old.project_out.out_channels
                bias = old.project_out.bias is not None
                # Identical operator init in single-module and combined arms;
                # construction does not perturb subsequent data/worker RNGs.
                offset = int.from_bytes(hashlib.sha256(prefix.encode()).digest()[:4], "big")
                seed = (torch.initial_seed() + offset) % (2**63 - 1)
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed)
                    new = HOGAttention(dim, old.num_heads, bias) if kind == "attn" else \
                          DynamicInteractionFFN(dim, old.project_out.in_channels / dim, bias)
                setattr(block, kind, new)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        marker = state.get("_hog_study_arm")
        if marker is not None and int(marker) != ARMS.index(self.hog_arm):
            raise RuntimeError("Cannot load a different HOG ablation arm")
        if marker is None and not strict:
            own = self.state_dict()
            for prefix, (kind, required) in self.replacements.items():
                missing = [prefix + key for key in required if prefix + key not in state]
                if missing:
                    raise RuntimeError(f"Incomplete original replacement weights: {missing}")
                if kind == "attn":
                    for stem in ("qkv", "qkv_dwconv"):
                        for suffix in ("weight", "bias"):
                            key = f"{prefix}{stem}.{suffix}"
                            if key in state:
                                q, k, v = state[key].chunk(3, dim=0)
                                state[key] = torch.cat((q, k, q, k, v), dim=0)
                else:
                    # Retired depthwise convolution has no DIFF equivalent.
                    for key in required:
                        full = prefix + key
                        if key.startswith("dwconv."):
                            state.pop(full)
                    for suffix in ("weight", "bias"):
                        key = prefix + "project_in." + suffix
                        if key in state:
                            old = state[key]
                            value = own[key].clone()
                            before, after = old.shape[0] // 2, value.shape[0] // 2
                            value[:before] = old[:before]
                            value[after:after + before] = old[before:]
                            state[key] = value
                    key = prefix + "project_out.weight"
                    value = own[key].clone()
                    value[:, :state[key].shape[1]] = state[key]
                    state[key] = value
        return super().load_state_dict(state, strict=strict, assign=assign)

    def allowed_missing_from_original(self):
        prefixes = super().allowed_missing_from_original() + ("_hog_study_arm",)
        for prefix, (kind, _) in self.replacements.items():
            extra = ("bin_proj.", "sobel_x", "sobel_y") if kind == "attn" else \
                    ("dense.", "dilated.", "decompose.", "scale")
            prefixes += tuple(prefix + suffix for suffix in extra)
        return prefixes

    def is_adapter_parameter(self, name):
        return name.startswith(tuple(self.replacements)) or super().is_adapter_parameter(name)
