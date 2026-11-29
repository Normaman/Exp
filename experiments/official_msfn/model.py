"""Three matched arms on fixed-soft-band AdaIR; NOT an exact-original model.

All accept only complete official AdaIR initialization or their own native
checkpoints. No RGB state heads, experts or extra residual branch are built.
Control-vs-official includes soft-band correction AND training. Replacement
contributions must be assessed against the same-budget control, not official.
"""

import torch
from torch import nn

from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from experiments.rgb_msfn.operators import MixedScaleFFN

ARMS = ("control", "single", "multi")
MARKERS = ("_official_msfn_arm", "_official_msfn_version")
VERSION = 1


class AdaIR(FrequencyAdaIR):
    def __init__(self, *args, configuration="official_msfn_multi", **kwargs):
        arm = configuration.removeprefix("official_msfn_")
        if arm not in ARMS:
            raise ValueError(f"Unknown official MSFN arm: {arm}")
        super().__init__(*args, configuration="frequency_fixed", **kwargs)
        if len(self.refinement) < 2:
            raise ValueError("At least two refinement blocks required")
        self.msfn_arm = arm
        self.replaced_indices = tuple(range(len(self.refinement) - 2, len(self.refinement)))
        self.replacement_prefixes = tuple(f"refinement.{i}.ffn." for i in self.replaced_indices)
        self._official_keys = frozenset(k for k in self.state_dict() if ".band_cutoff." not in k)
        self.register_buffer(MARKERS[0], torch.tensor(ARMS.index(arm)))
        self.register_buffer(MARKERS[1], torch.tensor(VERSION))
        if arm != "control":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 10731)
                for i in self.replaced_indices:
                    old = self.refinement[i].ffn
                    dim, hidden = old.project_in.in_channels, old.project_out.in_channels
                    self.refinement[i].ffn = MixedScaleFFN(dim, (hidden + .001) / dim,
                                                         old.project_in.bias is not None, arm)

    def is_adapter_parameter(self, name):
        return self.msfn_arm != "control" and name.startswith(self.replacement_prefixes)

    def allowed_missing_from_original(self):
        return super().allowed_missing_from_original() + MARKERS + (
            self.replacement_prefixes if self.msfn_arm != "control" else ())

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        marker = state.get(MARKERS[0])
        if marker is not None:
            if int(marker) != ARMS.index(self.msfn_arm):
                raise RuntimeError("Cannot load a different official MSFN arm")
            if MARKERS[1] not in state or int(state[MARKERS[1]]) != VERSION:
                raise RuntimeError("Incompatible official MSFN version")
            if set(state) != set(self.state_dict()):
                raise RuntimeError("Incomplete native official MSFN checkpoint")
        else:
            if strict:
                raise RuntimeError("Official initialization requires strict=False")
            if set(state) != self._official_keys:
                raise RuntimeError("Expected complete official AdaIR weights, NOT RGB/experimental weights")
            if self.msfn_arm != "control":
                state = {k: v for k, v in state.items() if not k.startswith(self.replacement_prefixes)}
        return super().load_state_dict(state, strict=strict, assign=assign)

    def replacement_profile(self, height=192, width=192):
        modules = [self.refinement[i].ffn for i in self.replaced_indices]
        return dict(indices=list(self.replaced_indices),
                    parameters=sum(p.numel() for m in modules for p in m.parameters()),
                    conv_macs=sum(m.weight.numel() for block in modules for m in block.modules()
                                  if isinstance(m, nn.Conv2d)) * height * width)
