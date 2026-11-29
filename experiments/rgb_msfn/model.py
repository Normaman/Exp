"""Replace the last TWO refinement FFNs, preserving all other RGB modules."""

import torch

from experiments.restoration_state.model import AdaIR as RGBModel
from .operators import MixedScaleFFN


ARMS = ("control", "single", "multi")
VERSION = 1
MARKERS = ("_rgb_msfn_arm", "_rgb_msfn_version")


class AdaIR(RGBModel):
    def __init__(self, *args, configuration="rgb_msfn_multi", **kwargs):
        arm = configuration.removeprefix("rgb_msfn_")
        if arm not in ARMS:
            raise ValueError(f"Unknown replacement arm: {arm}")
        super().__init__(*args, configuration="state_rgb", **kwargs)
        if len(self.refinement) < 2:
            raise ValueError("The study requires at least two refinement blocks")
        self.msfn_arm = arm
        self.replaced_indices = tuple(range(len(self.refinement) - 2, len(self.refinement)))
        self.replacement_prefixes = tuple(f"refinement.{i}.ffn." for i in self.replaced_indices)
        self._carrier_keys = frozenset(self.state_dict())
        self.register_buffer(MARKERS[0], torch.tensor(ARMS.index(arm)))
        self.register_buffer(MARKERS[1], torch.tensor(VERSION))
        if arm != "control":
            # Construction must not change the later data/augmentation RNG stream.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 10731)
                for i in self.replaced_indices:
                    old = self.refinement[i].ffn
                    dim = old.project_in.in_channels
                    hidden = old.project_out.in_channels
                    self.refinement[i].ffn = MixedScaleFFN(
                        dim, expansion=(hidden + .001) / dim,
                        bias=old.project_in.bias is not None, mode=arm)

    def allowed_missing_from_original(self):
        return MARKERS + (self.replacement_prefixes if self.msfn_arm != "control" else ())

    def is_adapter_parameter(self, name):
        return self.msfn_arm != "control" and name.startswith(self.replacement_prefixes)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        native = state.get(MARKERS[0])
        if native is not None:
            if int(native) != ARMS.index(self.msfn_arm):
                raise RuntimeError("Cannot load a different MSFN arm")
            if MARKERS[1] not in state or int(state[MARKERS[1]]) != VERSION:
                raise RuntimeError("Incompatible MSFN version")
            # A native checkpoint must be complete even with strict=False.
            if set(state) != set(self.state_dict()):
                raise RuntimeError("Incomplete/mismatched native MSFN checkpoint")
        else:
            if strict:
                raise RuntimeError("RGB initialization requires explicit strict=False")
            if set(state) != self._carrier_keys:
                raise RuntimeError("Initialization requires a complete RGB carrier checkpoint")
            if int(state.get("_state_study_arm", -1)) != 1:
                raise RuntimeError("Initialization requires the RGB, not band/demand, arm")
            if self.msfn_arm != "control":
                state = {key: value for key, value in state.items()
                         if not key.startswith(self.replacement_prefixes)}
        return super().load_state_dict(state, strict=strict, assign=assign)

    def replacement_profile(self, height=192, width=192):
        if self.msfn_arm == "control":
            modules = [self.refinement[i].ffn for i in self.replaced_indices]
            from torch import nn
            return dict(indices=list(self.replaced_indices),
                        parameters=sum(p.numel() for m in modules for p in m.parameters()),
                        conv_macs=sum(layer.weight.numel() for m in modules for layer in m.modules()
                                      if isinstance(layer, nn.Conv2d)) * height * width)
        profiles = [self.refinement[i].ffn.profile(height, width) for i in self.replaced_indices]
        return dict(indices=list(self.replaced_indices), hidden=profiles[0]["hidden"],
                    parameters=sum(p["parameters"] for p in profiles),
                    conv_macs=sum(p["conv_macs"] for p in profiles))
