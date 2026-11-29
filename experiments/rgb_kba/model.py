"""Add one local high-frequency correction at fre3, before RGB stage two."""

import torch

from experiments.restoration_state.model import AdaIR as RGBAdaIR
from net.model_original import FreRefine
from .operators import LocalCorrection


ARMS = ("control", "conv", "cross", "high")
VERSION = 1
LOCAL_PREFIX = "fre3.frequency_refine.local_update."
NEW_PREFIXES = ("_rgb_kba_", LOCAL_PREFIX)


class LocalFreRefine(FreRefine):
    def __init__(self, channels, mode):
        super().__init__(channels)
        self.local_update = LocalCorrection(channels, mode)

    def forward(self, low, high):
        return super().forward(low, high + self.local_update(low, high))


class AdaIR(RGBAdaIR):
    def __init__(self, *args, configuration="rgb_kba_cross", **kwargs):
        arm = configuration.removeprefix("rgb_kba_")
        if arm not in ARMS:
            raise ValueError(f"Unknown RGB KBA arm: {configuration}")
        super().__init__(*args, configuration="state_rgb", **kwargs)
        self.kba_arm = arm
        self.register_buffer("_rgb_kba_arm", torch.tensor(ARMS.index(arm)))
        self.register_buffer("_rgb_kba_version", torch.tensor(VERSION))
        if arm != "control":
            previous = self.fre3.frequency_refine
            # Keep shared weights and the subsequent data RNG stream identical.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 9201)
                replacement = LocalFreRefine(self.fre3.para1.numel(), arm)
            replacement.load_state_dict(previous.state_dict(), strict=False)
            self.fre3.frequency_refine = replacement

    def allowed_missing_from_original(self):
        # Here initialization is deliberately restricted to a COMPLETE RGB
        # carrier, not to the official AdaIR despite the shared API's name.
        return NEW_PREFIXES

    def load_state_dict(self, state_dict, strict=True, assign=False):
        marker = state_dict.get("_rgb_kba_arm")
        version = state_dict.get("_rgb_kba_version")
        if marker is not None:
            if int(marker) != ARMS.index(self.kba_arm):
                raise RuntimeError("Cannot load a different RGB KBA arm")
            if version is None or int(version) != VERSION:
                raise RuntimeError("Incompatible RGB KBA version")
            expected = set(self.state_dict())
        else:
            if strict or any(key.startswith(NEW_PREFIXES) for key in state_dict):
                raise RuntimeError("Missing RGB KBA arm marker")
            if "_state_study_arm" not in state_dict:
                raise RuntimeError("Initialization requires a complete trained RGB checkpoint")
            expected = {key for key in self.state_dict() if not key.startswith(NEW_PREFIXES)}
        missing = expected - state_dict.keys()
        unexpected = state_dict.keys() - set(self.state_dict())
        if missing or unexpected:
            raise RuntimeError(f"Incomplete/mismatched RGB checkpoint: missing={sorted(missing)[:5]}, "
                               f"unexpected={sorted(unexpected)[:5]}")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def is_adapter_parameter(self, name):
        # The RGB heads are pretrained now: shared low LR, not new-module LR.
        return name.startswith(LOCAL_PREFIX)

    def adapter_diagnostics(self):
        result = super().adapter_diagnostics()
        if self.kba_arm != "control":
            result.update(self.fre3.frequency_refine.local_update.latest_stats)
        return result
