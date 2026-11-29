"""Replace entire AFLBs, not an extra output branch. Official initialization.

Default scale=fre3. scale=all is a separately marked architecture. Remaining
original scales use the existing fixed-soft0.12 implementation; this is not
exact-original AdaIR. No RGB, task classifier, expert or HINT cache is built.
"""

from contextlib import contextmanager

import torch

from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from .operators import IdentityAFLB, WaveletAFLB

ARMS = ("control", "identity", "packed_conv", "wavelet_conv", "independent", "joint")
SCOPES = ("fre3", "all")
MARKERS = ("_aflb_wavelet_arm", "_aflb_wavelet_scope", "_aflb_wavelet_version")
VERSION = 1


class AdaIR(FrequencyAdaIR):
    def __init__(self, *args, configuration="wavelet_fre3_joint", **kwargs):
        value = configuration.removeprefix("wavelet_")
        scope, arm = value.split("_", 1)
        if scope not in SCOPES or arm not in ARMS:
            raise ValueError(f"Unknown wavelet AFLB configuration: {configuration}")
        super().__init__(*args, configuration="frequency_fixed", **kwargs)
        self.wavelet_scope, self.wavelet_arm = scope, arm
        self.scales = ("fre1", "fre2", "fre3") if scope == "all" else ("fre3",)
        self.replacement_prefixes = tuple(s + "." for s in self.scales) if arm != "control" else ()
        self._official_keys = frozenset(k for k in self.state_dict() if ".band_cutoff." not in k)
        for name, value in zip(MARKERS, (ARMS.index(arm), SCOPES.index(scope), VERSION)):
            self.register_buffer(name, torch.tensor(value))
        if arm != "control":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 17231)
                for scale in self.scales:
                    previous = getattr(self, scale)
                    module = (IdentityAFLB() if arm == "identity" else WaveletAFLB(
                        previous.para1.numel(), arm, previous.channel_cross_l.num_head))
                    setattr(self, scale, module)

    def allowed_missing_from_original(self):
        return super().allowed_missing_from_original() + MARKERS + self.replacement_prefixes

    def is_adapter_parameter(self, name):
        return bool(self.replacement_prefixes) and name.startswith(self.replacement_prefixes)

    @contextmanager
    def intervene(self, mode):
        if mode not in {"normal", "shift_low", "zero_feedback", "zero_update"}:
            raise ValueError(mode)
        modules = [m for m in self.modules() if isinstance(m, WaveletAFLB)]
        previous = [getattr(m, "intervention", "normal") for m in modules]
        try:
            for module in modules:
                module.intervention = mode
            yield
        finally:
            for module, value in zip(modules, previous):
                module.intervention = value

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        marker = state.get(MARKERS[0])
        if marker is not None:
            expected = (ARMS.index(self.wavelet_arm), SCOPES.index(self.wavelet_scope), VERSION)
            if any(k not in state or int(state[k]) != v for k, v in zip(MARKERS, expected)):
                raise RuntimeError("Different wavelet arm/scope/version")
            if set(state) != set(self.state_dict()):
                raise RuntimeError("Incomplete native wavelet checkpoint")
        else:
            if strict:
                raise RuntimeError("Official initialization requires strict=False")
            if set(state) != self._official_keys:
                raise RuntimeError("Expected complete official AdaIR, not RGB or experimental weights")
            if self.replacement_prefixes:
                state = {k: v for k, v in state.items() if not k.startswith(self.replacement_prefixes)}
        return super().load_state_dict(state, strict=strict, assign=assign)
