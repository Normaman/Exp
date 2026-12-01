"""AdaIR with FreRefine fully replaced by local cross-band restoration."""

from __future__ import annotations

import torch

from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from .operators import LocalCrossBandRefine


ARMS = ("control", "proposal")
VERSION = 2
MARKERS = ("_local_band_transfer_arm", "_local_band_transfer_version")


class AdaIR(FrequencyAdaIR):
    """All Fre scales use the new operator; control removes only the prompt."""

    def __init__(self, *args, configuration="fre_replace_v2_proposal", **kwargs):
        arm = configuration.removeprefix("fre_replace_v2_")
        if arm not in ARMS:
            raise ValueError(f"configuration must be fre_replace_v2_{ARMS}")
        super().__init__(*args, configuration="frequency_fixed", **kwargs)
        self.local_band_transfer_arm = arm
        prompt_enabled = arm == "proposal"
        for level in (1, 2, 3):
            module = getattr(self, f"fre{level}")
            module.frequency_refine = LocalCrossBandRefine(
                dim=module.para1.shape[0],
                in_channels=module.conv1.in_channels,
                prompt_enabled=prompt_enabled,
            )
        self.register_buffer(MARKERS[0], torch.tensor(ARMS.index(arm)))
        self.register_buffer(MARKERS[1], torch.tensor(VERSION))

    def allowed_missing_from_original(self):
        prefixes = list(super().allowed_missing_from_original())
        prefixes.extend(f"fre{level}.frequency_refine." for level in (1, 2, 3))
        return tuple(prefixes) + MARKERS

    def is_adapter_parameter(self, name):
        return (super().is_adapter_parameter(name) or
                any(name.startswith(f"fre{level}.frequency_refine.") for level in (1, 2, 3)))

    def is_frequency_parameter(self, name):
        # The new Fre replacement is always trainable under --cart-train-scope
        # frequency; retain the carrier's handling of the surrounding blocks.
        return (super().is_frequency_parameter(name) or any(
            name.startswith(f"fre{level}.frequency_refine.") for level in (1, 2, 3)
        ))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        if MARKERS[0] in state:
            if (int(state[MARKERS[0]]) != ARMS.index(self.local_band_transfer_arm) or
                    int(state.get(MARKERS[1], -1)) != VERSION or
                    set(state) != set(self.state_dict())):
                raise RuntimeError("Full-Fre-replacement checkpoint arm/version/key mismatch")
        else:
            # Reject neighboring experiment checkpoints instead of silently
            # interpreting a residual-v1 or another arm as this replacement.
            if any(key.startswith(("_local_band_transfer_arm", "_frequency_relation_arm"))
                   for key in state):
                raise RuntimeError("Checkpoint belongs to a different frequency experiment")
            # Original FreRefine weights have no corresponding parameter in
            # this model by design; the replacement is initialized separately.
            for level in (1, 2, 3):
                prefix = f"fre{level}.frequency_refine."
                for key in [key for key in state if key.startswith(prefix)]:
                    state.pop(key)
        return super().load_state_dict(state, strict=strict, assign=assign)

    def set_local_band_intervention(self, mode):
        if mode not in ("native", "no_prompt", "shuffle_prompt"):
            raise ValueError(mode)
        if self.local_band_transfer_arm == "control" and mode != "no_prompt":
            raise ValueError("The matched control is defined with the prompt disabled")
        for level in (1, 2, 3):
            getattr(self, f"fre{level}").frequency_refine.intervention = mode

    def adapter_diagnostics(self):
        result = super().adapter_diagnostics()
        for level in (1, 2, 3):
            stats = getattr(self, f"fre{level}").frequency_refine.latest_stats
            result.update({f"local_band_v2_{key}_level{level}": value
                           for key, value in stats.items()})
        return result
