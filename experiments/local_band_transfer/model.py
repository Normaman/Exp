"""AdaIR variants for local multi-band residual transfer experiments."""

from __future__ import annotations

import torch

from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from .operators import LocalBandTransferRefine


ARMS = ("baseline", "control", "proposal")
VERSION = 1
MARKERS = ("_local_band_transfer_arm", "_local_band_transfer_version")


class AdaIR(FrequencyAdaIR):
    """All-three-scale local band transfer, with matched prompt ablation.

    baseline: fixed-soft-band carrier only.
    control: same added modules, but degraded-image prompt disabled.
    proposal: locally conditioned cross-band value transfer enabled.
    """

    def __init__(self, *args, configuration="local_band_transfer_proposal", **kwargs):
        arm = configuration.removeprefix("local_band_transfer_")
        if arm not in ARMS:
            raise ValueError(f"configuration must be local_band_transfer_{ARMS}")
        super().__init__(*args, configuration="frequency_fixed", **kwargs)
        self.local_band_transfer_arm = arm
        if arm != "baseline":
            prompt_enabled = arm == "proposal"
            for level in (1, 2, 3):
                module = getattr(self, f"fre{level}")
                dim = module.para1.shape[0]
                module.frequency_refine = LocalBandTransferRefine(
                    module.frequency_refine, dim,
                    in_channels=module.conv1.in_channels,
                    prompt_enabled=prompt_enabled,
                )
        self.register_buffer(MARKERS[0], torch.tensor(ARMS.index(arm)))
        self.register_buffer(MARKERS[1], torch.tensor(VERSION))

    def allowed_missing_from_original(self):
        prefixes = list(super().allowed_missing_from_original())
        if self.local_band_transfer_arm != "baseline":
            prefixes.extend(f"fre{level}.frequency_refine.{name}." for level in (1, 2, 3)
                            for name in ("prompt_encoder", "value_proj", "local_gate", "delta_proj"))
            prefixes.extend((f"fre{level}.frequency_refine.band_embedding" for level in (1, 2, 3)))
            prefixes.extend((f"fre{level}.frequency_refine.residual_scale" for level in (1, 2, 3)))
        return tuple(prefixes) + MARKERS

    def is_adapter_parameter(self, name):
        return (super().is_adapter_parameter(name) or
                ".frequency_refine.prompt_encoder." in name or
                ".frequency_refine.value_proj." in name or
                ".frequency_refine.local_gate." in name or
                ".frequency_refine.delta_proj." in name or
                ".frequency_refine.band_embedding" in name or
                ".frequency_refine.residual_scale" in name)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        if MARKERS[0] in state:
            if (int(state[MARKERS[0]]) != ARMS.index(self.local_band_transfer_arm) or
                    int(state.get(MARKERS[1], -1)) != VERSION or
                    set(state) != set(self.state_dict())):
                raise RuntimeError("Local-band-transfer checkpoint arm/version/key mismatch")
        return super().load_state_dict(state, strict=strict, assign=assign)

    def set_local_band_intervention(self, mode):
        if mode not in ("native", "no_prompt", "shuffle_prompt"):
            raise ValueError(mode)
        if self.local_band_transfer_arm == "control" and mode != "no_prompt":
            raise ValueError("The matched control is defined with the degraded-image prompt disabled")
        for level in (1, 2, 3):
            module = getattr(self, f"fre{level}").frequency_refine
            if isinstance(module, LocalBandTransferRefine):
                module.intervention = mode

    def adapter_diagnostics(self):
        result = super().adapter_diagnostics()
        if self.local_band_transfer_arm != "baseline":
            for level in (1, 2, 3):
                stats = getattr(self, f"fre{level}").frequency_refine.latest_stats
                result.update({f"local_band_{key}_level{level}": value
                               for key, value in stats.items()})
        return result
