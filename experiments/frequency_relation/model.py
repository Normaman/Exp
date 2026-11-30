"""AdaIR carrier with a single Fre3 frequency-conditioned relation replacement."""
import torch
from torch import nn

from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from .operators import FrequencyRelationFre


ARMS = ("control", "spatial", "spectral")
VERSION = 1
MARKERS = ("_frequency_relation_arm", "_frequency_relation_version")


class AdaIR(FrequencyAdaIR):
    """Control or one-scale Fre3 replacement, all on a fixed soft-band carrier.

    `spatial` and `spectral` have the same trainable operator and parameter
    count. The former conditions attention relations on spatial smoothing
    scales; the latter uses complementary Fourier annuli from the degraded
    image. The restored feature supplies Q/K/V in both arms.
    """
    def __init__(self, *args, configuration="frequency_relation_spectral", **kwargs):
        arm = configuration.removeprefix("frequency_relation_")
        if arm not in ARMS:
            raise ValueError(f"configuration must be frequency_relation_{ARMS}")
        super().__init__(*args, configuration="frequency_fixed", **kwargs)
        self.frequency_relation_arm = arm
        if arm != "control":
            previous = self.fre3
            self.fre3 = FrequencyRelationFre(previous, arm)
            # The original Fre residual gates are retained as the output
            # interface and must learn; all other legacy Fre3 weights are
            # frozen, stored only for strict checkpoint migration.
            self.fre3.legacy.para1.requires_grad_(True)
            self.fre3.legacy.para2.requires_grad_(True)
        self.register_buffer(MARKERS[0], torch.tensor(ARMS.index(arm)))
        self.register_buffer(MARKERS[1], torch.tensor(VERSION))

    def allowed_missing_from_original(self):
        prefixes = list(super().allowed_missing_from_original())
        if self.frequency_relation_arm != "control":
            prefixes = [p.replace("fre3.band_cutoff.", "fre3.legacy.band_cutoff.")
                        for p in prefixes]
            prefixes.append("fre3.relation.")
        return tuple(prefixes) + MARKERS

    def is_adapter_parameter(self, name):
        return (super().is_adapter_parameter(name) or
                name.startswith("fre3.relation.") or
                name in ("fre3.legacy.para1", "fre3.legacy.para2"))

    def is_permanently_frozen_parameter(self, name):
        if self.frequency_relation_arm != "control" and name.startswith("fre3.legacy."):
            return name not in ("fre3.legacy.para1", "fre3.legacy.para2")
        return super().is_permanently_frozen_parameter(name)

    def is_frequency_parameter(self, name):
        if self.frequency_relation_arm != "control" and name.startswith("fre3.legacy."):
            return False
        return super().is_frequency_parameter(name)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        if MARKERS[0] in state:
            if (int(state[MARKERS[0]]) != ARMS.index(self.frequency_relation_arm) or
                    int(state.get(MARKERS[1], -1)) != VERSION or
                    set(state) != set(self.state_dict())):
                raise RuntimeError("Frequency-relation checkpoint arm/version/key mismatch")
        elif self.frequency_relation_arm != "control":
            migrated = {}
            for key, value in state.items():
                if key.startswith("fre3."):
                    migrated["fre3.legacy." + key[len("fre3."):]] = value
                else:
                    migrated[key] = value
            state = migrated
        return super().load_state_dict(state, strict=strict, assign=assign)

    def set_frequency_relation_intervention(self, mode):
        if mode not in ("native", "no_frequency", "shuffle_frequency", "spatial"):
            raise ValueError(mode)
        if self.frequency_relation_arm == "control":
            return
        self.fre3.relation.intervention = mode

    def adapter_diagnostics(self):
        result = super().adapter_diagnostics()
        if self.frequency_relation_arm != "control":
            result.update({f"frequency_relation_{key}": value
                           for key, value in self.fre3.relation.latest_stats.items()})
        return result
