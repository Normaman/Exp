"""Three complete interaction-core replacements on the successful AFEM source."""
import torch
from torch import nn

from experiments.bottleneck_afem.model import AdaIR as Source
from .operators import RecoveryFre, MODES

ARMS = ("dynamic", "full")
PREFIX = "cross_band_kernel_"


class AdaIR(Source):
    def __init__(self, *args, configuration=PREFIX+"full", source_state=None, **kwargs):
        kwargs.pop("num_experts", None)
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(configuration)
        super().__init__(*args, configuration="bottleneck_afem_rfem_afem", **kwargs)
        if source_state is not None:
            # Must load the complete successful topology BEFORE replacement.
            nn.Module.load_state_dict(self, source_state, strict=True)
        self.arm = arm
        self.discarded_keys = tuple(k for k in self.state_dict() if
            k.startswith(("fre1.", "fre2.", "fre3.")) and any(
                part in k.split(".") for part in ("frequency_refine", "channel_cross_agg", "conv", "score_gen", "rate_conv")))
        for i in (1, 2, 3):
            setattr(self, f"fre{i}", RecoveryFre(getattr(self, f"fre{i}"), spectral=arm=="full"))
        if arm == "dynamic":
            for i in (1, 2, 3):
                getattr(self, f"fre{i}").core.gain_head.requires_grad_(False)
        self.register_buffer("_cross_band_kernel_version", torch.tensor(1))
        self.register_buffer("_cross_band_kernel_arm", torch.tensor(ARMS.index(arm)))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if (int(state_dict.get("_cross_band_kernel_version", -1)) != 1 or
                int(state_dict.get("_cross_band_kernel_arm", -1)) != ARMS.index(self.arm)):
            raise RuntimeError("Native matching cross-band-kernel checkpoint required; use source_state= to migrate")
        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if "_cross_band_kernel_version" in self._buffers and (
            int(state.get(prefix+"_cross_band_kernel_version", -1)) != 1 or
            int(state.get(prefix+"_cross_band_kernel_arm", -1)) != ARMS.index(self.arm)):
            raise RuntimeError("Recursive cross-band-kernel arm/version mismatch")
        super()._load_from_state_dict(state,prefix,*args,**kwargs)

    def set_intervention(self, mode, levels=(1, 2, 3)):
        if mode not in MODES or not set(levels) <= {1, 2, 3}:
            raise ValueError((mode, levels))
        for i in (1, 2, 3):
            getattr(self, f"fre{i}").core.audit = mode if i in levels else "native"

    def adapter_diagnostics(self):
        return {f"fre{i}_{key}": value for i in (1, 2, 3)
                for key, value in getattr(self, f"fre{i}").core.latest_stats.items()}


def optimizer_groups(net, backbone_lr, retained_lr, new_lr, fitting=False):
    groups = {"backbone": [], "retained_guidance_and_adapters": [], "cross_band_kernel": []}
    for name, p in net.named_parameters():
        new = name.startswith(("fre1.core.", "fre2.core.", "fre3.core."))
        unused = net.arm=="dynamic" and ".core.gain_head." in name
        p.requires_grad_(not unused and (new or not fitting))
        if not p.requires_grad:
            continue
        retained = name.startswith(("fre1.guide.", "fre2.guide.", "fre3.guide.", "bottleneck_enhancer.")) or net.is_adapter_parameter(name)
        groups["cross_band_kernel" if new else "retained_guidance_and_adapters" if retained else "backbone"].append(p)
    rates = dict(backbone=backbone_lr, retained_guidance_and_adapters=retained_lr, cross_band_kernel=new_lr)
    output = [dict(name=n, params=v, lr=rates[n]) for n, v in groups.items() if v]
    allocated = [id(p) for g in output for p in g["params"]]
    if len(set(allocated)) != len(allocated) or set(allocated) != {id(p) for p in net.parameters() if p.requires_grad}:
        raise RuntimeError("Optimizer coverage mismatch")
    return output
