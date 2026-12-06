"""Fresh complete Fre modules, identical pretrained surroundings, NO fitting.

A retains the source's soft-mask original interactions, NOT official hard MGB.
B/C share every fresh tensor; C alone activates learned lifting P/U.
Original Fre initialization (para1=0, para2=1) makes all starts identical.
This standard residual scale delays internal gradients until it opens; report
that explicitly instead of mistaking first-backward zeros for dead modules.
"""
import hashlib

import torch
from torch import nn

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.lifting_recovery.operators import LiftingCore
from net.model_cart import CartFreModule

ARMS = ("A", "B", "C")
PREFIX = "fre_reset_"
FRE_PREFIXES = ("fre1.", "fre2.", "fre3.")
MARKERS = ("_fre_reset_version", "_fre_reset_arm")


class WaveFre(nn.Module):
    def __init__(self, channels, arm):
        super().__init__()
        self.para1 = nn.Parameter(torch.zeros(channels, 1, 1))
        self.para2 = nn.Parameter(torch.ones(channels, 1, 1))
        self.core = LiftingCore(channels, "fixed" if arm == "B" else "lifting")
        self.output = nn.Conv2d(channels, channels, 1)

    def forward(self, image, current):
        del image
        return self.para1 * self.output(self.core(current)) + self.para2 * current


def tensor_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(str((name, tuple(value.shape), str(value.dtype))).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class AdaIR(Source):
    def __init__(self, *args, configuration=PREFIX+"A", source_state=None,
                 reset_seed=20261013, **kwargs):
        kwargs.pop("num_experts", None)
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args, configuration="bottleneck_afem_rfem_afem", **kwargs)
        if source_state is not None:
            nn.Module.load_state_dict(self, source_state, strict=True)
        self.arm = arm
        for level in (1, 2, 3):
            old = getattr(self, f"fre{level}")
            channels = old.para1.numel()
            # Per-scale seed avoids architecture-dependent RNG spillover.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(reset_seed + 1009 * level)
                fresh = (CartFreModule(channels, old.channel_cross_l.num_head,
                    old.channel_cross_l.q.bias is not None, old.conv1.in_channels,
                    "mask", 64) if arm == "A" else WaveFre(channels, arm))
            setattr(self, f"fre{level}", fresh)
        self.register_buffer(MARKERS[0], torch.tensor(1))
        self.register_buffer(MARKERS[1], torch.tensor(ARMS.index(arm)))
        if source_state is not None:
            remaining = {n: v for n, v in self.state_dict().items()
                         if not n.startswith(FRE_PREFIXES) and n not in MARKERS}
            expected = {n: v for n, v in source_state.items() if not n.startswith(FRE_PREFIXES)}
            if set(remaining) != set(expected) or any(not torch.equal(v, expected[n]) for n,v in remaining.items()):
                raise RuntimeError("Non-Fre source tensors were not preserved exactly")
        self.reset_seed = reset_seed

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if MARKERS[0] in self._buffers and (
            int(state.get(prefix+MARKERS[0], -1)) != 1 or
            int(state.get(prefix+MARKERS[1], -1)) != ARMS.index(self.arm)):
            raise RuntimeError("Wrong reset-study checkpoint arm/version")
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)

    def adapter_diagnostics(self):
        stats = {}
        for level in (1, 2, 3):
            fre = getattr(self, f"fre{level}")
            stats[f"fre{level}_change_scale_absmean"] = fre.para1.detach().abs().mean()
            if self.arm != "A":
                stats.update({f"fre{level}_{key}": value for key,value in fre.core.latest_stats.items()})
        return stats

    def set_intervention(self, mode):
        if mode != "native" and (self.arm == "A" or mode not in (
            "no_detail_correction", "no_coarse_correction", "fixed_transform")):
            raise ValueError(mode)
        if self.arm != "A":
            for level in (1, 2, 3):
                getattr(self, f"fre{level}").core.audit = mode


def optimizer_groups(net, backbone_lr, retained_lr, module_lr):
    groups = {"backbone": [], "retained_adapters": [], "reset_fre": []}
    for name, parameter in net.named_parameters():
        fre = name.startswith(FRE_PREFIXES)
        inactive = fre and ((net.arm == "A" and net.is_permanently_frozen_parameter(name)) or
            (net.arm == "B" and (".core.predict." in name or ".core.update." in name)))
        parameter.requires_grad_(not inactive)
        if inactive:
            continue
        key = "reset_fre" if fre else "retained_adapters" if net.is_adapter_parameter(name) else "backbone"
        groups[key].append(parameter)
    rates = dict(backbone=backbone_lr, retained_adapters=retained_lr, reset_fre=module_lr)
    result = [dict(name=n, params=p, lr=rates[n]) for n,p in groups.items() if p]
    ids = [id(p) for g in result for p in g["params"]]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in net.parameters() if p.requires_grad}:
        raise RuntimeError("Optimizer coverage error")
    return result


def initialization_record(net):
    state = net.state_dict()
    remaining = {n:v for n,v in state.items() if not n.startswith(FRE_PREFIXES) and n not in MARKERS}
    fre = {n:v for n,v in state.items() if n.startswith(FRE_PREFIXES)}
    return dict(arm=net.arm, seed=net.reset_seed,
        non_fre_sha256=tensor_digest(remaining), reset_fre_sha256=tensor_digest(fre),
        initial_output="same pretrained surroundings with all three Fre acting as identity",
        source_fre_tensors_loaded=0, teacher_fit_updates=0,
        zero_residual_scale="original Fre para1=0 / para2=1; internal weights NOT all zero",
        total_parameters=sum(p.numel() for p in net.parameters()),
        trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))
