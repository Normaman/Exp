"""Fresh internal operators, common pretrained skip scale, zero change scale.

Unlike v1, Fre is NOT initialized as an identity: output = source_para2 * S.
Keeping this trained interface avoids sending full-amplitude latent features
into a decoder trained for strongly rescaled features. No source internal Fre
operator/projection is transferred; no source change scale is transferred.
"""
import torch

from experiments.fre_reset_ablation.model import (
    AdaIR as ResetBase, ARMS, FRE_PREFIXES, MARKERS as OLD_MARKERS, tensor_digest,
)

MARKER = "_fre_scale_reset_version"
MARKERS = (*OLD_MARKERS, MARKER)
PREFIX = "fre_scale_reset_"


class AdaIR(ResetBase):
    def __init__(self, *args, configuration=PREFIX+"A", source_state=None,
                 reset_seed=20261013, **kwargs):
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args, configuration="fre_reset_"+arm,
                         source_state=source_state, reset_seed=reset_seed, **kwargs)
        with torch.no_grad():
            for level in (1, 2, 3):
                fre = getattr(self, f"fre{level}")
                if source_state is not None:
                    value = source_state[f"fre{level}.para2"]
                    if not torch.isfinite(value).all():
                        raise ValueError("Nonfinite source skip scale")
                    fre.para2.copy_(value)
        # No-source construction is only a placeholder for strict native
        # checkpoint loading; training/preflight always supply source_state.
        self.register_buffer(MARKER, torch.tensor(1))
        self.interface_source_supplied = source_state is not None

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if MARKER in self._buffers and int(state.get(prefix+MARKER, -1)) != 1:
            raise RuntimeError("Native scale-safe checkpoint required; v1 reset checkpoints are incompatible")
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def adapter_diagnostics(self):
        stats = super().adapter_diagnostics()
        for level in (1, 2, 3):
            stats[f"fre{level}_skip_scale_absmean"] = getattr(self, f"fre{level}").para2.detach().abs().mean()
        return stats


def optimizer_groups(net, backbone_lr, retained_lr, module_lr):
    groups = {"backbone": [], "retained_adapters": [], "reset_fre": []}
    for name, parameter in net.named_parameters():
        fre = name.startswith(FRE_PREFIXES)
        inactive = fre and ((net.arm == "A" and net.is_permanently_frozen_parameter(name)) or
            (net.arm == "B" and (".core.predict." in name or ".core.update." in name)))
        parameter.requires_grad_(not inactive)
        if inactive:
            continue
        # The common, pretrained interface is NOT a newly initialized weight.
        if fre:
            key = "retained_adapters" if name.endswith(".para2") else "reset_fre"
        else:
            key = "retained_adapters" if net.is_adapter_parameter(name) else "backbone"
        groups[key].append(parameter)
    rates = dict(backbone=backbone_lr, retained_adapters=retained_lr, reset_fre=module_lr)
    result = [dict(name=n,params=p,lr=rates[n]) for n,p in groups.items() if p]
    ids = [id(p) for g in result for p in g["params"]]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in net.parameters() if p.requires_grad}:
        raise RuntimeError("Optimizer coverage error")
    return result


def initialization_record(net):
    if not net.interface_source_supplied:
        raise RuntimeError("Training initialization requires the complete source checkpoint")
    state = net.state_dict()
    remaining = {n:v for n,v in state.items() if not n.startswith(FRE_PREFIXES) and n not in MARKERS}
    internal = {n:v for n,v in state.items() if n.startswith(FRE_PREFIXES) and not n.endswith(".para2")}
    scales = {n:v for n,v in state.items() if n.startswith(FRE_PREFIXES) and n.endswith(".para2")}
    return dict(arm=net.arm,seed=net.reset_seed,non_fre_sha256=tensor_digest(remaining),
        reset_fre_sha256=tensor_digest(internal),preserved_skip_sha256=tensor_digest(scales),
        initial_output="common source_para2 * current at all three Fre; NOT identity or guaranteed source equivalence",
        source_fre_tensors_loaded=3,source_fre_internal_tensors_loaded=0,teacher_fit_updates=0,
        zero_residual_scale="para1=0; para2 copied from source; internal convolutions normally initialized",
        total_parameters=sum(p.numel() for p in net.parameters()),
        trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))
