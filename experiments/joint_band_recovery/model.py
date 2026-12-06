"""Three complete wavelet-only Fre replacements on the best AFEM carrier."""
import hashlib
import torch
from torch import nn

from experiments.bottleneck_afem.model import AdaIR as Source
from .operators import ARMS,AUDITS,RecoveryFre

PREFIX = "joint_band_recovery_"
FRE_PREFIXES = ("fre1.","fre2.","fre3.")
MARKERS = ("_joint_band_recovery_version","_joint_band_recovery_arm")


def tensor_digest(state):
    digest = hashlib.sha256()
    for name,value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(str((name,tuple(value.shape),str(value.dtype))).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class AdaIR(Source):
    def __init__(self,*args,configuration=PREFIX+"joint",source_state=None,**kwargs):
        kwargs.pop("num_experts",None)
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args,configuration="bottleneck_afem_rfem_afem",**kwargs)
        if source_state is not None:
            nn.Module.load_state_dict(self,source_state,strict=True)
        self.arm = arm
        self.discarded_keys = tuple(n for n in self.state_dict() if n.startswith(FRE_PREFIXES) and not n.endswith((".para1",".para2")))
        for level in (1,2,3):
            setattr(self,f"fre{level}",RecoveryFre(getattr(self,f"fre{level}"),arm))
        self.register_buffer(MARKERS[0],torch.tensor(1))
        self.register_buffer(MARKERS[1],torch.tensor(ARMS.index(arm)))
        if source_state is not None:
            remaining = {n:v for n,v in self.state_dict().items() if not n.startswith(FRE_PREFIXES) and n not in MARKERS}
            expected = {n:v for n,v in source_state.items() if not n.startswith(FRE_PREFIXES)}
            if set(remaining) != set(expected) or any(not torch.equal(v,expected[n]) for n,v in remaining.items()):
                raise RuntimeError("Changed non-Fre pretrained tensors")

    def _load_from_state_dict(self,state,prefix,*args,**kwargs):
        if MARKERS[0] in self._buffers and (int(state.get(prefix+MARKERS[0],-1)) != 1 or
                int(state.get(prefix+MARKERS[1],-1)) != ARMS.index(self.arm)):
            raise RuntimeError("Wrong native joint-band arm/version")
        super()._load_from_state_dict(state,prefix,*args,**kwargs)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        return nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)

    def set_intervention(self,mode,levels=(1,2,3)):
        if mode not in AUDITS or not set(levels) <= {1,2,3}:
            raise ValueError(mode)
        for level in (1,2,3):
            getattr(self,f"fre{level}").core.audit = mode if level in levels else "native"

    def adapter_diagnostics(self):
        stats = {}
        for level in (1,2,3):
            fre = getattr(self,f"fre{level}")
            stats.update({f"fre{level}_{k}":v for k,v in fre.core.latest_stats.items()})
            stats[f"fre{level}_skip_scale_absmean"] = fre.para2.detach().abs().mean()
            stats[f"fre{level}_change_scale_absmean"] = fre.para1.detach().abs().mean()
        return stats


def optimizer_groups(net,backbone_lr,retained_lr,new_lr):
    groups = {"backbone":[],"retained_adapters":[],"new_recovery":[]}
    for name,parameter in net.named_parameters():
        # All legacy dead Fre tensors were REMOVED; all remaining parameters
        # are on the active graph, including pure-Haar RGB conditioning.
        parameter.requires_grad_(True)
        fre = name.startswith(FRE_PREFIXES)
        if fre:
            key = "retained_adapters" if name.endswith((".para1",".para2")) else "new_recovery"
        else:
            key = "retained_adapters" if net.is_adapter_parameter(name) else "backbone"
        groups[key].append(parameter)
    rates = dict(backbone=backbone_lr,retained_adapters=retained_lr,new_recovery=new_lr)
    result = [dict(name=n,params=p,lr=rates[n]) for n,p in groups.items() if p]
    ids = [id(p) for g in result for p in g["params"]]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in net.parameters()}:
        raise RuntimeError("Optimizer coverage error")
    return result


def initialization_record(net):
    state = net.state_dict()
    non_fre = {n:v for n,v in state.items() if not n.startswith(FRE_PREFIXES) and n not in MARKERS}
    scales = {n:v for n,v in state.items() if n.startswith(FRE_PREFIXES) and n.endswith((".para1",".para2"))}
    return dict(arm=net.arm,non_fre_sha256=tensor_digest(non_fre),preserved_scales_sha256=tensor_digest(scales),
        source_fre_internal_tensors_loaded=0,teacher_fit_updates=0,
        initial_output="source para2 * current; source para1 retained, one zero readout per band; NOT identity Fre",
        fre_fft=False,old_frequency_refine=False,old_guide_ca=False,old_tail_ca=False,
        all_active_backbone_unfrozen=True,total_parameters=sum(p.numel() for p in net.parameters()),
        trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))
