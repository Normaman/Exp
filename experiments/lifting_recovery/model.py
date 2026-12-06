import torch
from torch import nn
from experiments.bottleneck_afem.model import AdaIR as Source
from .operators import ARMS,AUDITS,RecoveryFre

PREFIX = "lifting_recovery_"


class AdaIR(Source):
    def __init__(self,*args,configuration=PREFIX+"lifting",source_state=None,**kwargs):
        kwargs.pop("num_experts",None)
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args,configuration="bottleneck_afem_rfem_afem",**kwargs)
        if source_state is not None:
            nn.Module.load_state_dict(self,source_state,strict=True)
        self.arm = arm
        self.discarded_keys = tuple(k for k in self.state_dict() if k.startswith(("fre1.","fre2.","fre3."))
            and not any(part in k.split(".") for part in ("conv1","band_cutoff","para1","para2"))
            and ".frequency_refine.proj." not in k)
        for i in (1,2,3):
            setattr(self,f"fre{i}",RecoveryFre(getattr(self,f"fre{i}"),arm))
        self.register_buffer("_lifting_recovery_version",torch.tensor(1))
        self.register_buffer("_lifting_recovery_arm",torch.tensor(ARMS.index(arm)))

    def _load_from_state_dict(self,state,prefix,*args,**kwargs):
        if "_lifting_recovery_version" in self._buffers and (
            int(state.get(prefix+"_lifting_recovery_version",-1))!=1 or
            int(state.get(prefix+"_lifting_recovery_arm",-1))!=ARMS.index(self.arm)):
            raise RuntimeError("Wrong native lifting arm/version")
        super()._load_from_state_dict(state,prefix,*args,**kwargs)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        return nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)

    def load_common(self,state):
        if int(state.get("_lifting_recovery_arm",-1))!=ARMS.index("fixed"):
            raise RuntimeError("Common migration must be from FIXED Haar control")
        for name,value in state.items():
            if any(t in name for t in (".core.predict.readout.",".core.update.readout.")) and value.abs().max()>0:
                raise RuntimeError("Common P/U readouts must be exactly zero")
        state = dict(state)
        state["_lifting_recovery_arm"] = self._lifting_recovery_arm.detach().clone()
        return self.load_state_dict(state,strict=True)

    def set_intervention(self,mode,levels=(1,2,3)):
        if mode not in AUDITS or not set(levels)<={1,2,3}:
            raise ValueError((mode,levels))
        for i in (1,2,3):
            getattr(self,f"fre{i}").core.audit = mode if i in levels else "native"

    def adapter_diagnostics(self):
        return {f"fre{i}_{k}":v for i in (1,2,3) for k,v in getattr(self,f"fre{i}").core.latest_stats.items()}

    def parameter_summary(self):
        return dict(total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
            arm=self.arm,replaced_fre=["fre1","fre2","fre3"],old_guide_ca=False,
            old_fre_refine=False,old_tail_ca=False,latent_rfem_afem=True,
            soft_bands_as_condition_only=self.arm=="conditioned",same_as_original_output=False)


def optimizer_groups(net,backbone_lr,retained_lr,new_lr,fitting=False):
    groups = {"backbone":[],"retained_adapters":[],"new_recovery":[]}
    for name,p in net.named_parameters():
        fre = name.startswith(("fre1.","fre2.","fre3."))
        pu = ".core.predict." in name or ".core.update." in name
        condition = fre and ".condition." in name
        inactive = (condition and net.arm!="conditioned") or (pu and net.arm=="fixed")
        retained_condition = fre and any(t in name for t in (".condition.conv1.",".condition.band_cutoff."))
        new = fre and not name.endswith((".para1",".para2")) and not retained_condition
        p.requires_grad_(not inactive and (new or not fitting))
        if not p.requires_grad:
            continue
        retained = retained_condition or (not fre and net.is_adapter_parameter(name))
        groups["new_recovery" if new else "retained_adapters" if retained else "backbone"].append(p)
    rates = dict(backbone=backbone_lr,retained_adapters=retained_lr,new_recovery=new_lr)
    result = [dict(name=n,params=v,lr=rates[n]) for n,v in groups.items() if v]
    allocated = [id(p) for g in result for p in g["params"]]
    if len(allocated)!=len(set(allocated)) or set(allocated)!={id(p) for p in net.parameters() if p.requires_grad}:
        raise RuntimeError("Wrong optimizer coverage")
    return result
