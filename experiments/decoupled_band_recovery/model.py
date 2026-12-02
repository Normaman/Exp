"""Replace V3's weak differential operator, not its trained carrier/backbone."""
import copy

import torch
from torch import nn

from experiments.coherent_band_recovery.model import AdaIR as V3
from .operators import ARMS,AUDITS,DecoupledRecovery,NoRecovery


class AdaIR(V3):
    def __init__(self,source,*,arm="decoupled_local",row_chunk=8):
        nn.Module.__init__(self)
        if not isinstance(source,V3) or hasattr(source,"_decoupled_band_version") or source.basis!="haar" or source.writeback!="direct":
            raise TypeError("Explicitly load a Haar/direct V3 source first")
        if arm not in ARMS:raise ValueError(arm)
        self.arm=arm;self.basis="haar";self.writeback="direct"
        self.backbone=copy.deepcopy(source.backbone)
        for level in (1,2,3):
            fre=getattr(self.backbone,f"fre{level}")
            fre.spatial=NoRecovery() if arm=="base" else DecoupledRecovery(fre.spatial,arm=arm,row_chunk=row_chunk)
        self.register_buffer("_decoupled_band_version",torch.tensor(1))
        self.register_buffer("_decoupled_band_arm",torch.tensor(ARMS.index(arm)))
        # Source was evaluated for migration; a newly constructed training
        # model should not inherit eval-mode flags from that source copy.
        self.backbone.train(self.training)

    def set_intervention(self,mode):
        if mode not in AUDITS:raise ValueError(mode)
        for level in (1,2,3):getattr(self.backbone,f"fre{level}").spatial.audit=mode

    def load_state_dict(self,state_dict,strict=True,assign=False):
        for key in ("_decoupled_band_version","_decoupled_band_arm"):
            if key not in state_dict or int(state_dict[key])!=int(getattr(self,key)):
                raise RuntimeError("Wrong decoupled module version/arm")
        return nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)
