"""Three-scale V3 prototype converted from a trained V2, never in-place.

This retains the effective base correction AND old CA for its base term.
Only the NEW centered innovation bypasses that CA/para1. It is not a claim
that all of FreModule was deleted, or that neutrality implies effectiveness.
The isolated local training entry does not modify historical experiment code.
"""
import copy

import torch
from torch import nn
import torch.nn.functional as F

from .operators import BASES, BandSpatialRecovery, NoMessageCorrection
from experiments.local_band_transfer_v2.model import AdaIR as V2


class RecoveryFre(nn.Module):
    def __init__(self, carrier, *, basis="haar", writeback="direct", row_chunk=8):
        super().__init__()
        if writeback not in ("direct", "through_tail"):
            raise ValueError(writeback)
        dim = carrier.para1.shape[0]
        carrier.frequency_refine = NoMessageCorrection(carrier.frequency_refine)
        self.carrier = carrier
        self.spatial = BandSpatialRecovery(dim, basis=basis, heads=4 if dim%4==0 else 1,
                                           row_chunk=row_chunk)
        self.writeback = writeback

    def forward(self, image, current):
        c = self.carrier
        observed = F.interpolate(image, current.shape[-2:], mode="bilinear", align_corners=False)
        high, low = c.fft(observed)
        high, low = c.channel_cross_l(high,current), c.channel_cross_h(low,current)
        aggregate, guide = c.frequency_refine(low,high,current)
        innovation = self.spatial(current,guide)
        if self.writeback == "through_tail":
            return c.channel_cross_agg(current,aggregate+innovation)*c.para1+current*c.para2
        base = c.channel_cross_agg(current,aggregate)*c.para1+current*c.para2
        return base+innovation


class AdaIR(nn.Module):
    def __init__(self, source, *, basis="haar", writeback="direct", row_chunk=8):
        super().__init__()
        if not isinstance(source,V2) or source.local_band_transfer_arm != "proposal":
            raise TypeError("Explicitly load a proposal V2 before conversion")
        if basis not in BASES or writeback not in ("direct","through_tail"):
            raise ValueError("Unknown basis/writeback")
        self.basis, self.writeback = basis, writeback
        self.backbone = copy.deepcopy(source)
        for level in (1,2,3):
            name = f"fre{level}"
            setattr(self.backbone,name,RecoveryFre(getattr(self.backbone,name),basis=basis,
                                                   writeback=writeback,row_chunk=row_chunk))
        self.register_buffer("_coherent_band_version",torch.tensor(1))
        self.register_buffer("_coherent_band_basis",torch.tensor(BASES.index(basis)))
        self.register_buffer("_coherent_band_writeback",torch.tensor(("direct","through_tail").index(writeback)))

    def forward(self,image):
        return self.backbone(image)

    def set_intervention(self,mode):
        from .operators import AUDITS
        if mode not in AUDITS: raise ValueError(mode)
        for level in (1,2,3):
            getattr(self.backbone,f"fre{level}").spatial.audit=mode

    def load_state_dict(self,state_dict,strict=True,assign=False):
        for name in ("_coherent_band_version","_coherent_band_basis","_coherent_band_writeback"):
            if name not in state_dict or int(state_dict[name]) != int(getattr(self,name)):
                raise RuntimeError("Wrong prototype version/basis/writeback; do not silently load another arm")
        return super().load_state_dict(state_dict,strict=strict,assign=assign)
