"""Learned prediction/update coordinates, explicit recovery, inverse lifting.

Inspired by WINNet's lifting principle, NOT its official implementation or
denoising threshold model. A detail innovation is NOT labelled noise/texture.
Invertibility concerns the transform for a FIXED condition, not the restorer
or the whole trained AdaIR. No original guide CA/FreRefine/tail CA survives.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F

from net.model_original import LayerNorm, FreModule
from net.model_cart import CartFreModule
from experiments.local_band_transfer_v2.operators import haar_analysis, haar_synthesis

ARMS = ("fixed", "capacity", "lifting", "conditioned")
AUDITS = ("native", "fixed_transform", "shuffle_condition", "no_coarse_correction",
          "no_detail_correction", "identity_restorer")


class Predictor(nn.Module):
    def __init__(self, inputs, outputs, context=24):
        super().__init__()
        width = max(24, outputs//6, inputs//6)
        self.norm = LayerNorm(inputs+context, "WithBias")
        self.body = nn.Sequential(nn.Conv2d(inputs+context,width,1),nn.GELU(),
            nn.Conv2d(width,width,5,padding=2,groups=width),nn.GELU(),
            nn.Conv2d(width,width,1),nn.GELU())
        self.readout = nn.Conv2d(width,outputs,1)
        # Only readout zero. Once a common nonidentity restorer is fitted,
        # these heads must receive a gradient; no extra alpha/gamma gate.
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, value, condition):
        return self.readout(self.body(self.norm(torch.cat((value,condition),1))))


class BandRestorer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        width = max(16,channels//4)
        self.norm = LayerNorm(channels,"WithBias")
        self.body = nn.Sequential(nn.Conv2d(channels,width,1),nn.GELU(),
            nn.Conv2d(width,width,5,padding=2,groups=width),nn.GELU(),
            nn.Conv2d(width,width,3,padding=2,dilation=2,groups=width),nn.GELU())
        self.readout = nn.Conv2d(width,channels,1)
        nn.init.normal_(self.readout.weight,std=.01)
        nn.init.zeros_(self.readout.bias)

    def forward(self, value):
        # Signed correction; neither a shrinkage rule nor a confidence gate.
        return self.readout(self.body(self.norm(value)))


class SoftCondition(nn.Module):
    """Only conv1 + soft FFT masks; absolutely no pretrained guide attention."""
    _centered_frequency = staticmethod(CartFreModule._centered_frequency)
    fft = CartFreModule.fft
    shift = FreModule.shift
    unshift = FreModule.unshift

    def __init__(self, old, width):
        super().__init__()
        self.conv1 = copy.deepcopy(old.conv1)
        self.band_cutoff = copy.deepcopy(old.band_cutoff)
        channels = old.para1.numel()
        self.project = nn.Sequential(nn.Conv2d(2*channels,width,1),nn.GELU(),
            nn.Conv2d(width,width,3,padding=1,groups=width))

    def forward(self, image, feature_size, band_size):
        image = F.interpolate(image,feature_size,mode="bilinear",align_corners=False)
        high,low = self.fft(image)
        return F.interpolate(self.project(torch.cat((low,high),1)),band_size,
                             mode="bilinear",align_corners=False)


class LiftingCore(nn.Module):
    def __init__(self, channels, arm, context_width=24):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm,self.context_width,self.audit = arm,context_width,"native"
        self.predict = Predictor(channels,3*channels,context_width)
        self.update = Predictor(3*channels,channels,context_width)
        # Separate nonlinear restorers: high frequencies are not assumed to
        # be degradation; the coarse component also receives a correction.
        self.restore = nn.ModuleList(BandRestorer(channels) for _ in range(4))
        self.latest_stats = {}

    def analyze(self, coarse, detail, condition):
        innovation = detail.float()-self.predict(coarse,condition).float()
        updated = coarse.float()+self.update(innovation,condition).float()
        return updated,innovation

    def synthesize(self, updated, innovation, condition):
        coarse = updated.float()-self.update(innovation,condition).float()
        detail = innovation.float()+self.predict(coarse,condition).float()
        return coarse,detail

    def forward(self, current, condition=None):
        bands,size = haar_analysis(current.float())
        coarse,detail = bands[0],torch.cat(bands[1:],1)
        if condition is None:
            condition = current.new_zeros((current.shape[0],self.context_width,*coarse.shape[-2:]))
        if self.audit == "shuffle_condition":
            condition = condition.roll((max(1,coarse.shape[-2]//2),max(1,coarse.shape[-1]//3)),(-2,-1))
        lifted = self.arm in ("lifting","conditioned") and self.audit!="fixed_transform"
        a,d = self.analyze(coarse,detail,condition) if lifted else (coarse,detail)
        changes = [layer(value).float() for layer,value in zip(self.restore,(a,*d.chunk(3,1)))]
        if self.audit in ("no_coarse_correction","identity_restorer"):
            changes[0] = torch.zeros_like(changes[0])
        if self.audit in ("no_detail_correction","identity_restorer"):
            changes[1:] = [torch.zeros_like(t) for t in changes[1:]]
        corrected_a,corrected_d = a+changes[0],d+torch.cat(changes[1:],1)
        if lifted:
            # The exact SAME condition is used in both directions.
            restored_a,restored_d = self.synthesize(corrected_a,corrected_d,condition)
        else:
            restored_a,restored_d = corrected_a,corrected_d
            if self.arm=="capacity" and self.audit!="identity_restorer":
                # Same P/U parameter count (NOT matched FLOPs), ordinary within-coarse/within-
                # detail residual processing; no analysis/inverse coupling.
                own_detail = restored_d.reshape(current.shape[0],3,current.shape[1],*a.shape[-2:]).mean(1)
                restored_d = restored_d+self.predict(own_detail,condition)
                restored_a = restored_a+self.update(torch.cat((restored_a,)*3,1),condition)
        self.latest_stats = dict(coarse_correction_rms=changes[0].detach().float().square().mean().sqrt(),
            detail_correction_rms=torch.cat(changes[1:],1).detach().float().square().mean().sqrt(),
            coordinate_change_rms=(d-detail).detach().float().square().mean().sqrt())
        return haar_synthesis((restored_a,*restored_d.chunk(3,1)),size).to(current.dtype)


class RecoveryFre(nn.Module):
    def __init__(self, old, arm):
        super().__init__()
        channels = old.para1.numel()
        self.arm = arm
        self.para1 = nn.Parameter(old.para1.detach().clone())
        self.para2 = nn.Parameter(old.para2.detach().clone())
        self.core = LiftingCore(channels,arm)
        self.condition = SoftCondition(old,self.core.context_width)
        # Reuse a linear tensor initialization, NOT an old FreRefine operator.
        self.output = copy.deepcopy(old.frequency_refine.proj)

    def forward(self, image, current):
        band_size = ((current.shape[-2]+1)//2,(current.shape[-1]+1)//2)
        condition = self.condition(image,current.shape[-2:],band_size) if self.arm=="conditioned" else None
        restored = self.core(current,condition)
        return self.para1*self.output(restored)+self.para2*current
