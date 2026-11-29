"""Complete vendored official StarIR, with optional three-scale modules."""
import torch
from torch import nn
from torch.nn import functional as F
from third_party.starir_reference.official_all_in_one_model import StarIR as OfficialStarIR
from .operators import LocalFrequencyCorrection

ARMS = ('baseline','proposal','gated','contribution')


class StarIR(OfficialStarIR):
    def __init__(self, arm='baseline', dim=48, num_blocks=(3,3,7), num_refinement_blocks=4, **kwargs):
        if arm not in ARMS: raise ValueError(arm)
        super().__init__(dim=dim,num_blocks=list(num_blocks),num_refinement_blocks=num_refinement_blocks,**kwargs)
        self.arm = arm
        # Preserve common backbone random initialization across arms.
        if arm!='baseline':
            with torch.random.fork_rng(devices=[]):
                self.local_frequency = nn.ModuleList([LocalFrequencyCorrection(c,arm) for c in (dim*4,dim*2,dim)])

    def set_audit_mode(self, mode):
        if mode not in ('native','bypass','uniform','shuffle'):raise ValueError(mode)
        for layer in getattr(self,'local_frequency',[]): layer.audit_mode=mode

    def forward(self, image, return_aux=False):
        height,width=image.shape[-2:]
        # All three official StarIR stages contain 8x8 FFTs: input multiple32.
        x=F.pad(image,(0,(-width)%32,0,(-height)%32),mode='replicate')
        if self.arm=='baseline':
            out=super().forward(x)[...,:height,:width]
            return (out,[]) if return_aux else out
        e1=self.encoder_level1(self.patch_embed(x))
        e2=self.encoder_level2(self.down1_2(e1))
        e3=self.encoder_level3(self.down2_3(e2))
        records=[]
        d3,a=self.local_frequency[0](self.decoder_level3(e3),x,return_aux)
        if a is not None:records.append(a)
        d2=self.decoder_level2(self.fuse2(self.up3_2(d3),e2))
        d2,a=self.local_frequency[1](d2,x,return_aux)
        if a is not None:records.append(a)
        d1=self.decoder_level1(self.fuse1(self.up2_1(d2),e1))
        d1,a=self.local_frequency[2](d1,x,return_aux)
        if a is not None:records.append(a)
        out=(self.output(self.refinement(d1))+x)[...,:height,:width]
        return (out,records) if return_aux else out
