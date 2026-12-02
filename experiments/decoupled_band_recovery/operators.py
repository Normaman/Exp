"""Learn band restoration through A, not through the near-zero A-A0 factor.

Local and image-shared arms have identical parameters and zero-update starts.
This is a trainability hypothesis, NOT evidence of useful/clean references.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
import torch.nn.functional as F

from experiments.coherent_band_recovery.operators import BandSpatialRecovery, OFFSETS, analysis, synthesis

ARMS=("base","coupled_local","decoupled_shared","decoupled_local")
AUDITS=("native","off","fixed_references","image_shared","identity_values",
        "no_router_condition","shuffle_router_condition","no_value_condition","shuffle_scores")


class NoRecovery(nn.Module):
    def __init__(self):
        super().__init__();self.audit="native";self.latest_stats={}

    def forward(self,current,guide):
        self.latest_stats={}
        return torch.zeros_like(current)


class DecoupledRecovery(nn.Module):
    def __init__(self,source,*,arm="decoupled_local",row_chunk=8):
        super().__init__()
        if not isinstance(source,BandSpatialRecovery) or source.basis!="haar":
            raise TypeError("Requires the inspected Haar V3 operator")
        if arm not in ARMS[1:] or row_chunk<1:raise ValueError("Invalid arm/chunk")
        self.arm=arm;self.dim=source.dim;self.heads=source.heads;self.row_chunk=row_chunk
        self.state_descriptor=copy.deepcopy(source.state_descriptor)
        self.guide_descriptor=copy.deepcopy(source.guide_descriptor)
        self.score=copy.deepcopy(source.score)
        nn.init.zeros_(self.score[-1].weight)
        hidden=max(self.dim//4,16)
        self.values=nn.ModuleList([nn.Sequential(
            nn.Conv2d(2*self.dim,hidden,1,bias=False),nn.GELU(),
            nn.Conv2d(hidden,hidden,3,padding=1,padding_mode="replicate",groups=hidden),nn.GELU(),
            nn.Conv2d(hidden,self.dim,1,bias=True)) for _ in range(4)])
        for value in self.values:
            nn.init.zeros_(value[-1].weight);nn.init.zeros_(value[-1].bias)
        self.audit="native";self.latest_stats={}

    def probabilities(self,state,guide):
        b,d,h,w=state.shape
        sp=F.pad(state,(2,)*4,mode="replicate");gp=F.pad(guide,(2,)*4,mode="replicate")
        valid=F.pad(state.new_ones((1,1,h,w)),(2,)*4)
        scores=[];masks=[]
        for start in range(0,h,self.row_chunk):
            stop=min(h,start+self.row_chunk)
            sn=BandSpatialRecovery._neighbors(sp,start,stop,w)
            gn=BandSpatialRecovery._neighbors(gp,start,stop,w)
            st=state[...,start:stop,:].unsqueeze(1).expand_as(sn)
            gt=guide[...,start:stop,:].unsqueeze(1).expand_as(gn)
            pair=torch.cat((st,sn,(st-sn).abs(),gt,gn,(gt-gn).abs()),2)
            score=self.score(pair.reshape(b*len(OFFSETS),6*d,stop-start,w))
            scores.append(score.reshape(b,len(OFFSETS),self.heads,stop-start,w).transpose(1,2).float())
            masks.append(BandSpatialRecovery._neighbors(valid,start,stop,w)[:,:,0].unsqueeze(1)>0)
        score=torch.cat(scores,-2);mask=torch.cat(masks,-2)
        if self.arm=="decoupled_shared" or self.audit=="image_shared":
            interior=score[...,2:-2,2:-2] if min(h,w)>4 else score
            score=interior.mean((-2,-1),keepdim=True).expand_as(score)
        if self.audit=="shuffle_scores":
            score=score.roll((max(1,h//2),max(1,w//2)),(-2,-1))
        bias=score.new_zeros((1,1,len(OFFSETS),1,1));bias[:,:,0]=math.log(len(OFFSETS)-1)
        prior=bias.expand(1,1,len(OFFSETS),h,w).masked_fill(~mask,-torch.inf).softmax(2)
        probability=(score+bias).masked_fill(~mask,-torch.inf).softmax(2)
        if self.audit=="fixed_references":probability=prior.expand_as(probability)
        return probability,prior

    def forward(self,current,guide):
        if self.audit not in AUDITS:raise ValueError(self.audit)
        if self.audit=="off":
            self.latest_stats={"innovation_rms":current.new_zeros(())}
            return torch.zeros_like(current)
        bands,size=analysis(current,"haar");guides,_=analysis(guide,"haar")
        state=self.state_descriptor(BandSpatialRecovery.descriptor_input(bands))
        context=self.guide_descriptor(BandSpatialRecovery.descriptor_input(guides))
        if self.audit=="no_router_condition":context=torch.zeros_like(context)
        if self.audit=="shuffle_router_condition":
            context=context.roll((max(1,context.shape[-2]//2),max(1,context.shape[-1]//2)),(-2,-1))
        probability,prior=self.probabilities(state,context)
        difference=probability-prior
        if self.audit=="no_value_condition":guides=tuple(torch.zeros_like(g) for g in guides)
        corrections=torch.stack([op(torch.cat((z,g),1)) for z,g,op in zip(bands,guides,self.values)],1)
        if self.audit=="identity_values":corrections=torch.zeros_like(corrections)
        originals=torch.stack(bands,1)
        b,_,c,h,w=originals.shape
        # R gets full-probability weighting in the decoupled arms, not A-A0.
        correction_weights=difference if self.arm=="coupled_local" else probability
        zp=F.pad(originals.reshape(b,4*c,h,w),(2,)*4,mode="replicate")
        rp=F.pad(corrections.reshape(b,4*c,h,w),(2,)*4,mode="replicate")
        reference_parts=[];value_parts=[]
        for start in range(0,h,self.row_chunk):
            stop=min(h,start+self.row_chunk)
            shape=(b,len(OFFSETS),4,self.heads,c//self.heads,stop-start,w)
            zn=BandSpatialRecovery._neighbors(zp,start,stop,w).reshape(shape)
            rn=BandSpatialRecovery._neighbors(rp,start,stop,w).reshape(shape)
            dw=difference[...,start:stop,:].transpose(1,2)[:,:,None,:,None]
            aw=correction_weights[...,start:stop,:].transpose(1,2)[:,:,None,:,None]
            reference_parts.append((zn.float()*dw).sum(1).reshape(b,4,c,stop-start,w))
            value_parts.append((rn.float()*aw).sum(1).reshape(b,4,c,stop-start,w))
        reference=torch.cat(reference_parts,-2)
        restoration=torch.cat(value_parts,-2)
        update=synthesis(tuple((reference+restoration).to(current.dtype).unbind(1)),size,"haar")
        with torch.no_grad():
            interior=difference[...,2:-2,2:-2] if min(h,w)>4 else difference
            self.latest_stats=dict(
                probability_change=difference.square().mean().sqrt().detach(),
                learned_spatial_variation=(interior-interior.mean((-2,-1),keepdim=True)).square().mean().sqrt().detach(),
                band_correction_rms=corrections.float().square().mean().sqrt().detach(),
                reference_update_rms=reference.square().mean().sqrt().detach(),
                value_update_rms=restoration.square().mean().sqrt().detach(),
                innovation_rms=update.float().square().mean().sqrt().detach())
        return update
