"""Wide VALUE transport with independent local matching and RGB logit bias.

All fresh recovery payloads pass joint band-position aggregation. No old Fre,
independent restoration bypass, semantic confidence, or extra loss is added.
"""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.joint_band_recovery.operators import JointBandWindow,WaveletCondition
from experiments.local_band_transfer_v2.operators import haar_analysis,haar_synthesis

ARMS = ("wide","match","shared","proposal")
AUDITS = ("native","no_cross","uniform_attention","identity_references",
          "shuffle_condition","no_condition","shared_condition","off")


class LocalMatchingWindow(JointBandWindow):
    def __init__(self,channels,context=24,heads=4,window=4,arm="proposal"):
        if arm not in ARMS or channels % heads:
            raise ValueError("Unsupported V2 arm or channel/head dimensions")
        super().__init__(channels,context,heads,window,arm="joint")
        self.variant_arm = arm
        self.inner = max(heads,(max(heads,channels//2)//heads)*heads)
        self.value_width = channels
        if arm == "wide":
            # Capacity control: original direct feature+RGB matching, wider Q/K/V.
            self.matching = nn.Identity()
            self.qk = nn.Linear(channels+context,2*self.inner,bias=False)
            self.condition_qk = None
        else:
            # Shared over bands, but NOT shared with V. Two 3x3 layers provide
            # a 5x5 neighborhood in each subband. This is a descriptor, not a
            # guaranteed clean-structure estimate.
            self.matching = nn.Sequential(nn.Conv2d(channels,self.inner,1,bias=False),
                nn.Conv2d(self.inner,self.inner,3,padding=1,groups=self.inner),nn.GELU(),
                nn.Conv2d(self.inner,self.inner,3,padding=1,groups=self.inner),nn.GELU())
            self.qk = nn.Linear(self.inner,2*self.inner,bias=False)
            self.condition_dim = 4
            self.condition_qk = nn.Linear(context,2*heads*self.condition_dim,bias=False)
            self.condition_strength = nn.Parameter(torch.full((heads,1,1),.25))
        self.values = nn.ModuleList(nn.Linear(channels,channels,bias=False) for _ in range(4))
        self.outputs = nn.ModuleList(nn.Linear(channels,channels,bias=False) for _ in range(4))
        for output in self.outputs:
            nn.init.zeros_(output.weight)

    def _unpartition(self,tokens,b,h,w):
        n = self.window
        return tokens.reshape(b,h//n,w//n,4,n,n,self.value_width).permute(0,3,1,4,2,5,6).reshape(b,4,h,w,self.value_width)

    def _attend(self,q,k,v,shift,bias_q=None,bias_k=None):
        b,_,h,w,_ = q.shape
        n,p = self.window,self.window**2
        ph,pw = ((h+n-1)//n)*n,((w+n-1)//n)*n
        def tokens(value):
            width = value.shape[-1]
            value = F.pad(value.permute(0,1,4,2,3),(0,pw-w,0,ph-h)).permute(0,1,3,4,2)
            if shift:
                value = value.roll((-shift,-shift),(2,3))
            x = self._partition(value)
            return x.reshape(x.shape[0],4*p,self.heads,width//self.heads).transpose(1,2)
        qt,kt,vt = map(tokens,(q,k,v))
        with torch.autocast(device_type=q.device.type,enabled=False):
            content = F.normalize(qt.float(),dim=-1) @ F.normalize(kt.float(),dim=-1).transpose(-2,-1)
            logits = content*self.log_temperature.float().clamp(-4,4).exp()
            condition_bias = torch.zeros((),device=q.device)
            if bias_q is not None:
                cq,ck = tokens(bias_q).float(),tokens(bias_k).float()
                relation = (F.normalize(cq,dim=-1) @ F.normalize(ck,dim=-1).transpose(-2,-1))
                condition_bias = self.condition_strength.float().tanh()[None]*relation
                # A graph-connected zero is intentional in the no-condition
                # training arm; missing gradients must not hide broken wiring.
                if self.variant_arm == "match" or self.audit == "no_condition":
                    condition_bias = condition_bias*0
                logits = logits+condition_bias
            spatial = self.spatial_bias.float()[:,self.relative_index].repeat(1,4,4)
            band = self.band_bias.float().repeat_interleave(p,-2).repeat_interleave(p,-1)
            logits = logits+spatial[None]+band[None]
            if self.audit == "uniform_attention":
                logits = logits*0
            allowed = self._allowed(h,w,ph,pw,shift,q.device).repeat(b,1,1)
            attention = logits.masked_fill(~allowed[:,None],-torch.inf).softmax(-1)
            result = (attention @ vt.float()).transpose(1,2).reshape(-1,4*p,self.value_width)
            with torch.no_grad():
                bands = torch.arange(4,device=q.device).repeat_interleave(p)
                cross = bands[:,None] != bands[None,:]
                stats = dict(cross_band_mass=(attention*cross[None,None]).sum(-1).mean(),
                    attention_entropy=-(attention*attention.clamp_min(1e-12).log()).sum(-1).mean(),
                    condition_bias_absmean=condition_bias.abs().mean())
        result = self._unpartition(result,b,ph,pw)
        if shift:
            result = result.roll((shift,shift),(2,3))
        return result[:,:,:h,:w].to(v.dtype),stats

    def forward(self,current,condition):
        if self.audit not in AUDITS:
            raise ValueError(self.audit)
        bands,size = haar_analysis(current.float())
        z = torch.stack(bands,1).permute(0,1,3,4,2)
        b,_,h,w,_ = z.shape
        if condition.shape != (b,4,self.context,h,w):
            raise ValueError("Misaligned V2 RGB condition")
        if self.audit == "shuffle_condition":
            condition = condition.roll((max(1,h//2),max(1,w//3)),(-2,-1))
        if self.variant_arm == "shared" or self.audit == "shared_condition":
            condition = condition.mean((-2,-1),keepdim=True).expand_as(condition)
        context = self.condition_norm(condition.permute(0,1,3,4,2))
        descriptor = self.norm(z)+self.band_embedding[None,:,None,None]
        if self.variant_arm == "wide":
            if self.audit == "no_condition":
                context = context*0
            q,k = self.qk(torch.cat((descriptor,context),-1)).chunk(2,-1)
            cq = ck = None
        else:
            local = self.matching(descriptor.permute(0,1,4,2,3).reshape(b*4,self.channels,h,w))
            local = local.reshape(b,4,self.inner,h,w).permute(0,1,3,4,2)
            q,k = self.qk(local).chunk(2,-1)
            cq,ck = self.condition_qk(context).chunk(2,-1)
        v = torch.stack([layer(z[:,i]) for i,layer in enumerate(self.values)],1)
        a,s0 = self._attend(q,k,v,0,cq,ck)
        a_shift,s1 = self._attend(q,k,v,self.window//2,cq,ck)
        recovered = (a+a_shift)*.5
        updates = torch.stack([layer(recovered[:,i]) for i,layer in enumerate(self.outputs)],1)
        payload = haar_synthesis(tuple(updates.permute(0,1,4,2,3).unbind(1)),size)
        if self.audit == "off":
            payload = payload*0
        self.latest_stats = {key:((s0[key]+s1[key])*.5).detach() for key in s0}
        self.latest_stats["payload_rms"] = payload.detach().square().mean().sqrt()
        return payload.to(current.dtype)


class RecoveryFre(nn.Module):
    def __init__(self,old,arm="proposal"):
        super().__init__()
        channels = old.para1.numel()
        self.para1 = nn.Parameter(old.para1.detach().clone())
        self.para2 = nn.Parameter(old.para2.detach().clone())
        self.guide = WaveletCondition(24)
        self.core = LocalMatchingWindow(channels,arm=arm)

    def forward(self,image,current):
        payload = self.core(current,self.guide(image,current.shape[-2:]))
        update,skip = self.para1*payload,self.para2*current
        self.core.latest_stats.update(effective_update_rms=update.detach().float().square().mean().sqrt(),
            skip_writeback_rms=skip.detach().float().square().mean().sqrt())
        return skip+update
