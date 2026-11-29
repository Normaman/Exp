"""5x5 spatial aggregation, separate matching/value paths, train-only teacher.

Self edges are excluded so relation supervision cannot be solved by an identity
attention matrix. Boundary padding is masked in both student and teacher.
Clean descriptors are a fixed proxy, not ground-truth semantic correspondence.
"""
import torch
from torch import nn
import torch.nn.functional as F

WINDOW = 5
WIDTH = 16


def neighbours(x, window=WINDOW):
    b,c,h,w=x.shape
    return F.unfold(x,window,padding=window//2).view(b,c,window*window,h,w)


def valid_neighbours(x):
    h,w=x.shape[-2:]
    if min(h,w)<2:
        raise ValueError('Spatial matching needs at least two pixels per axis')
    mask=neighbours(x.new_ones(1,1,h,w))[:,0].bool()
    mask[:,WINDOW*WINDOW//2]=False
    return mask


def local_log_prob(q,k,scale=5.):
    with torch.autocast(device_type=q.device.type,enabled=False):
        q=F.normalize(q.float(),dim=1,eps=1e-6)
        k=F.normalize(k.float(),dim=1,eps=1e-6)
        logits=(q.unsqueeze(2)*neighbours(k)).sum(1)*scale
        return logits.masked_fill(~valid_neighbours(q),-1e4).log_softmax(1)


@torch.no_grad()
def clean_relations(clean,size):
    """Two-scale contrast-normalized RGB patch descriptors; no trainable teacher."""
    x=F.interpolate(clean.detach().float(),size=size,mode='bilinear',align_corners=False)
    descriptors=[]
    for value in (x,F.avg_pool2d(F.pad(x,(1,1,1,1),mode='replicate'),3,stride=1)):
        b,c,h,w=value.shape
        patches=F.unfold(F.pad(value,(1,1,1,1),mode='replicate'),3).view(b,c,9,h,w)
        centered=patches-patches.mean(2,keepdim=True)
        # A floor limits amplification of tiny quantization/flat-region signals.
        centered=centered/(centered.square().mean((1,2),keepdim=True)+.02**2).sqrt()
        descriptors.append(centered.flatten(1,2))
    descriptor=torch.cat(descriptors,1)
    return local_log_prob(descriptor,descriptor).exp()


def relation_loss(log_prob,clean,task_ids):
    if log_prob is None:
        raise ValueError('Missing live student relations')
    mask=(task_ids>=0)&(task_ids<=3)
    if not mask.any():
        return log_prob.sum()*0
    teacher=clean_relations(clean[mask],log_prob.shape[-2:])
    # Mean per-pixel KL, not a sum that scales with image/window size.
    return F.kl_div(log_prob[mask].float(),teacher,reduction='none').sum(1).mean()


class LocalCorrection(nn.Module):
    def __init__(self,channels,mode):
        super().__init__()
        self.mode=mode
        self.matching=nn.Sequential(nn.Conv2d(channels*2,WIDTH,1,bias=False),
            nn.GELU(),nn.Conv2d(WIDTH,WIDTH,3,padding=1,groups=WIDTH,bias=False),nn.GELU())
        self.value=nn.Conv2d(channels,WIDTH,1,bias=False)
        self.current=nn.Conv2d(channels,WIDTH,1,bias=False)
        self.output=nn.Sequential(nn.GELU(),nn.Conv2d(WIDTH*2,channels,1,bias=False))
        # Shared paths consume the same random draws in conv/match variants.
        if mode=='conv':
            self.condition=nn.Conv2d(WIDTH,WIDTH,1,bias=False)
            self.spatial=nn.Conv2d(WIDTH,WIDTH,WINDOW,padding=WINDOW//2,groups=WIDTH,bias=False)
        else:
            self.q=nn.Conv2d(WIDTH,WIDTH,1,bias=False)
            self.k=nn.Conv2d(WIDTH,WIDTH,1,bias=False)
        self.gamma=nn.Parameter(torch.zeros(()))
        self.capture=False
        self.log_prob=None

    def forward(self,low,high,gated):
        condition=self.matching(torch.cat((low,high),1))
        value=self.value(high)
        if self.mode=='conv':
            aggregated=self.spatial(value+self.condition(condition))
        else:
            log_prob=local_log_prob(self.q(condition),self.k(condition))
            if self.capture:self.log_prob=log_prob
            aggregated=(log_prob.exp().unsqueeze(1).to(value.dtype)*neighbours(value)).sum(2)
        correction=self.output(torch.cat((self.current(gated),aggregated),1))
        return gated+self.gamma*correction
