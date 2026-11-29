"""Keep value-aggregation checkpointing, avoid small score-graph rematerialization."""
from contextlib import contextmanager
import torch
import torch.nn.functional as F

from experiments.reference_recovery.operators import ReferenceAttention
from .cache import cached_candidates


def scores_without_checkpoint(self,x,tone,value):
    q,k=self.routing(x).float().chunk(2,1)
    q,k=F.normalize(q,dim=1,eps=1e-6),F.normalize(k,dim=1,eps=1e-6)
    with torch.autocast(device_type=x.device.type,enabled=False):
        v=value.float()
        scale=v.square().mean((1,2,3),keepdim=True).sqrt().detach().clamp_min(1e-6)
        compatibility=torch.cat((v.mean(1,keepdim=True),(v.square().mean(1,keepdim=True)+1e-8).sqrt()),1)/scale
    n=x.shape[-2]*x.shape[-1]
    pieces=[self._scores(q,k,tone,compatibility,start,min(start+self.chunk,n))
            for start in range(0,n,self.chunk)]
    return torch.cat(pieces,1).transpose(1,2).reshape(x.shape[0],-1,*x.shape[-2:])


@contextmanager
def fast_execution():
    original=ReferenceAttention.scores
    with cached_candidates() as cache:
        ReferenceAttention.scores=scores_without_checkpoint
        try:yield cache
        finally:ReferenceAttention.scores=original
