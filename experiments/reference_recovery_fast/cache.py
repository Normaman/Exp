"""Bounded, nonpersistent cache of immutable candidate indices and masks."""
from collections import OrderedDict
from contextlib import contextmanager

from experiments.reference_recovery import operators

ORIGINAL=operators.candidate_indices


class CandidateCache:
    def __init__(self,max_bytes=32*1024**2):
        self.entries=OrderedDict();self.bytes=0;self.max_bytes=max_bytes
        self.hits=0;self.misses=0

    def __call__(self,h,w,start,end,device):
        key=(h,w,start,end,str(device))
        if key in self.entries:
            self.hits+=1;self.entries.move_to_end(key);return self.entries[key]
        self.misses+=1;values=ORIGINAL(h,w,start,end,device)
        size=sum(t.numel()*t.element_size() for t in values)
        if size<=self.max_bytes:
            while self.bytes+size>self.max_bytes:
                _,old=self.entries.popitem(last=False)
                self.bytes-=sum(t.numel()*t.element_size() for t in old)
            self.entries[key]=values;self.bytes+=size
        return values


@contextmanager
def cached_candidates():
    previous=operators.candidate_indices;cache=CandidateCache()
    operators.candidate_indices=cache
    try:yield cache
    finally:operators.candidate_indices=previous
