import hashlib
import numpy as np
import torch
from torch.utils.data import Sampler
from experiments.multiscale_tksa.data import FiveTaskDataset,TASK_IDS


class PairedSampler(Sampler):
    """Two-item batches; 20% are aligned rain/noise, task quotas remain ~20% each."""
    def __init__(self,samples,num_samples,seed,paired=True):
        if num_samples<10 or num_samples%2:raise ValueError('An even image budget >=10 is required')
        self.by_task={t:[i for i,s in enumerate(samples) if s['de_type']==t] for t in TASK_IDS}
        if any(not v for v in self.by_task.values()):raise ValueError('Missing task')
        self.num_samples,self.seed,self.epoch,self.paired=num_samples,seed,0,paired

    def set_epoch(self,epoch):self.epoch=int(epoch)
    def __len__(self):return self.num_samples

    def __iter__(self):
        epoch=self.epoch;g=torch.Generator().manual_seed((self.seed+1000003*epoch)%(2**63-1))
        quotas={t:self.num_samples//5 for t in TASK_IDS}
        for i in range(self.num_samples%5):quotas[TASK_IDS[(i+epoch)%5]]+=1
        paired=min(round(self.num_samples//2*.2),quotas[1],quotas[3])
        deck=[t for t in TASK_IDS for _ in range(quotas[t]-(paired if t in (1,3) else 0))]
        deck=[deck[i] for i in torch.randperm(len(deck),generator=g).tolist()]
        units=[None]*paired+[tuple(deck[i:i+2]) for i in range(0,len(deck),2)]
        def draw(task):
            values=self.by_task[task]
            return values[int(torch.randint(len(values),(1,),generator=g))]
        for position,u in enumerate(torch.randperm(len(units),generator=g).tolist()):
            tasks=units[u]
            if tasks is None:
                index=draw(3)
                independent_noise=draw(1)  # Consume identical random draws in every arm.
                yield index,2*position,epoch,1 if self.paired else 0
                yield index if self.paired else independent_noise,2*position+1,epoch,2 if self.paired else 0
            else:
                for slot,task in enumerate(tasks):yield draw(task),2*position+slot,epoch,0


class PairedDataset(FiveTaskDataset):
    def __init__(self,args):
        if getattr(args,'five_task_profile','uniform_five')!='uniform_five':raise ValueError('Paired experiment fixes uniform five-task quotas')
        super().__init__(args);self._pair_cache=None
        if self.is_training:
            self._sampler=PairedSampler(self.sample_ids,args.samples_per_epoch,args.seed,
                                        paired=getattr(args,'encoder_study_arm','aligned')!='control')
            self._sampler.set_epoch(getattr(args,'initial_sampler_epoch',0))

    def __getitem__(self,key):
        if not isinstance(key,tuple) or len(key)!=4:
            metadata,x,y=super().__getitem__(key)
            return [metadata[0],metadata[1],-1],x,y
        index,position,epoch,view=key
        if view==0:
            metadata,x,y=super().__getitem__((index,position,epoch))
            return [metadata[0],metadata[1],-1],x,y
        pair_position=position//2;cache_key=(index,pair_position,epoch)
        if self.sample_ids[index]['de_type']!=3:raise RuntimeError('Cross-degradation pair must originate from a training rain record')
        if self._pair_cache is None or self._pair_cache[0]!=cache_key:
            record=super().__getitem__((index,2*pair_position,epoch))
            self._pair_cache=(cache_key,record)
        metadata,x,y=self._pair_cache[1]
        if view==1:return [metadata[0],3,pair_position],x,y
        digest=hashlib.sha256(f'paired-noise:{self.args.seed}:{epoch}:{pair_position}:{index}'.encode()).digest()
        g=np.random.default_rng(int.from_bytes(digest[:8],'little'))
        clean=np.rint(y.numpy().transpose(1,2,0)*255.).astype(np.uint8)
        noisy=np.clip(clean+g.standard_normal(clean.shape)*25.,0,255).astype(np.uint8)
        self._pair_cache=None
        return [str(metadata[0])+'#paired-noise25',1,pair_position],self.toTensor(noisy),y
