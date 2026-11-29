from collections import Counter
import copy
from experiments.official_msfn.data import EpochDataset,EpochWeightedSampler
from utils.dataset_utils import ORIGINAL_REFERENCE_COUNTS,ORIGINAL_REPEAT_FACTORS

TASK_IDS=(1,3,4,5,6)
TASKS=('denoise_25','derain','dehaze','deblur','enhance')


def family_probabilities(profile='uniform_five'):
    if profile=='uniform_five':return {i:1/5 for i in TASK_IDS}
    if profile!='preserve_family':raise ValueError('Unknown five-task sampling profile')
    masses={i:ORIGINAL_REFERENCE_COUNTS[i]*ORIGINAL_REPEAT_FACTORS[i] for i in range(7)}
    masses[1]=sum(masses[i] for i in (0,1,2))
    total=sum(masses[i] for i in TASK_IDS)
    return {i:masses[i]/total for i in TASK_IDS}


class FiveTaskDataset(EpochDataset):
    def __init__(self,args):
        if set(args.de_type)!=set(TASKS) or len(args.de_type)!=5:
            raise ValueError('Exactly five tasks required; denoising training/validation uses sigma25 only')
        args=copy.copy(args)
        if getattr(args,'five_task_profile','uniform_five')=='uniform_five':
            args.sampling_strategy='uniform_restoration'
        super().__init__(args)
        counts=Counter(s['de_type'] for s in self.sample_ids)
        if set(counts)!=set(TASK_IDS):raise RuntimeError('Missing/unexpected training degradation')
        if self.is_training:
            self.five_task_profile=getattr(args,'five_task_profile','uniform_five')
            probabilities=family_probabilities(self.five_task_profile)
            self._sampler=EpochWeightedSampler([probabilities[s['de_type']]/counts[s['de_type']] for s in self.sample_ids],
                                               args.samples_per_epoch,args.seed)
            self._sampler.set_epoch(getattr(args,'initial_sampler_epoch',0))
            print('Five-task FINAL sampling profile: '+self.five_task_profile,
                  {i:round(p,6) for i,p in probabilities.items()},flush=True)

    def summary(self):
        return dict(counts=dict(Counter(s['de_type'] for s in self.sample_ids)),
                    conditions=len(self.sample_ids),probabilities=family_probabilities(self.five_task_profile) if self.is_training else None)
