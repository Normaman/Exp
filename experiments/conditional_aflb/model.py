"""A--F: original AdaIR versus complete THREE-AFLB replacements.

No soft-band/TKSA/Star/AFEM/old-update calibration imports. For new arms,
old FreModule objects are replaced, not bypassed behind an added branch.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from net.model_original import AdaIR as OriginalAdaIR, FreModule
from .operators import NewRestorationBlock, AUDITS
from .mask_control import NonemptyMaskFreModule

VERSION = 2  # Learned skip-scale interface; incompatible with failed v1 fits.
REPLACEMENT_ARMS = ('unconditioned','spatial','spectral','joint','joint_fft')
ORIGINAL_ARMS = ('baseline','mask_control')
ARMS = ('baseline',*REPLACEMENT_ARMS,'mask_control')
CONDITIONS = dict(baseline=(False,False),unconditioned=(False,False),
                  spatial=(True,False),spectral=(False,True),joint=(True,True),joint_fft=(True,True))


class CheckpointSequence(nn.Sequential):
    def forward(self, value):
        for block in self:
            value=(checkpoint(block,value,use_reentrant=False)
                   if self.training and torch.is_grad_enabled() else block(value))
        return value


class AdaIR(OriginalAdaIR):
    def __init__(self, *args, arm='joint', max_width=64, window=8, row_chunk=32,
                 activation_checkpoint=False, **kwargs):
        if arm not in ARMS or max_width < 4: raise ValueError('Known arm and width>=4 required')
        if kwargs.get('decoder',True) is not True: raise ValueError('All three decoder AFLBs required')
        super().__init__(*args, **kwargs)
        self.arm = arm
        if arm in REPLACEMENT_ARMS:
            # Fork after ORIGINAL construction: all original backbone tensors
            # and all common new-block tensors match for a common RNG seed.
            with torch.random.fork_rng(devices=[]):
                for name in ('fre1','fre2','fre3'):
                    channels = getattr(self,name).para1.shape[0]
                    setattr(self,name,NewRestorationBlock(channels,min(max_width,max(4,channels//4)),
                        *CONDITIONS[arm],window=window,row_chunk=row_chunk))
        elif arm=='mask_control':
            with torch.random.fork_rng(devices=[]):
                for name in ('fre1','fre2','fre3'):
                    setattr(self,name,NonemptyMaskFreModule.from_original(getattr(self,name)))
        self.register_buffer('_conditional_aflb_version',torch.tensor(VERSION))
        self.register_buffer('_conditional_aflb_arm',torch.tensor(ARMS.index(arm)))
        if activation_checkpoint:
            for name in ('encoder_level1','encoder_level2','encoder_level3','latent',
                         'decoder_level3','decoder_level2','decoder_level1','refinement'):
                setattr(self,name,CheckpointSequence(*getattr(self,name)))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if (int(state_dict.get('_conditional_aflb_version',-1))!=VERSION or
            int(state_dict.get('_conditional_aflb_arm',-1))!=ARMS.index(self.arm)):
            raise RuntimeError('Native conditional-AFLB checkpoint arm/version mismatch; no silent migration')
        return nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)

    def set_intervention(self, mode):
        if mode not in AUDITS: raise ValueError(mode)
        if self.arm in ORIGINAL_ARMS and mode != 'native':
            raise ValueError('Replacement interventions do not apply to original AFLB')
        if self.arm in REPLACEMENT_ARMS:
            for name in ('fre1','fre2','fre3'):getattr(self,name).audit_mode=mode

    def parameter_summary(self):
        return dict(total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
            restoration_total=sum(p.numel() for n,p in self.named_parameters() if n.startswith(('fre1.','fre2.','fre3.'))),
            restoration_trainable=sum(p.numel() for n,p in self.named_parameters()
                if n.startswith(('fre1.','fre2.','fre3.')) and p.requires_grad),
            original_aflb_instances=sum(isinstance(m,FreModule) for m in self.modules()),
            replacement_instances=sum(isinstance(m,NewRestorationBlock) for m in self.modules()),
            no_GT_or_task_at_inference=True, all_active_backbone_unfrozen=True)
