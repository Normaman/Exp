import copy
import torch
from torch import nn
from experiments.star_encoder_transfer.model import AdaIR as Source
from .operators import AdaptiveKernelOperator

ARMS=('spectral','dynamic')
PREFIX='adaptive_kernel_'
VERSION=1


class KernelFre(nn.Module):
    """Replace RGB FFT -> two guide CAs -> FreRefine; retain final CA/scales."""
    def __init__(self,previous,arm):
        super().__init__()
        self.operator=AdaptiveKernelOperator(previous.para1.shape[0],arm)
        self.operator.project_out.load_state_dict(previous.frequency_refine.proj.state_dict())
        self.channel_cross_agg=copy.deepcopy(previous.channel_cross_agg)
        self.para1=nn.Parameter(previous.para1.detach().clone())
        self.para2=nn.Parameter(previous.para2.detach().clone())
        self.latest_frequency_stats={}

    def forward(self,image,feature):
        # image is intentionally unused: no RGB split or task/GT input here.
        aggregate=self.operator(feature)
        return self.channel_cross_agg(feature,aggregate)*self.para1+feature*self.para2


class AdaIR(Source):
    def __init__(self,*args,configuration=PREFIX+'spectral',source_state=None,**kwargs):
        arm=configuration.removeprefix(PREFIX)
        if arm not in ARMS:raise ValueError('Choose spectral or matched dynamic control')
        super().__init__(*args,configuration='star_encoder_transfer_l2_joint',**kwargs)
        if source_state is not None:super().load_state_dict(source_state,strict=True)
        self.kernel_arm=arm
        self.fre3=KernelFre(self.fre3,arm)
        self.register_buffer('_adaptive_kernel_version',torch.tensor(VERSION))
        self.register_buffer('_adaptive_kernel_arm',torch.tensor(ARMS.index(arm)))
        for name,p in self.named_parameters():p.requires_grad_(not self.is_permanently_frozen_parameter(name))

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if (int(state_dict.get('_adaptive_kernel_version',-1))!=VERSION or
                int(state_dict.get('_adaptive_kernel_arm',-1))!=ARMS.index(self.kernel_arm)):
            raise RuntimeError('Native adaptive-kernel weights required; migrate source via source_state=')
        return nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)

    def _load_from_state_dict(self,state,prefix,*args,**kwargs):
        if '_adaptive_kernel_version' in self._buffers and (
                int(state.get(prefix+'_adaptive_kernel_version',-1))!=VERSION or
                int(state.get(prefix+'_adaptive_kernel_arm',-1))!=ARMS.index(self.kernel_arm)):
            raise RuntimeError('Wrong adaptive-kernel arm/version')
        super()._load_from_state_dict(state,prefix,*args,**kwargs)

    def load_migration(self,state):
        if (int(state.get('_adaptive_kernel_version',-1))!=VERSION or
                int(state.get('_adaptive_kernel_arm',-1))!=ARMS.index('dynamic')):
            raise RuntimeError('Shared migration must come from the dynamic arm')
        if any(v.abs().max()>0 for k,v in state.items() if k.startswith('fre3.operator.gain_generator.')):
            raise RuntimeError('Shared migration gains must stay exactly neutral')
        mapped=dict(state);mapped['_adaptive_kernel_arm']=self._adaptive_kernel_arm.detach().clone()
        return self.load_state_dict(mapped,strict=True)

    def is_adapter_parameter(self,name):
        return name.startswith('fre3.operator.') or super().is_adapter_parameter(name)

    def set_kernel_audit_mode(self,mode):
        if mode not in AdaptiveKernelOperator.MODES:raise ValueError(mode)
        self.fre3.operator.audit_mode=mode

    def parameter_summary(self):
        return dict(total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
            higher_lr=sum(p.numel() for n,p in self.named_parameters() if p.requires_grad and self.is_adapter_parameter(n)),
            replaced_fre=['fre3'],retained_soft_fre=['fre1','fre2'],retained_tksa=['decoder_level1.2.attn'],
            kernel_size=7,kernel_groups=2,kernels_shared_across_channels=True)
