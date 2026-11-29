"""Three Fre replacements + three complete decoder-stage local restoration.

Encoder/latent/Star, all soft cutoffs and guide CAs, GDFNs, trained TKSA,
skip connections and final refinement survive. Old FreRefine and final Fre
channel aggregators do not survive. No permanent teacher or RGB branch.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from experiments.star_encoder_transfer.model import AdaIR as Source
from .operators import ConditionedKernel, RestorationBlock, StageContext

ARMS = ('spectral', 'dynamic')
PREFIX = 'stage_adaptir_'
VERSION = 1
STAGES = ('decoder_level3', 'decoder_level2', 'decoder_level1')


class FrequencyStage(nn.Module):
    def __init__(self, previous, arm):
        super().__init__()
        channels = previous.para1.numel()
        self.guide = copy.deepcopy(previous)
        self.para1 = nn.Parameter(previous.para1.detach().clone())
        self.para2 = nn.Parameter(previous.para2.detach().clone())
        for name in ('para1','para2','frequency_refine','channel_cross_agg','conv','score_gen','rate_conv'):
            delattr(self.guide, name)
        self.condition = nn.Conv2d(2*channels, channels, 1)
        self.restore = ConditionedKernel(channels, arm)
        self.project_out = copy.deepcopy(previous.frequency_refine.proj)

    def forward(self, image, feature):
        rgb = F.interpolate(image, feature.shape[-2:], mode='bilinear', align_corners=False)
        high, low = self.guide.fft(rgb)
        high = self.guide.channel_cross_l(high, feature)
        low = self.guide.channel_cross_h(low, feature)
        condition = self.condition(torch.cat((low, high), 1))
        payload = self.project_out(self.restore(feature, feature, condition))
        return payload*self.para1 + feature*self.para2, condition


class AdaIR(Source):
    def __init__(self, *args, configuration=PREFIX+'spectral', source_state=None, **kwargs):
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:raise ValueError('Expected spectral or matched dynamic arm')
        super().__init__(*args, configuration='star_encoder_transfer_l2_joint', **kwargs)
        # Load source BEFORE changing any topology. Bypass inherited native-key
        # checks only here; public native loading below is deliberately strict.
        if source_state is not None:nn.Module.load_state_dict(self, source_state, strict=True)
        self.stage_arm = arm
        dims = [getattr(self,f'fre{i}').para1.numel() for i in (1,2,3)]
        self.guide_transitions = nn.ModuleList([
            nn.Conv2d(dims[0],dims[1],1), nn.Conv2d(dims[1],dims[2],1), nn.Conv2d(dims[2],dims[2],1)])
        self.decoder_context = nn.ModuleList([StageContext(d) for d in (dims[1],dims[2],dims[2])])
        for i in (1,2,3):setattr(self,f'fre{i}',FrequencyStage(getattr(self,f'fre{i}'),arm))
        for stage in STAGES:
            blocks = [RestorationBlock(block,arm,keep_tksa=(stage=='decoder_level1' and i==2))
                      for i,block in enumerate(getattr(self,stage))]
            setattr(self,stage,nn.ModuleList(blocks))
        self.register_buffer('_stage_adaptir_version',torch.tensor(VERSION))
        self.register_buffer('_stage_adaptir_arm',torch.tensor(ARMS.index(arm)))
        for p in self.parameters():p.requires_grad_(True)

    def _load_from_state_dict(self,state,prefix,*args,**kwargs):
        if '_stage_adaptir_version' in self._buffers and (
            int(state.get(prefix+'_stage_adaptir_version',-1))!=VERSION or
            int(state.get(prefix+'_stage_adaptir_arm',-1))!=ARMS.index(self.stage_arm)):
            raise RuntimeError('Wrong native stage-reconstruction arm/version')
        super()._load_from_state_dict(state,prefix,*args,**kwargs)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if (int(state_dict.get('_stage_adaptir_version',-1))!=VERSION or
            int(state_dict.get('_stage_adaptir_arm',-1))!=ARMS.index(self.stage_arm)):
            raise RuntimeError('Native stage reconstruction required; use source_state for source initialization')
        return nn.Module.load_state_dict(self,state_dict,strict=True,assign=assign)

    def load_migration(self,state):
        if int(state.get('_stage_adaptir_arm',-1))!=ARMS.index('dynamic'):
            raise RuntimeError('Common preparation must use dynamic control')
        if any(v.abs().max()>0 for k,v in state.items() if '.gain_generator.' in k):
            raise RuntimeError('Common preparation requires neutral gains')
        state=dict(state);state['_stage_adaptir_arm']=self._stage_adaptir_arm.detach().clone()
        return self.load_state_dict(state)

    def is_permanently_frozen_parameter(self,name):
        return False  # Unused old Fre compatibility layers were removed.

    def is_replacement_parameter(self,name):
        if name.startswith(('guide_transitions.','decoder_context.')):return True
        if name.startswith(('fre1.','fre2.','fre3.')):
            return '.guide.' not in name and not name.endswith(('.para1','.para2'))
        return any(name.startswith(stage+'.') and '.attn.' in name and
                   not name.startswith('decoder_level1.2.attn.') for stage in STAGES)

    def is_adapter_parameter(self,name):
        return self.is_replacement_parameter(name) or super().is_adapter_parameter(name)

    def set_kernel_mode(self,mode):
        if mode not in ConditionedKernel.MODES:raise ValueError(mode)
        for module in self.modules():
            if isinstance(module,ConditionedKernel):module.audit_mode=mode

    def set_neutral_gains(self,enabled):
        for module in self.modules():
            if isinstance(module,ConditionedKernel):module.neutral_gains=enabled

    def _decode(self,index,feature,condition):
        condition=F.interpolate(condition,feature.shape[-2:],mode='bilinear',align_corners=False)
        condition=self.guide_transitions[index](condition)
        feature=self.decoder_context[index](feature)
        for block in getattr(self,STAGES[index]):
            feature=(checkpoint(block,feature,condition,use_reentrant=False)
                     if self.training and torch.is_grad_enabled() else block(feature,condition))
        return feature

    def forward(self,image,noise_emb=None,return_stages=False):
        e1=self._stage(self.encoder_level1,self.patch_embed(image))
        e2=self._stage(self.encoder_level2,self.down1_2(e1))
        e3=self._stage(self.encoder_level3,self.down2_3(e2))
        latent=self._stage(self.latent,self.down3_4(e3))
        latent,c1=self.fre1(image,latent)
        d3=self._decode(0,self.reduce_chan_level3(torch.cat((self.up4_3(latent),e3),1)),c1)
        f2,c2=self.fre2(image,d3)
        d2=self._decode(1,self.reduce_chan_level2(torch.cat((self.up3_2(f2),e2),1)),c2)
        f3,c3=self.fre3(image,d2)
        d1=self._decode(2,torch.cat((self.up2_1(f3),e1),1),c3)
        prediction=self.output(self._stage(self.refinement,d1))+image
        if return_stages:
            return prediction,dict(fre1=latent,decoder_level3=d3,fre2=f2,decoder_level2=d2,fre3=f3,decoder_level1=d1)
        return prediction

    def parameter_summary(self):
        return dict(total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
            replacement_parameters=sum(p.numel() for n,p in self.named_parameters() if self.is_replacement_parameter(n)),
            replaced_fre=3,replaced_mdta=sum(not b.keep_tksa for s in STAGES for b in getattr(self,s)),
            retained_tksa=['decoder_level1.2.attn'],retained_refinement_blocks=len(self.refinement),
            kernel_size=7,frequency_groups=2,rfem_depth_per_decoder_stage=1,
            soft_bands=True,old_fre_gates=False,old_fre_final_ca=False)
