import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from experiments.soft_tksa.model import AdaIR as SoftTKSA,MARKERS as DONOR_MARKERS
from .operators import JointQKFusion,DualStreamFusion

ARMS=('control','spatial','joint','dual')
SCALES=('fre1','fre2','fre3')
MARKERS=('_spatial_frequency_arm','_spatial_frequency_version')
EXISTING='decoder_level1.2.attn'


class FrequencyFusion(nn.Module):
    def __init__(self,legacy,arm):
        super().__init__();self.legacy=legacy;self.arm=arm;self.progress=0.;self.audit_mode='native'
        channels=legacy.para1.numel();heads=legacy.channel_cross_l.num_head
        self.fusion=(DualStreamFusion(channels,heads) if arm=='dual' else
                     JointQKFusion(channels,heads,spatial_control=arm=='spatial'))
        legacy.channel_cross_agg.requires_grad_(False)

    def forward(self,image,spatial):
        if self.audit_mode=='legacy' or self.progress==0.:return self.legacy(image,spatial)
        source=self.legacy
        resized=F.interpolate(image,spatial.shape[-2:],mode='bilinear',align_corners=False)
        high,low=source.fft(resized)
        high=source.channel_cross_l(high,spatial);low=source.channel_cross_h(low,spatial)
        low,high=source._modulate(low,high,spatial,None)
        frequency=source.frequency_refine(low,high)
        aggregate=self.fusion(spatial,low,high,frequency,self.audit_mode)
        if self.progress<1.:
            aggregate=(1-self.progress)*source.channel_cross_agg(spatial,frequency)+self.progress*aggregate
        return aggregate*source.para1+spatial*source.para2


class AdaIR(SoftTKSA):
    def __init__(self,*args,configuration='spatial_frequency_joint',**kwargs):
        arm=configuration.removeprefix('spatial_frequency_')
        if arm not in ARMS:raise ValueError(arm)
        super().__init__(*args,configuration='soft_tksa_soft',**kwargs)
        self._donor_keys=frozenset(self.state_dict());self.fusion_arm=arm
        if arm!='control':
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+47123)
                for name in SCALES:setattr(self,name,FrequencyFusion(getattr(self,name),arm))
        self.register_buffer(MARKERS[0],torch.tensor(ARMS.index(arm)))
        self.register_buffer(MARKERS[1],torch.tensor(1))
        self.register_buffer('_fusion_progress',torch.tensor(1. if arm=='control' else 0.))
        self.set_fusion_progress(float(self._fusion_progress))

    def allowed_missing_from_original(self):
        return MARKERS+('_fusion_progress',)+tuple(name+'.fusion.' for name in SCALES)

    def is_adapter_parameter(self,name):
        return '.band_cutoff.' in name or name.endswith('.attn.mixture_logits') or name.startswith(tuple(n+'.fusion.' for n in SCALES))

    def is_permanently_frozen_parameter(self,name):
        return self.fusion_arm!='control' and name.startswith(tuple(n+'.legacy.channel_cross_agg.' for n in SCALES))

    def set_fusion_progress(self,value):
        if not math.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid fusion migration progress')
        value=float(torch.tensor(value,dtype=self._fusion_progress.dtype))
        self._fusion_progress.fill_(1. if self.fusion_arm=='control' else value)
        if self.fusion_arm!='control':
            for name in SCALES:getattr(self,name).progress=value

    @property
    def fully_fused(self):return self.fusion_arm=='control' or self.fre1.progress==1.

    def set_audit_mode(self,mode):
        if self.fusion_arm!='control':
            for name in SCALES:getattr(self,name).audit_mode=mode

    def _load_from_state_dict(self,state_dict,prefix,*args,**kwargs):
        # Lightning loads the containing module recursively, bypassing this
        # model's public load_state_dict. Restore host progress here as well.
        if prefix+MARKERS[0] in state_dict:
            if int(state_dict[prefix+MARKERS[0]])!=ARMS.index(self.fusion_arm) or int(state_dict.get(prefix+MARKERS[1],0))!=1:
                raise RuntimeError('Recursive checkpoint load has wrong fusion arm/version')
        super()._load_from_state_dict(state_dict,prefix,*args,**kwargs)
        self.set_fusion_progress(float(self._fusion_progress))

    def load_state_dict(self,state_dict,strict=True,assign=False):
        state=dict(state_dict)
        if MARKERS[0] in state:
            if set(state)!=set(self.state_dict()) or int(state[MARKERS[0]])!=ARMS.index(self.fusion_arm) or int(state.get(MARKERS[1],0))!=1:
                raise RuntimeError('Wrong or incomplete spatial-frequency checkpoint')
        else:
            if strict or set(state)!=self._donor_keys:raise RuntimeError('Complete trained soft-TKSA donor required')
            if self.fusion_arm!='control':
                for key in list(state):
                    for name in SCALES:
                        if key.startswith(name+'.'):
                            state[name+'.legacy.'+key[len(name)+1:]]=state.pop(key);break
        if int(state.get(DONOR_MARKERS[0],-1))!=0 or int(state.get(DONOR_MARKERS[1],0))!=1 or float(state.get(EXISTING+'.sparse_progress',0.))!=1.:
            raise RuntimeError('Soft bands and fully enabled existing TKSA must be preserved')
        result=nn.Module.load_state_dict(self,state,strict=strict,assign=assign)
        return result

    def _stage(self,module,value):
        for block in module:
            value=checkpoint(block,value,use_reentrant=False) if self.training and torch.is_grad_enabled() else block(value)
        return value

    def forward(self,image,noise_emb=None):
        enc1=self._stage(self.encoder_level1,self.patch_embed(image))
        enc2=self._stage(self.encoder_level2,self.down1_2(enc1))
        enc3=self._stage(self.encoder_level3,self.down2_3(enc2))
        latent=self.fre1(image,self._stage(self.latent,self.down3_4(enc3)))
        dec3=self._stage(self.decoder_level3,self.reduce_chan_level3(torch.cat((self.up4_3(latent),enc3),1)))
        dec3=self.fre2(image,dec3)
        dec2=self._stage(self.decoder_level2,self.reduce_chan_level2(torch.cat((self.up3_2(dec3),enc2),1)))
        dec2=self.fre3(image,dec2)
        dec1=self._stage(self.decoder_level1,torch.cat((self.up2_1(dec2),enc1),1))
        return self.output(self._stage(self.refinement,dec1))+image

    def adapter_diagnostics(self):
        stats=self.get_submodule(EXISTING).diagnostics()
        stats['fusion_progress']=self._fusion_progress.detach()
        for name in SCALES:
            module=getattr(self,name);module=module if self.fusion_arm=='control' else module.legacy
            stats.update({name+'_'+key:value for key,value in module.latest_frequency_stats.items()})
        return stats
