import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from experiments.soft_tksa.model import AdaIR as SoftTKSA, MARKERS as SOURCE_MARKERS
from experiments.sparse_attention.operators import SparseChannelAttention

ARMS=('all','single')
MARKERS=('_multiscale_tksa_arm','_multiscale_tksa_version')
EXISTING='decoder_level1.2.attn'


class AdaIR(SoftTKSA):
    def __init__(self,*args,configuration='multiscale_tksa_all',**kwargs):
        arm=configuration.removeprefix('multiscale_tksa_')
        if arm not in ARMS:raise ValueError(arm)
        super().__init__(*args,configuration='soft_tksa_soft',**kwargs)
        self._donor_keys=frozenset(self.state_dict());self.scale_arm=arm
        added=[]
        for stage in ('decoder_level3','decoder_level2','decoder_level1'):
            for index,block in enumerate(getattr(self,stage)):
                name=f'{stage}.{index}.attn'
                if arm=='single' or name==EXISTING:continue
                previous=block.attn
                with torch.random.fork_rng(devices=[]):
                    attention=SparseChannelAttention(previous.qkv.in_channels,previous.num_heads,previous.qkv.bias is not None)
                attention.load_state_dict(previous.state_dict(),strict=False)
                attention.set_sparse_progress(0.)
                block.attn=attention;added.append(name)
        self.added_targets=tuple(added)
        self.register_buffer(MARKERS[0],torch.tensor(ARMS.index(arm)))
        self.register_buffer(MARKERS[1],torch.tensor(1))
        self.register_buffer('_multiscale_progress',torch.tensor(0. if added else 1.))

    def allowed_missing_from_original(self):
        return MARKERS+('_multiscale_progress',)+tuple(
            name+suffix for name in self.added_targets for suffix in ('.mixture_logits','.sparse_progress'))

    def is_adapter_parameter(self,name):
        return '.band_cutoff.' in name or name.endswith('.attn.mixture_logits')

    def set_multiscale_progress(self,value):
        if not math.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid sparse progress')
        for name in self.added_targets:self.get_submodule(name).set_sparse_progress(value)
        self._multiscale_progress.fill_(value if self.added_targets else 1.)
        self.get_submodule(EXISTING).set_sparse_progress(1.)

    @property
    def fully_sparse(self):
        return all(self.get_submodule(name)._progress==1. for name in self.added_targets)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        state=dict(state_dict)
        if MARKERS[0] in state:
            if (set(state)!=set(self.state_dict()) or int(state[MARKERS[0]])!=ARMS.index(self.scale_arm)
                    or int(state.get(MARKERS[1],0))!=1):raise RuntimeError('Wrong/incomplete multiscale TKSA checkpoint')
            progress=float(state['_multiscale_progress'])
            if not math.isfinite(progress) or not 0<=progress<=1:raise RuntimeError('Invalid serialized progress')
            if any(abs(float(state[n+'.sparse_progress'])-progress)>1e-6 for n in self.added_targets):
                raise RuntimeError('Layer sparse progress disagrees')
        else:
            if strict or set(state)!=self._donor_keys:raise RuntimeError('Initialization needs the complete trained soft-TKSA donor')
            progress=0.
        if (int(state.get(SOURCE_MARKERS[0],-1))!=0 or int(state.get(SOURCE_MARKERS[1],0))!=1
                or float(state.get(EXISTING+'.sparse_progress',0.))!=1.):
            raise RuntimeError('Donor must retain soft bands and fully enabled existing TKSA')
        result=nn.Module.load_state_dict(self,state,strict=strict,assign=assign)
        self.set_multiscale_progress(progress)
        return result

    def _stage(self,module,value):
        for block in module:
            value=(checkpoint(block,value,use_reentrant=False)
                   if self.training and torch.is_grad_enabled() else block(value))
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
        result=super().adapter_diagnostics()
        result['multiscale_progress']=self._multiscale_progress.detach()
        for name in self.added_targets:
            for key,value in self.get_submodule(name).diagnostics().items():
                result[name.replace('.','_')+'_'+key]=value
        return result
