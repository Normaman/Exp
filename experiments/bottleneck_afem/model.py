import torch
from torch import nn
from experiments.star_encoder_transfer.model import AdaIR as Source
from .operators import BottleneckEnhancement

ARMS=('rfem_afem','afem')
PREFIX='bottleneck_afem_'
VERSION=1


class AdaIR(Source):
    def __init__(self,*args,configuration=PREFIX+'rfem_afem',source_state=None,**kwargs):
        arm=configuration.removeprefix(PREFIX)
        if arm not in ARMS:raise ValueError('Choose RFEM+AFEM or AFEM-only; no original continuation arm')
        super().__init__(*args,configuration='star_encoder_transfer_l2_joint',**kwargs)
        if source_state is not None:super().load_state_dict(source_state,strict=True)
        self.bottleneck_arm=arm
        self.bottleneck_enhancer=BottleneckEnhancement(self.fre1.para1.shape[0],use_rfem=arm=='rfem_afem')
        self.register_buffer('_bottleneck_afem_version',torch.tensor(VERSION))
        self.register_buffer('_bottleneck_afem_arm',torch.tensor(ARMS.index(arm)))
        for name,p in self.named_parameters():p.requires_grad_(not self.is_permanently_frozen_parameter(name))

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if (int(state_dict.get('_bottleneck_afem_version',-1))!=VERSION or
            int(state_dict.get('_bottleneck_afem_arm',-1))!=ARMS.index(self.bottleneck_arm)):
            raise RuntimeError('Native bottleneck-AFEM weights required; use source_state= for initialization')
        return nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)

    def _load_from_state_dict(self,state,prefix,*args,**kwargs):
        if '_bottleneck_afem_version' in self._buffers and (
            int(state.get(prefix+'_bottleneck_afem_version',-1))!=VERSION or
            int(state.get(prefix+'_bottleneck_afem_arm',-1))!=ARMS.index(self.bottleneck_arm)):
            raise RuntimeError('Wrong bottleneck-AFEM arm/version')
        super()._load_from_state_dict(state,prefix,*args,**kwargs)

    def is_adapter_parameter(self,name):
        return name.startswith('bottleneck_enhancer.') or super().is_adapter_parameter(name)

    def set_bottleneck_audit_mode(self,mode):self.bottleneck_enhancer.set_audit_mode(mode)

    def forward(self,image,noise_emb=None):
        e1=self._stage(self.encoder_level1,self.patch_embed(image))
        e2=self._stage(self.encoder_level2,self.down1_2(e1))
        e3=self._stage(self.encoder_level3,self.down2_3(e2))
        latent=self._stage(self.latent,self.down3_4(e3))
        latent=self.bottleneck_enhancer(latent)
        # ALL three original Fre modules and their original RGB inputs remain.
        latent=self.fre1(image,latent)
        d3=self._stage(self.decoder_level3,self.reduce_chan_level3(torch.cat((self.up4_3(latent),e3),1)))
        d3=self.fre2(image,d3)
        d2=self._stage(self.decoder_level2,self.reduce_chan_level2(torch.cat((self.up3_2(d3),e2),1)))
        d2=self.fre3(image,d2)
        d1=self._stage(self.decoder_level1,torch.cat((self.up2_1(d2),e1),1))
        return self.output(self._stage(self.refinement,d1))+image

    def parameter_summary(self):
        return dict(total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
            higher_lr=sum(p.numel() for n,p in self.named_parameters() if p.requires_grad and self.is_adapter_parameter(n)),
            added=sum(p.numel() for p in self.bottleneck_enhancer.parameters()),
            insertion='after original latent, before original fre1',retained_fre=['fre1','fre2','fre3'],
            latent_blocks=len(self.latent),rfem_depth=2 if self.bottleneck_arm=='rfem_afem' else 0,
            afem_kernel_size=7,afem_groups=2,no_fre3_replacement=True)
