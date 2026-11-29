import torch
from torch import nn

from experiments.cross_scale_encoder.model import AdaIR as CrossCarrier, MARKERS as CROSS_MARKERS, ARMS as CROSS_ARMS
from .operators import DetailContextEncoder

ARMS=('star','match','conv','control')
MARKERS=('_highres_star_arm','_highres_star_version')
NEW_PREFIXES=('context_encoder.detail_encoder.','context_encoder.stages.0.detail_project.','full_resolution_fusion.')


class AdaIR(CrossCarrier):
    def __init__(self,*args,configuration='highres_star_star',**kwargs):
        arm=configuration.removeprefix('highres_star_')
        if arm not in ARMS:raise ValueError(arm)
        super().__init__(*args,configuration='cross_scale_encoder_cross',**kwargs)
        self._cross_keys=frozenset(self.state_dict());self.structure_arm=arm
        if arm!='control':
            with torch.random.fork_rng(devices=[]):
                # Only seed CPU construction; torch.manual_seed also resets CUDA RNG.
                torch.random.default_generator.manual_seed(torch.initial_seed()+20261102)
                self.context_encoder=DetailContextEncoder(self.context_encoder,self.patch_embed.proj.in_channels,arm)
                width=self.context_encoder.stages[0].project.out_channels
                self.full_resolution_fusion=nn.Conv2d(width,self.patch_embed.proj.out_channels,1,bias=False)
                nn.init.zeros_(self.full_resolution_fusion.weight)
        for name,value in zip(MARKERS,(ARMS.index(arm),1)):self.register_buffer(name,torch.tensor(value))

    def is_adapter_parameter(self,name):return name.startswith(NEW_PREFIXES)

    def allowed_missing_from_original(self):return MARKERS+NEW_PREFIXES

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if MARKERS[0] in state_dict:
            if (int(state_dict[MARKERS[0]])!=ARMS.index(self.structure_arm)
                    or int(state_dict.get(MARKERS[1],0))!=1 or set(state_dict)!=set(self.state_dict())):
                raise RuntimeError('Wrong or incomplete high-resolution encoder snapshot')
        elif strict or set(state_dict)!=self._cross_keys:
            raise RuntimeError('Initialization requires complete trained cross-scale weights, strict=False')
        if int(state_dict.get(CROSS_MARKERS[0],-1))!=CROSS_ARMS.index('cross') or int(state_dict.get(CROSS_MARKERS[1],0))!=1:
            raise RuntimeError('The carrier must be the native-grid cross arm')
        return nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)

    def forward(self,image,noise_emb=None,return_relations=False,return_aux=False):
        if self.structure_arm=='control':return super().forward(image,noise_emb,return_relations=return_relations,return_aux=return_aux)
        if image.shape[-2]%8 or image.shape[-1]%8:raise ValueError('AdaIR input must be divisible by8')
        detail=self.context_encoder.detail_encoder
        detail.capture,detail.cache=return_aux,None
        for layer in self.encoder_fusion:layer.capture,layer.cache=return_aux,None
        try:
            # Exactly two encoders. B now has a full-resolution first stage.
            full,context=self.context_encoder(image)
            enc1=self._stage(self.encoder_level1,self.patch_embed(image))
            correction=(torch.zeros_like(enc1) if self.context_encoder.audit_mode in ('bypass','no_fine_fusion')
                        else self.full_resolution_fusion(full))
            base=enc1;enc1=enc1+correction
            enc2=self._stage(self.encoder_level2,self.down1_2(enc1))
            enc2=self.encoder_fusion[0](enc2,context[0],context[1])
            enc3=self._stage(self.encoder_level3,self.down2_3(enc2))
            enc3=self.encoder_fusion[1](enc3,context[1],context[2])
            latent=self.fre1(image,self._stage(self.latent,self.down3_4(enc3)))
            dec3=self._stage(self.decoder_level3,self.reduce_chan_level3(torch.cat((self.up4_3(latent),enc3),1)))
            dec3=self.fre2(image,dec3)
            dec2=self._stage(self.decoder_level2,self.reduce_chan_level2(torch.cat((self.up3_2(dec3),enc2),1)))
            dec2=self.fre3(image,dec2)
            dec1=self._stage(self.decoder_level1,torch.cat((self.up2_1(dec2),enc1),1))
            restored=self.output(self._stage(self.refinement,dec1))+image
            if return_aux:
                rms=lambda x:x.detach().float().square().mean().sqrt()
                stats={f'scale{i+2}_{key}':value for i,layer in enumerate(self.encoder_fusion)
                       for key,value in (layer.cache or {}).items()}
                stats.update({'highres_'+k:v for k,v in (detail.cache or {}).items()})
                stats.update(highres_correction_rms=rms(correction),highres_relative_change=rms(correction)/rms(base).clamp_min(1e-8))
                return restored,stats
            return (restored,None) if return_relations else restored
        finally:
            detail.capture,detail.cache=False,None
            if self.structure_arm=='match':detail.references.capture=False;detail.references.entropy=None
            for layer in self.encoder_fusion:layer.capture,layer.cache=False,None

    def adapter_diagnostics(self):
        result=super().adapter_diagnostics()
        if self.structure_arm!='control':
            result['local_full_resolution_fusion_norm']=self.full_resolution_fusion.weight.detach().float().norm()
            result['local_detail_down_projection_norm']=self.context_encoder.stages[0].detail_project.weight.detach().float().norm()
        return result
