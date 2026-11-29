import torch
from net.model_frequency_expert_ablation import AdaIR as OfficialCarrier
from .operators import ReferenceAttention

ARMS=('control','structure','compatible','contribution')
MARKERS=('_reference_recovery_arm','_reference_recovery_version')
TARGET='decoder_level1.2.attn'
NEW_NAMES=('routing.','self_bias','rgb_strength','feature_strength','mix_progress','max_mix')


class AdaIR(OfficialCarrier):
    def __init__(self,*args,configuration='reference_recovery_contribution',**kwargs):
        arm=configuration.removeprefix('reference_recovery_')
        if arm not in ARMS:raise ValueError(arm)
        super().__init__(*args,configuration='original',**kwargs)
        self.structure_arm=arm
        self._official_keys=frozenset(self.state_dict())
        if arm!='control':
            old=self.decoder_level1[2].attn
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(torch.initial_seed()+20261027)
                layer=ReferenceAttention(old.qkv.in_channels,old.num_heads,old.qkv.bias is not None,arm)
            layer.load_state_dict(old.state_dict(),strict=False)
            self.decoder_level1[2].attn=layer
        for name,value in zip(MARKERS,(ARMS.index(arm),2)):self.register_buffer(name,torch.tensor(value))

    def is_adapter_parameter(self,name):return name.startswith(tuple(TARGET+'.'+k for k in NEW_NAMES))

    def is_permanently_frozen_parameter(self,name):
        return self.structure_arm=='structure' and name in (TARGET+'.rgb_strength',TARGET+'.feature_strength')

    def allowed_missing_from_original(self):return MARKERS+tuple(TARGET+'.'+k for k in NEW_NAMES)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if MARKERS[0] in state_dict:
            if int(state_dict[MARKERS[0]])!=ARMS.index(self.structure_arm):raise RuntimeError('Wrong reference-recovery arm')
            if int(state_dict.get(MARKERS[1],0))!=2 or set(state_dict)!=set(self.state_dict()):
                raise RuntimeError('Incomplete reference-recovery state')
        elif strict or set(state_dict)!=self._official_keys:
            raise RuntimeError('Initialization needs complete official weights with strict=False')
        return super().load_state_dict(state_dict,strict=strict,assign=assign)

    def set_reference_progress(self,progress,max_mix=None):
        if self.structure_arm!='control':self.get_submodule(TARGET).set_progress(progress,max_mix)

    def routing_parameters(self):
        return [p for n,p in self.named_parameters() if self.is_adapter_parameter(n) and p.requires_grad]

    def forward(self,image,noise_emb=None,return_relations=False,return_aux=False):
        if self.structure_arm=='control':
            restored=super().forward(image,noise_emb)
            return (restored,None) if return_relations or return_aux else restored
        layer=self.get_submodule(TARGET);layer.capture=return_aux;layer.cache=None
        try:
            enc1=self.encoder_level1(self.patch_embed(image))
            enc2=self.encoder_level2(self.down1_2(enc1))
            enc3=self.encoder_level3(self.down2_3(enc2))
            latent=self.fre1(image,self.latent(self.down3_4(enc3)))
            dec3=self.decoder_level3(self.reduce_chan_level3(torch.cat((self.up4_3(latent),enc3),1)))
            dec3=self.fre2(image,dec3)
            dec2=self.decoder_level2(self.reduce_chan_level2(torch.cat((self.up3_2(dec3),enc2),1)))
            dec2=self.fre3(image,dec2)
            value=torch.cat((self.up2_1(dec2),enc1),1)
            for index,block in enumerate(self.decoder_level1):
                if index==2:
                    value=value+block.attn(block.norm1(value),image)
                    value=value+block.ffn(block.norm2(value))
                else:value=block(value)
            restored=self.output(self.refinement(value))+image
            if return_aux:return restored,layer.cache
            # Compatibility with shared validation: no fixed clean-descriptor KL.
            return (restored,None) if return_relations else restored
        finally:layer.capture=False;layer.cache=None

    def adapter_diagnostics(self):
        if self.structure_arm=='control':return {}
        layer=self.get_submodule(TARGET)
        return dict(local_reference_progress=layer.mix_progress.detach(),
            local_effective_mix=(layer.mix_progress*layer.max_mix).detach(),
            local_self_bias=layer.self_bias.detach())
