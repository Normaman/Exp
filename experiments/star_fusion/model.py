import torch
from net.model_frequency_expert_ablation import AdaIR as OfficialCarrier
from .operators import ReplacementRefine

ARMS=('star','conv','original')
TARGET='fre3.frequency_refine'
MARKERS=('_star_fusion_arm','_star_fusion_version')
NEW_NAMES=('replacement.','replacement_progress')


class AdaIR(OfficialCarrier):
    def __init__(self,*args,configuration='star_fusion_star',**kwargs):
        arm=configuration.removeprefix('star_fusion_')
        if arm not in ARMS:raise ValueError(arm)
        super().__init__(*args,configuration='original',**kwargs)
        self.structure_arm=arm;self._official_keys=frozenset(self.state_dict())
        if arm!='original':
            old=self.get_submodule(TARGET)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(torch.initial_seed()+20261031)
                new=ReplacementRefine(old.proj.in_channels,arm)
            new.load_state_dict(old.state_dict(),strict=False)
            self.fre3.frequency_refine=new
        for name,value in zip(MARKERS,(ARMS.index(arm),1)):self.register_buffer(name,torch.tensor(value))

    def is_adapter_parameter(self,name):return name.startswith(TARGET+'.replacement.')

    def is_permanently_frozen_parameter(self,name):
        return self.structure_arm!='original' and name.startswith((TARGET+'.SpatialGate.',TARGET+'.ChannelGate.'))

    def allowed_missing_from_original(self):return MARKERS+tuple(TARGET+'.'+key for key in NEW_NAMES)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if MARKERS[0] in state_dict:
            if int(state_dict[MARKERS[0]])!=ARMS.index(self.structure_arm):raise RuntimeError('Wrong Star-fusion arm')
            if int(state_dict.get(MARKERS[1],0))!=1 or set(state_dict)!=set(self.state_dict()):raise RuntimeError('Incomplete Star-fusion state')
        elif strict or set(state_dict)!=self._official_keys:
            raise RuntimeError('Initialization requires complete official AdaIR weights with strict=False')
        return super().load_state_dict(state_dict,strict=strict,assign=assign)

    def set_replacement_progress(self,progress):
        if self.structure_arm!='original':self.get_submodule(TARGET).set_progress(progress)

    @property
    def replacement_complete(self):return self.structure_arm=='original' or self.get_submodule(TARGET)._progress==1.

    def forward(self,image,noise_emb=None,return_relations=False,return_aux=False):
        layer=self.get_submodule(TARGET)
        if self.structure_arm!='original':layer.capture,layer.cache=return_aux,None
        try:
            restored=super().forward(image,noise_emb)
            if return_aux:return restored,None if self.structure_arm=='original' else layer.cache
            return (restored,None) if return_relations else restored
        finally:
            if self.structure_arm!='original':layer.capture,layer.cache=False,None

    def adapter_diagnostics(self):
        progress=self.output.weight.new_tensor(1.) if self.structure_arm=='original' else self.get_submodule(TARGET).replacement_progress.detach()
        return dict(local_replacement_progress=progress)
