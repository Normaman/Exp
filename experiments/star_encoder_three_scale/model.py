import torch
from experiments.star_encoder.model import AdaIR as TwoScale
from experiments.star_encoder.operators import StarBlock

VERSION_KEY = '_star_three_scale_version'


class AdaIR(TwoScale):
    def __init__(self, *args, configuration='star_encoder_three_scale_star', **kwargs):
        if configuration != 'star_encoder_three_scale_star':
            raise ValueError(configuration)
        super().__init__(*args, configuration='star_encoder_star', **kwargs)
        extra = tuple(f'encoder_level3.{i}' for i in range(max(0,len(self.encoder_level3)-2),len(self.encoder_level3)))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed()+93132)
            for name in extra:
                stage, index = name.split('.')
                getattr(self,stage)[int(index)] = StarBlock(self.get_submodule(name),'star')
        self.targets = self.targets+extra
        self.register_buffer(VERSION_KEY,torch.tensor(1))

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if int(state.get(prefix+VERSION_KEY,0)) != 1:
            raise RuntimeError('Three-scale model version missing or changed')
        super()._load_from_state_dict(state,prefix,*args,**kwargs)

    def set_audit_mode(self, mode):
        stage = None
        if ':' in mode:
            stage,mode = mode.split(':',1)
            if stage not in ('enc1','enc2','enc3'):
                raise ValueError(stage)
        if mode not in ('native','identity_star_filter','identity_ffn_filter','identity_filters','no_channel_modulation'):
            raise ValueError(mode)
        for name in self.targets:
            selected = stage is None or name.startswith('encoder_level'+stage[-1]+'.')
            self.get_submodule(name).audit_mode = mode if selected else 'native'

    def preparation_prefix(self, image):
        e1 = self._stage(self.encoder_level1,self.patch_embed(image))
        e2 = self._stage(self.encoder_level2,self.down1_2(e1))
        return self._stage(self.encoder_level3,self.down2_3(e2))
