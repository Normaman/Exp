import torch
from net.model_original import TransformerBlock
from experiments.star_encoder.model import AdaIR as FourBlockEncoder

ARMS = ('all_local', 'all_joint', 'l2_local', 'l2_joint')
MARKERS = ('_star_transfer_arm', '_star_transfer_version')


class AdaIR(FourBlockEncoder):
    def __init__(self, *args, configuration='star_encoder_transfer_l2_joint', **kwargs):
        arm = configuration.removeprefix('star_encoder_transfer_')
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args, configuration='star_encoder_star', **kwargs)
        self.transfer_arm = arm
        self.fitting_method = arm.rsplit('_',1)[1]
        self._warm_keys = frozenset(self.state_dict())
        self.all_targets = self.targets
        if arm.startswith('l2_'):
            heads = kwargs.get('heads', [1,2,4,8])
            for name in self.all_targets:
                if name.startswith('encoder_level1.'):
                    old = self.get_submodule(name)
                    dim = old.attn.dim
                    expansion = (old.ffn.project_in.out_channels//2)/dim
                    # Restored MDTA parameters are loaded from the untouched
                    # source before warm replacement weights are copied.
                    block = TransformerBlock(dim, heads[0], expansion, old.attn.to_hidden.bias is not None, 'WithBias')
                    stage,index = name.split('.')
                    getattr(self,stage)[int(index)] = block
            self.targets = tuple(n for n in self.all_targets if n.startswith('encoder_level2.'))
        for name,value in zip(MARKERS,(ARMS.index(arm),1)):
            self.register_buffer(name,torch.tensor(value))

    def initialize(self, source_state, warm_state):
        if (set(warm_state) != self._warm_keys or int(warm_state.get('_star_encoder_arm',-1)) != 2
                or int(warm_state.get('_star_encoder_version',0)) != 1):
            raise RuntimeError('Warm start requires the complete original four-block Star state')
        self.load_state_dict(source_state,strict=False)
        for name in self.targets:
            values = {k[len(name)+1:]:v for k,v in warm_state.items() if k.startswith(name+'.')}
            self.get_submodule(name).load_state_dict(values,strict=True)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = dict(state_dict)
        if MARKERS[0] in state:
            if (int(state[MARKERS[0]]) != ARMS.index(self.transfer_arm)
                    or int(state.get(MARKERS[1],0)) != 1):
                raise RuntimeError('Wrong transfer arm/version')
        elif '_star_encoder_arm' in state:
            raise RuntimeError('Use initialize(source_state, warm_state) to preserve original L1 for an L2-only model')
        return super().load_state_dict(state,strict=strict,assign=assign)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if (int(state.get(prefix+MARKERS[0],-1)) != ARMS.index(self.transfer_arm)
                or int(state.get(prefix+MARKERS[1],0)) != 1):
            raise RuntimeError('Recursive transfer arm/version mismatch')
        super()._load_from_state_dict(state,prefix,*args,**kwargs)

    def transfer_prefix(self, image):
        """Actual student chain, with activation checkpointing and no decoder."""
        e1 = self._stage(self.encoder_level1,self.patch_embed(image))
        return self._stage(self.encoder_level2,self.down1_2(e1))
