import torch
from torch import nn
from experiments.multiscale_tksa.model import AdaIR as Decoder16
from experiments.sparse_attention.operators import SparseChannelAttention

VERSION_KEY='_decoder_tksa20_version'
RESTORATION_STAGES=('decoder_level3','decoder_level2','decoder_level1','refinement')


class AdaIR(Decoder16):
    def __init__(self,*args,configuration='decoder_tksa20_all',**kwargs):
        if configuration!='decoder_tksa20_all':raise ValueError('This experiment requires complete Decoder+Refinement TKSA')
        super().__init__(*args,configuration='multiscale_tksa_all',**kwargs)
        added=list(self.added_targets)
        for index,block in enumerate(self.refinement):
            previous=block.attn
            with torch.random.fork_rng(devices=[]):
                attention=SparseChannelAttention(previous.qkv.in_channels,previous.num_heads,previous.qkv.bias is not None)
            attention.load_state_dict(previous.state_dict(),strict=False)
            attention.set_sparse_progress(0.)
            block.attn=attention;added.append(f'refinement.{index}.attn')
        self.added_targets=tuple(added)
        self.register_buffer(VERSION_KEY,torch.tensor(1))

    def allowed_missing_from_original(self):return super().allowed_missing_from_original()+(VERSION_KEY,)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if '_multiscale_tksa_arm' in state_dict and int(state_dict.get(VERSION_KEY,0))!=1:
            raise RuntimeError('A16-layer checkpoint cannot initialize/resume the20-layer experiment')
        if VERSION_KEY in state_dict and int(state_dict[VERSION_KEY])!=1:raise RuntimeError('Wrong20-layer model version')
        return super().load_state_dict(state_dict,strict=strict,assign=assign)

    def _load_from_state_dict(self,state_dict,prefix,*args,**kwargs):
        if prefix+'_multiscale_tksa_arm' in state_dict and int(state_dict.get(prefix+VERSION_KEY,0))!=1:
            raise RuntimeError('Recursive load requires a complete20-layer checkpoint')
        super()._load_from_state_dict(state_dict,prefix,*args,**kwargs)
