import torch
from torch import nn
from experiments.star_encoder_transfer.model import AdaIR as SelectedEncoder
from experiments.star_encoder.operators import StarBlock, FilterFeedForward

ARMS = ('baseline', 'full', 'dffn')
MARKERS = ('_e2_expansion_arm', '_e2_expansion_version')


class AdaIR(SelectedEncoder):
    def __init__(self, *args, configuration='e2_star_expansion_full', **kwargs):
        arm = configuration.removeprefix('e2_star_expansion_')
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args, configuration='star_encoder_transfer_l2_joint', **kwargs)
        self.expansion_arm = arm
        self._selected_keys = frozenset(self.state_dict())
        self.existing_targets = self.targets
        self.extension_targets = tuple(f'encoder_level2.{i}' for i in range(len(self.encoder_level2)-2))
        if arm != 'baseline':
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+142021)
                for name in self.extension_targets:
                    old = self.get_submodule(name)
                    if arm == 'full':
                        self.encoder_level2[int(name.split('.')[-1])] = StarBlock(old, 'star')
                    else:
                        dim = old.attn.qkv.in_channels
                        expansion = old.ffn.project_in.out_channels // 2 / dim
                        layer = FilterFeedForward(dim, expansion, old.ffn.project_in.bias is not None, 'star')
                        result = layer.load_state_dict(old.ffn.state_dict(), strict=False)
                        if result.missing_keys != ['filter.delta'] or result.unexpected_keys:
                            raise RuntimeError('Unexpected DFFN transfer layout')
                        old.ffn = layer
        if arm == 'full':
            self.targets = self.extension_targets + self.existing_targets
        self.extension_prefixes = tuple(n + ('.ffn.' if arm == 'dffn' else '.')
                                        for n in self.extension_targets) if arm != 'baseline' else ()
        for name, value in zip(MARKERS, (ARMS.index(arm), 1)):
            self.register_buffer(name, torch.tensor(value))

    def initialize_from_selected(self, source):
        if (set(source) != self._selected_keys or int(source.get('_star_transfer_arm', -1)) != 3
                or int(source.get('_star_transfer_version', 0)) != 1):
            raise RuntimeError('Requires the complete selected L2-joint Star encoder state')
        if self.expansion_arm == 'full':
            for name in self.extension_targets:
                self.get_submodule(name).transfer({k[len(name)+1:]:v for k,v in source.items()
                                                   if k.startswith(name+'.')})
        mapped = dict(self.state_dict())
        for key in mapped:
            replaced_attention = self.expansion_arm == 'full' and any(
                key.startswith(n+'.attn.') for n in self.extension_targets)
            if key in source and not replaced_attention:
                mapped[key] = source[key]
        return nn.Module.load_state_dict(self, mapped, strict=True)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Even strict=False must not silently migrate a wrong architecture.
        if set(state_dict) != set(self.state_dict()):
            raise RuntimeError('Native expansion state required; use initialize_from_selected for migration')
        return nn.Module.load_state_dict(self, state_dict, strict=True, assign=assign)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if (int(state.get(prefix+MARKERS[0], -1)) != ARMS.index(self.expansion_arm)
                or int(state.get(prefix+MARKERS[1], 0)) != 1):
            raise RuntimeError('Expansion arm/version mismatch')
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def is_adapter_parameter(self, name):
        return super().is_adapter_parameter(name) or (self.expansion_arm == 'dffn' and any(
            name.startswith(n+'.ffn.filter.') for n in self.extension_targets))

    def set_audit_mode(self, mode):
        super().set_audit_mode(mode)
        if self.expansion_arm == 'dffn':
            stage, _, local = mode.partition(':')
            selected = not local or stage == 'enc2'
            for name in self.extension_targets:
                self.get_submodule(name+'.ffn').audit_mode = (local or mode) if selected else 'native'
