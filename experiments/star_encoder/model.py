import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from experiments.soft_tksa.model import AdaIR as SoftTKSA
from .operators import StarBlock

ARMS = ('control', 'spatial', 'star')
MARKERS = ('_star_encoder_arm', '_star_encoder_version')


class AdaIR(SoftTKSA):
    def __init__(self, *args, configuration='star_encoder_star', **kwargs):
        arm = configuration.removeprefix('star_encoder_')
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args, configuration='soft_tksa_soft', **kwargs)
        self.encoder_arm = arm
        self._source_keys = frozenset(self.state_dict())
        self.targets = tuple(f'{stage}.{index}' for stage in ('encoder_level1', 'encoder_level2')
                             for index in range(max(0, len(getattr(self, stage))-2), len(getattr(self, stage))))
        if arm != 'control':
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+93131)
                for name in self.targets:
                    stage, index = name.split('.')
                    getattr(self, stage)[int(index)] = StarBlock(self.get_submodule(name), arm)
        for name, value in zip(MARKERS, (ARMS.index(arm), 1)):
            self.register_buffer(name, torch.tensor(value))
        for name, parameter in self.named_parameters():
            if self.is_permanently_frozen_parameter(name):
                parameter.requires_grad_(False)

    def is_permanently_frozen_parameter(self, name):
        # Inherited checkpoint compatibility tensors unused by soft-mask FFT.
        return name.startswith(('fre1.','fre2.','fre3.')) and any(
            '.'+unused+'.' in name for unused in ('conv','score_gen','rate_conv'))

    def allowed_missing_from_original(self):
        return MARKERS

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = dict(state_dict)
        if MARKERS[0] in state:
            if (int(state[MARKERS[0]]) != ARMS.index(self.encoder_arm)
                    or int(state.get(MARKERS[1], 0)) != 1 or set(state) != set(self.state_dict())):
                raise RuntimeError('Wrong/incomplete native Star encoder checkpoint')
        else:
            if strict or set(state) != self._source_keys:
                raise RuntimeError('Complete trained soft-TKSA source required; no dual/cross carrier')
            if self.encoder_arm != 'control':
                for name in self.targets:
                    self.get_submodule(name).transfer({k[len(name)+1:]: v for k, v in state.items() if k.startswith(name+'.')})
            mapped = dict(self.state_dict())
            for key in mapped:
                if key in state and not (self.encoder_arm != 'control' and any(key.startswith(n+'.attn.') for n in self.targets)):
                    mapped[key] = state[key]
            state = mapped
        self._check_parent_markers(state, '')
        return nn.Module.load_state_dict(self, state, strict=True, assign=assign)

    def _check_parent_markers(self, state, prefix):
        if (int(state.get(prefix+'_soft_tksa_arm', -1)) != 0
                or int(state.get(prefix+'_soft_tksa_version', 0)) != 1
                or float(state.get(prefix+'decoder_level1.2.attn.sparse_progress', -1)) != 1.):
            raise RuntimeError('Trained soft bands and single TKSA must remain enabled')

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if (int(state.get(prefix+MARKERS[0], -1)) != ARMS.index(self.encoder_arm)
                or int(state.get(prefix+MARKERS[1], 0)) != 1):
            raise RuntimeError('Recursive Star encoder checkpoint mismatch')
        self._check_parent_markers(state, prefix)
        nn.Module._load_from_state_dict(self, state, prefix, *args, **kwargs)

    def is_adapter_parameter(self, name):
        if super().is_adapter_parameter(name):
            return True
        additions = ('.attn.filter.', '.attn.norm.', '.attn.spatial.', '.attn.plain_channel.', '.ffn.filter.')
        return self.encoder_arm != 'control' and any(name.startswith(t+a) for t in self.targets for a in additions)

    def set_audit_mode(self, mode):
        stage = None
        if ':' in mode:
            stage, mode = mode.split(':', 1)
            if stage not in ('enc1', 'enc2'):
                raise ValueError(stage)
        if mode not in ('native', 'identity_star_filter', 'identity_ffn_filter', 'identity_filters', 'no_channel_modulation'):
            raise ValueError(mode)
        if self.encoder_arm != 'control':
            for name in self.targets:
                selected = stage is None or name.startswith('encoder_level'+stage[-1]+'.')
                self.get_submodule(name).audit_mode = mode if selected else 'native'

    def _stage(self, layers, value):
        for block in layers:
            value = checkpoint(block, value, use_reentrant=False) if self.training and torch.is_grad_enabled() else block(value)
        return value

    def forward(self, image, noise_emb=None):
        e1 = self._stage(self.encoder_level1, self.patch_embed(image))
        e2 = self._stage(self.encoder_level2, self.down1_2(e1))
        e3 = self._stage(self.encoder_level3, self.down2_3(e2))
        latent = self.fre1(image, self._stage(self.latent, self.down3_4(e3)))
        d3 = self._stage(self.decoder_level3, self.reduce_chan_level3(torch.cat((self.up4_3(latent), e3), 1)))
        d3 = self.fre2(image, d3)
        d2 = self._stage(self.decoder_level2, self.reduce_chan_level2(torch.cat((self.up3_2(d3), e2), 1)))
        d2 = self.fre3(image, d2)
        d1 = self._stage(self.decoder_level1, torch.cat((self.up2_1(d2), e1), 1))
        return self.output(self._stage(self.refinement, d1)) + image
