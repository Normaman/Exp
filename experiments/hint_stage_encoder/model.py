"""Stage-wide encoder replacement; preserve source latent/Fre/AFEM/decoder."""
import torch
from torch import nn

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.joint_band_recovery.model import tensor_digest
from .operators import ARMS, AUDITS, EncoderStage

PREFIX = 'hint_stage_encoder_'
MARKERS = ('_hint_stage_encoder_version', '_hint_stage_encoder_arm')
ENCODERS = ('encoder_level1.', 'encoder_level2.', 'encoder_level3.')


def is_encoder(name):
    return name.startswith(ENCODERS)


def is_history(name):
    return is_encoder(name) and '.attn.history_modulators.' in name


def is_new(name):
    return is_encoder(name) and (is_history(name) or '.attn.intra_' in name or name.endswith('.attn.temperature'))


class AdaIR(Source):
    def __init__(self, *args, configuration=PREFIX + 'collaborative', source_state=None, **kwargs):
        kwargs.pop('num_experts', None)
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(configuration)
        super().__init__(*args, configuration='bottleneck_afem_rfem_afem', **kwargs)
        if source_state is not None:
            nn.Module.load_state_dict(self, source_state, strict=True)
        self.arm = arm
        self.removed_source_keys = tuple(k for k in self.state_dict() if is_encoder(k))
        for i in (1, 2, 3):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 82731 + i)
                setattr(self, f'encoder_level{i}', EncoderStage(getattr(self, f'encoder_level{i}'), arm))
        self.register_buffer(MARKERS[0], torch.tensor(1))
        self.register_buffer(MARKERS[1], torch.tensor(ARMS.index(arm)))
        if source_state is not None:
            actual = {k: v for k, v in self.state_dict().items() if not is_encoder(k) and k not in MARKERS}
            expected = {k: v for k, v in source_state.items() if not is_encoder(k)}
            if actual.keys() != expected.keys() or any(not torch.equal(v.detach().cpu(), expected[k].detach().cpu())
                                                       for k, v in actual.items()):
                raise RuntimeError('Changed source tensors outside encoder stages')

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if MARKERS[0] in self._buffers and (int(state.get(prefix + MARKERS[0], -1)) != 1 or
                int(state.get(prefix + MARKERS[1], -1)) != ARMS.index(self.arm)):
            raise RuntimeError('Wrong HINT-stage native arm/version')
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def load_common_preparation(self, state):
        if int(state.get(MARKERS[1], -1)) != ARMS.index('independent'):
            raise RuntimeError('Common preparation must be independent arm')
        for name, value in state.items():
            if is_history(name) and '.readout.' in name and torch.count_nonzero(value).item():
                raise RuntimeError('Common history readouts must remain zero')
        state = dict(state)
        state[MARKERS[1]] = self._buffers[MARKERS[1]].detach().clone()
        return self.load_state_dict(state, strict=True)

    def encode(self, image):
        e1 = self.encoder_level1(self.patch_embed(image))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        return e1, e2, e3

    def forward(self, image, noise_emb=None):
        e1, e2, e3 = self.encode(image)
        latent = self._stage(self.latent, self.down3_4(e3))
        latent = self.fre1(image, self.bottleneck_enhancer(latent))
        d3 = self._stage(self.decoder_level3, self.reduce_chan_level3(torch.cat((self.up4_3(latent), e3), 1)))
        d3 = self.fre2(image, d3)
        d2 = self._stage(self.decoder_level2, self.reduce_chan_level2(torch.cat((self.up3_2(d3), e2), 1)))
        d2 = self.fre3(image, d2)
        d1 = self._stage(self.decoder_level1, torch.cat((self.up2_1(d2), e1), 1))
        return self.output(self._stage(self.refinement, d1)) + image

    def set_intervention(self, mode, levels=(1, 2, 3)):
        if mode not in AUDITS or not levels or len(set(levels)) != len(levels) or not set(levels) <= {1, 2, 3}:
            raise ValueError((mode, levels))
        for i in (1, 2, 3):
            for block in getattr(self, f'encoder_level{i}').blocks:
                block.attn.audit_mode = mode if i in levels else 'native'

    def adapter_diagnostics(self):
        values = {}
        for i in (1, 2, 3):
            blocks = getattr(self, f'encoder_level{i}').blocks
            rows = [block.attn.latest_stats for block in blocks if block.attn.latest_stats]
            if rows:
                for key in rows[0]:
                    values[f'enc{i}_{key}'] = torch.stack([r[key] for r in rows]).mean()
        return values

    def collect_diagnostics(self, enabled):
        for i in (1, 2, 3):
            for block in getattr(self, f'encoder_level{i}').blocks:
                block.attn.collect_diagnostics = enabled


def optimizer_groups(net, backbone_lr, retained_lr, new_lr, *, fitting=False, carrier_adapter_lr=5e-5):
    groups = dict(backbone=[], retained_frequency=[], carrier_adapters=[], new_encoder_collaboration=[])
    for i in (1, 2, 3):
        for block in getattr(net, f'encoder_level{i}').blocks:
            block.attn.fitting = fitting
    for name, p in net.named_parameters():
        active = not net.is_permanently_frozen_parameter(name)
        p.requires_grad_(active and ((is_encoder(name) and not is_history(name)) if fitting else True))
        if not p.requires_grad:
            continue
        key = ('new_encoder_collaboration' if is_new(name) else 'carrier_adapters' if net.is_adapter_parameter(name)
               else 'retained_frequency' if name.startswith(('fre1.', 'fre2.', 'fre3.')) else 'backbone')
        groups[key].append(p)
    rates = dict(backbone=backbone_lr, retained_frequency=retained_lr,
                 carrier_adapters=carrier_adapter_lr, new_encoder_collaboration=new_lr)
    result = [dict(name=k, params=v, lr=rates[k]) for k, v in groups.items() if v]
    ids = [id(p) for g in result for p in g['params']]
    if len(set(ids)) != len(ids) or set(ids) != {id(p) for p in net.parameters() if p.requires_grad}:
        raise RuntimeError('Optimizer coverage mismatch')
    return result


def initialization_record(net):
    return dict(arm=net.arm, total_parameters=sum(p.numel() for p in net.parameters()),
        trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        encoder_parameters=sum(p.numel() for n, p in net.named_parameters() if is_encoder(n)),
        replaced_blocks={f'encoder_level{i}': len(getattr(net, f'encoder_level{i}').blocks) for i in (1, 2, 3)},
        outside_encoder_sha256=tensor_digest({k: v for k, v in net.state_dict().items() if not is_encoder(k) and k not in MARKERS}),
        latent_replaced=False, decoder_replaced=False, fre_replaced=False, retained_bottleneck_afem=True,
        previous_source_encoder_star_blocks_replaced=True, source_output_equivalent=False,
        matched_parameter_shapes=True, paired_initial_history_readouts_zero=True,
        cache_scope='per sample, per forward, per stage; detached EMA; no module-persistent cache',
        hint_original_attention_location='latent/decoder, NOT encoder; this is an upstream adaptation')
