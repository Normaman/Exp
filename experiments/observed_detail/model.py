"""Retain all native AFEM paths; reconstruct final image detail explicitly.

This is an ADDED image-detail reconstruction head, not a Fre/skip replacement
and not a third encoder. The original final RGB residual already exists.
"""
import torch
from torch import nn
from experiments.bottleneck_afem.model import AdaIR as Source
from .operators import DetailReconstruction, AUDITS

ARMS = ('local', 'anchored')
PREFIX, VERSION = 'observed_detail_', 1


class AdaIR(Source):
    def __init__(self, *args, configuration=PREFIX+'anchored', source_state=None, width=32, **kwargs):
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS: raise ValueError('Choose local/anchored')
        super().__init__(*args, configuration='bottleneck_afem_rfem_afem', **kwargs)
        self.detail_arm = arm
        dim = self.patch_embed.proj.out_channels
        # Same random new weights for the two arms; do not change caller RNG.
        with torch.random.fork_rng(devices=[]):
            self.detail_reconstruction = DetailReconstruction(dim, 2*dim, arm, width)
        self.register_buffer('_observed_detail_version', torch.tensor(VERSION))
        self.register_buffer('_observed_detail_arm', torch.tensor(ARMS.index(arm)))
        if source_state is not None: self.load_source(source_state)

    @staticmethod
    def is_detail_parameter(name): return name.startswith('detail_reconstruction.')

    @staticmethod
    def is_added_state(name): return name.startswith(('detail_reconstruction.', '_observed_detail_'))

    def is_adapter_parameter(self, name):
        return self.is_detail_parameter(name) or super().is_adapter_parameter(name)

    def load_source(self, state):
        expected = {k for k in self.state_dict() if not self.is_added_state(k)}
        if set(state) != expected or int(state.get('_bottleneck_afem_arm', -1)) != 0:
            raise RuntimeError('Need complete native RFEM+AFEM source, not a partial or different model')
        merged = dict(self.state_dict())
        merged.update(state)
        nn.Module.load_state_dict(self, merged, strict=True)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if (int(state_dict.get('_observed_detail_version', -1)) != VERSION or
                int(state_dict.get('_observed_detail_arm', -1)) != ARMS.index(self.detail_arm)):
            raise RuntimeError('Wrong native detail arm/version; use load_source for AFEM initialization')
        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if '_observed_detail_arm' in self._buffers and (
                int(state.get(prefix+'_observed_detail_version', -1)) != VERSION or
                int(state.get(prefix+'_observed_detail_arm', -1)) != ARMS.index(self.detail_arm)):
            raise RuntimeError('Recursive detail arm/version mismatch')
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def set_detail_audit(self, mode):
        if mode not in AUDITS: raise ValueError(mode)
        self.detail_reconstruction.audit_mode = mode

    @property
    def migration_complete(self):
        return True  # Eligibility flag for shared validation bookkeeping only.

    def forward(self, image, noise_emb=None):
        e1 = self._stage(self.encoder_level1, self.patch_embed(image))
        e2 = self._stage(self.encoder_level2, self.down1_2(e1))
        e3 = self._stage(self.encoder_level3, self.down2_3(e2))
        latent = self.fre1(image, self.bottleneck_enhancer(self._stage(self.latent, self.down3_4(e3))))
        d3 = self._stage(self.decoder_level3, self.reduce_chan_level3(torch.cat((self.up4_3(latent), e3), 1)))
        d3 = self.fre2(image, d3)
        d2 = self._stage(self.decoder_level2, self.reduce_chan_level2(torch.cat((self.up3_2(d3), e2), 1)))
        d2 = self.fre3(image, d2)
        d1 = self._stage(self.decoder_level1, torch.cat((self.up2_1(d2), e1), 1))
        final = self._stage(self.refinement, d1)
        current = self.output(final)+image
        return self.detail_reconstruction(image, current, e1, final)

    def parameter_summary(self):
        return dict(total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
            added=sum(p.numel() for n, p in self.named_parameters() if self.is_detail_parameter(n)),
            arm=self.detail_arm, retained='All AFEM26 encoder/decoder/Fre/skip/soft-band/TKSA parameters and paths',
            added_path='Observed RGB detail + current restored detail + full-resolution encoder/refinement context',
            identity_initialization=True, signed_transfer_not_confidence=True, no_GT_or_task_at_inference=True)
