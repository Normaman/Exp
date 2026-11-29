"""Preserve native AdaIR+AFEM; select encoder values before ALL three joins.

The original reduce_chan_level3/2 projections and level1 concatenation stay at
their pretrained keys and use exactly the original [decoder, encoder] order.
All soft bands, TKSA, Star encoder, RFEM+AFEM, Fre modules remain unchanged.
"""
import torch
from torch import nn

from experiments.bottleneck_afem.model import AdaIR as AFEMSource
from .operators import SkipAggregation, AUDIT_MODES

ARMS = ("control", "local", "match")
DEFAULT_ARMS = ("local", "match")
PREFIX = "adair_skip_"
VERSION = 1


class AdaIR(AFEMSource):
    def __init__(self, *args, configuration=PREFIX+"match", source_state=None,
                 groups=4, descriptor_dim=8, kernel_size=3, row_chunk=16,
                 center_bias=4., compatibility_weight=.5, **kwargs):
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args, configuration="bottleneck_afem_rfem_afem", **kwargs)
        self.skip_arm = arm
        self.register_buffer("_adair_skip_arm", torch.tensor(ARMS.index(arm)))
        self.register_buffer("_adair_skip_version", torch.tensor(VERSION))
        self.skip_selectors = nn.ModuleDict()
        if arm != "control":
            channels = dict(level3=self.reduce_chan_level3.out_channels,
                            level2=self.reduce_chan_level2.out_channels,
                            level1=self.patch_embed.proj.out_channels)
            with torch.random.fork_rng(devices=[]):
                for name, dim in channels.items():
                    self.skip_selectors[name] = SkipAggregation(dim, arm, groups, descriptor_dim,
                        kernel_size, row_chunk, center_bias, compatibility_weight)
        if source_state is not None:
            self.load_afem(source_state)

    @staticmethod
    def is_skip_parameter(name):
        return name.startswith("skip_selectors.")

    @staticmethod
    def is_added_state(name):
        return name.startswith(("skip_selectors.", "_adair_skip_"))

    def is_adapter_parameter(self, name):
        return self.is_skip_parameter(name) or super().is_adapter_parameter(name)

    def load_afem(self, state):
        expected = {k for k in self.state_dict() if not self.is_added_state(k)}
        if (set(state) != expected or int(state.get("_bottleneck_afem_arm", -1)) != 0
            or int(state.get("_bottleneck_afem_version", -1)) != 1):
            raise RuntimeError("Expected complete native AdaIR RFEM+AFEM source, NOT StarIR/official/AFEM-only weights")
        result = nn.Module.load_state_dict(self, state, strict=False)
        if result.unexpected_keys or any(not self.is_added_state(k) for k in result.missing_keys):
            raise RuntimeError("Unexpected AFEM source migration mismatch")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if (int(state_dict.get("_adair_skip_arm", -1)) != ARMS.index(self.skip_arm)
            or int(state_dict.get("_adair_skip_version", -1)) != VERSION):
            raise RuntimeError("Wrong native AdaIR skip arm/version; use load_afem for initialization")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if prefix+"_adair_skip_arm" in state and (
            int(state[prefix+"_adair_skip_arm"]) != ARMS.index(self.skip_arm)
            or int(state.get(prefix+"_adair_skip_version", -1)) != VERSION):
            raise RuntimeError("Wrong recursive AdaIR skip arm/version")
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def _join(self, level, decoder, encoder):
        selected = encoder if self.skip_arm == "control" else self.skip_selectors[level](decoder, encoder)
        return torch.cat((decoder, selected), 1)

    def forward(self, image, noise_emb=None):
        e1 = self._stage(self.encoder_level1, self.patch_embed(image))
        e2 = self._stage(self.encoder_level2, self.down1_2(e1))
        e3 = self._stage(self.encoder_level3, self.down2_3(e2))
        latent = self._stage(self.latent, self.down3_4(e3))
        latent = self.bottleneck_enhancer(latent)
        latent = self.fre1(image, latent)
        d3 = self._stage(self.decoder_level3, self.reduce_chan_level3(self._join("level3", self.up4_3(latent), e3)))
        d3 = self.fre2(image, d3)
        d2 = self._stage(self.decoder_level2, self.reduce_chan_level2(self._join("level2", self.up3_2(d3), e2)))
        d2 = self.fre3(image, d2)
        d1 = self._stage(self.decoder_level1, self._join("level1", self.up2_1(d2), e1))
        return self.output(self._stage(self.refinement, d1))+image

    def set_skip_audit_mode(self, mode):
        if mode not in AUDIT_MODES or (self.skip_arm == "control" and mode != "native"):
            raise ValueError(mode)
        for m in self.skip_selectors.values():
            m.audit_mode = mode

    def set_migration_progress(self, value):
        for m in self.skip_selectors.values():
            m.set_progress(value)

    @property
    def migration_complete(self):
        return all(m._progress == 1. for m in self.skip_selectors.values())

    def skip_diagnostics(self):
        records = [m.last_diagnostics for m in self.skip_selectors.values() if m.last_diagnostics]
        result = {k: torch.stack([r[k] for r in records]).mean() for k in records[0]} if records else {}
        for level, module in self.skip_selectors.items():
            result.update({level+"_"+k:v for k,v in module.last_diagnostics.items()})
        return result

    def parameter_summary(self):
        return dict(total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
            added_skip=sum(p.numel() for n, p in self.named_parameters() if self.is_skip_parameter(n)),
            targets=list(self.skip_selectors), retained=["soft bands", "TKSA", "Star encoder", "RFEM+AFEM", "Fre1/2/3"],
            backbone="AdaIR+RFEM+AFEM, NOT StarIR", original_join_order="decoder,encoder")
