"""AFEM carrier with one trainable write-back on the E3 decoder skip."""

import torch
from torch import nn

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.hint_stage_encoder.operators import EncoderStage
from . import ARMS, PREFIX
from .operators import MODES, Writeback


class AdaIR(Source):
    def __init__(self, *args, configuration=PREFIX + "directional", source=None,
                 candidate=None, **kwargs):
        kwargs.pop("num_experts", None)
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(configuration)
        super().__init__(*args, configuration="bottleneck_afem_rfem_afem", **kwargs)
        if source is not None:
            # Strict AFEM check before attaching any tensors or markers.
            super().load_state_dict(source, strict=True)
        self.arm = arm
        self.candidate_e3 = EncoderStage(self.encoder_level3, "independent")
        if candidate is not None:
            if (int(candidate.get("_hint_stage_encoder_version", -1)) != 1
                    or int(candidate.get("_hint_stage_encoder_arm", -1)) != 0):
                raise ValueError("Use a native HINT independent checkpoint")
            prefix = "encoder_level3."
            stage = {k.removeprefix(prefix): v for k, v in candidate.items() if k.startswith(prefix)}
            self.candidate_e3.load_state_dict(stage, strict=True)
        self.writer = Writeback(self.reduce_chan_level3.out_channels, arm)
        self.register_buffer("_e3_writeback_version", torch.tensor(1))
        self.register_buffer("_e3_writeback_arm", torch.tensor(ARMS.index(arm)))
        self.requires_grad_(False)
        self.writer.requires_grad_(True)
        self.candidate_e3.eval()

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if "_e3_writeback_version" in self._buffers:
            if (int(state.get(prefix + "_e3_writeback_version", -1)) != 1
                    or int(state.get(prefix + "_e3_writeback_arm", -1)) != ARMS.index(self.arm)):
                raise RuntimeError("Wrong E3 write-back checkpoint version or arm")
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def train(self, mode=True):
        super().train(mode)
        self.candidate_e3.eval()
        return self

    def set_intervention(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.writer.mode = mode

    def adapter_diagnostics(self):
        return self.writer.statistics

    def forward(self, image, noise_emb=None):
        with torch.no_grad():
            e1 = self._stage(self.encoder_level1, self.patch_embed(image))
            e2 = self._stage(self.encoder_level2, self.down1_2(e1))
            pre3 = self.down2_3(e2)
            e3 = self._stage(self.encoder_level3, pre3)
            latent = self._stage(self.latent, self.down3_4(e3))
            latent = self.fre1(image, self.bottleneck_enhancer(latent))
            decoder = self.up4_3(latent)
            candidate = e3 if self.writer.mode == "bypass" else self.candidate_e3(pre3)
        skip = self.writer(e3, candidate, decoder)
        d3 = self._stage(self.decoder_level3, self.reduce_chan_level3(torch.cat((decoder, skip), 1)))
        d3 = self.fre2(image, d3)
        d2 = self._stage(self.decoder_level2, self.reduce_chan_level2(torch.cat((self.up3_2(d3), e2), 1)))
        d2 = self.fre3(image, d2)
        d1 = self._stage(self.decoder_level1, torch.cat((self.up2_1(d2), e1), 1))
        return self.output(self._stage(self.refinement, d1)) + image
