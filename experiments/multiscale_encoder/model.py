import torch
from torch import nn

from net.model_frequency_expert_ablation import AdaIR as OfficialCarrier
from .operators import ContextEncoder, ScaleFusion

ARMS = ('original', 'conv', 'conditioned')
MARKERS = ('_multiscale_encoder_arm', '_multiscale_encoder_version')
NEW_PREFIXES = ('context_encoder.', 'encoder_fusion.')


class AdaIR(OfficialCarrier):
    def __init__(self, *args, configuration='multiscale_encoder_conditioned', **kwargs):
        arm = configuration.removeprefix('multiscale_encoder_')
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args, configuration='original', **kwargs)
        self.structure_arm = arm
        self._official_keys = frozenset(self.state_dict())
        if arm != 'original':
            dim = self.patch_embed.proj.out_channels
            width = max(4, dim//2)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(torch.initial_seed()+20261101)
                # Construct the identical context encoder first in both arms.
                self.context_encoder = ContextEncoder(self.patch_embed.proj.in_channels, width)
                self.encoder_fusion = nn.ModuleList([
                    ScaleFusion(2*dim, width, 2*width, arm),
                    ScaleFusion(4*dim, 2*width, 4*width, arm)])
        for name, value in zip(MARKERS, (ARMS.index(arm), 1)):
            self.register_buffer(name, torch.tensor(value))

    def is_adapter_parameter(self, name):
        return name.startswith(NEW_PREFIXES)

    def allowed_missing_from_original(self):
        return MARKERS+NEW_PREFIXES

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if MARKERS[0] in state_dict:
            if (int(state_dict[MARKERS[0]]) != ARMS.index(self.structure_arm)
                    or int(state_dict.get(MARKERS[1], 0)) != 1
                    or set(state_dict) != set(self.state_dict())):
                raise RuntimeError('Wrong or incomplete multiscale encoder snapshot')
        elif strict or set(state_dict) != self._official_keys:
            raise RuntimeError('Initialization requires complete official AdaIR weights with strict=False')
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, image, noise_emb=None, return_relations=False, return_aux=False):
        if image.shape[-2]%8 or image.shape[-1]%8:
            raise ValueError('AdaIR requires spatial dimensions divisible by8; evaluator handles padding')
        layers = self.encoder_fusion if self.structure_arm != 'original' else []
        for layer in layers:
            layer.capture, layer.cache = return_aux, None
        try:
            enc1 = self.encoder_level1(self.patch_embed(image))
            context = self.context_encoder(image) if layers else None
            enc2 = self.encoder_level2(self.down1_2(enc1))
            if layers:
                enc2 = layers[0](enc2, context[0], context[1])
            enc3 = self.encoder_level3(self.down2_3(enc2))
            if layers:
                enc3 = layers[1](enc3, context[1], context[2])
            latent = self.fre1(image, self.latent(self.down3_4(enc3)))
            dec3 = self.decoder_level3(self.reduce_chan_level3(torch.cat((self.up4_3(latent), enc3), 1)))
            dec3 = self.fre2(image, dec3)
            dec2 = self.decoder_level2(self.reduce_chan_level2(torch.cat((self.up3_2(dec3), enc2), 1)))
            dec2 = self.fre3(image, dec2)
            dec1 = self.decoder_level1(torch.cat((self.up2_1(dec2), enc1), 1))
            restored = self.output(self.refinement(dec1))+image
            if return_aux:
                return restored, {f'scale{i+2}_{key}': value for i, layer in enumerate(layers)
                                  for key, value in (layer.cache or {}).items()}
            return (restored, None) if return_relations else restored
        finally:
            for layer in layers:
                layer.capture, layer.cache = False, None

    def adapter_diagnostics(self):
        if self.structure_arm == 'original':
            return {}
        return {f'local_fusion_output_norm_scale{i+2}': layer.output.weight.detach().float().norm()
                for i, layer in enumerate(self.encoder_fusion)}
