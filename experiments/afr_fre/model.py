"""AdaIR common backbone, three complete AFRNet-inspired Fre replacements."""
from __future__ import annotations

import torch
from torch import nn

from net.model_original import AdaIR as OriginalAdaIR
from .operators import ARMS, AUDITS, AFRFre

MARKERS = ("_afr_fre_version", "_afr_fre_arm")
FRE_PREFIXES = tuple(f"fre{i}." for i in (1, 2, 3))


class AdaIR(OriginalAdaIR):
    def __init__(self, *args, configuration="afr_fre_full", num_experts=4, **kwargs):
        del num_experts  # Compatibility with the common factory, NOT experts.
        arm = configuration.removeprefix("afr_fre_")
        if arm not in ARMS:
            raise ValueError(configuration)
        super().__init__(*args, **kwargs)
        if not self.decoder:
            raise ValueError("This experiment requires all three Fre sites")
        self._official_keys = frozenset(self.state_dict())
        self.arm = arm
        self.discarded_official_fre_keys = ()
        self.transferred_output_scale_keys = ()
        for i in (1, 2, 3):
            channels = getattr(self, f"fre{i}").para1.numel()
            setattr(self, f"fre{i}", AFRFre(channels, arm))
        self.register_buffer(MARKERS[0], torch.tensor(1))
        self.register_buffer(MARKERS[1], torch.tensor(ARMS.index(arm)))

    def forward(self, image, noise_emb=None):
        del noise_emb
        enc1 = self.encoder_level1(self.patch_embed(image))
        enc2 = self.encoder_level2(self.down1_2(enc1))
        enc3 = self.encoder_level3(self.down2_3(enc2))
        enc4 = self.down3_4(enc3)
        latent = self.fre1(self.latent(enc4), enc4)
        dec3 = self.decoder_level3(self.reduce_chan_level3(torch.cat((self.up4_3(latent), enc3), dim=1)))
        dec3 = self.fre2(dec3, enc3)
        dec2 = self.decoder_level2(self.reduce_chan_level2(torch.cat((self.up3_2(dec3), enc2), dim=1)))
        dec2 = self.fre3(dec2, enc2)
        dec1 = self.decoder_level1(torch.cat((self.up2_1(dec2), enc1), dim=1))
        return self.output(self.refinement(dec1)) + image

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        if any(k in state for k in MARKERS):
            if (not all(k in state for k in MARKERS) or
                    any(int(state[k]) != int(getattr(self, k)) for k in MARKERS) or
                    set(state) != set(self.state_dict())):
                raise RuntimeError("AFR replacement version/arm/key mismatch")
        else:
            if strict or set(state) != self._official_keys:
                raise RuntimeError("Only a complete original AdaIR state with strict=False can initialize this model")
            transferred = {f"fre{i}.{old}": f"fre{i}.{new}" for i in (1, 2, 3)
                           for old, new in (("para2", "skip_scale"), ("para1", "change_scale"))}
            self.transferred_output_scale_keys = tuple(sorted(transferred))
            self.discarded_official_fre_keys = tuple(sorted(k for k in state
                if k.startswith(FRE_PREFIXES) and k not in transferred))
            state = {transferred.get(k, k): v for k, v in state.items()
                     if not k.startswith(FRE_PREFIXES) or k in transferred}
        return nn.Module.load_state_dict(self, state, strict=strict, assign=assign)

    def set_intervention(self, mode, levels=(1, 2, 3)):
        if mode not in AUDITS or not set(levels) <= {1, 2, 3}:
            raise ValueError((mode, levels))
        for i in (1, 2, 3):
            getattr(self, f"fre{i}").audit = mode if i in levels else "native"

    def adapter_diagnostics(self):
        return {f"fre{i}_{key}": value for i in (1, 2, 3)
                for key, value in getattr(self, f"fre{i}").latest_stats.items()}


def optimizer_groups(net, backbone_lr, new_lr):
    groups = {"pretrained_backbone": [], "afr_replacements": []}
    for name, parameter in net.named_parameters():
        parameter.requires_grad_(True)
        transferred_gain = name.endswith((".skip_scale", ".change_scale"))
        groups["afr_replacements" if name.startswith(FRE_PREFIXES) and not transferred_gain else "pretrained_backbone"].append(parameter)
    result = [dict(name=k, params=v, lr=new_lr if k == "afr_replacements" else backbone_lr)
              for k, v in groups.items()]
    allocated = [id(p) for g in result for p in g["params"]]
    if len(set(allocated)) != len(allocated) or set(allocated) != {id(p) for p in net.parameters()}:
        raise RuntimeError("Optimizer coverage mismatch")
    return result
