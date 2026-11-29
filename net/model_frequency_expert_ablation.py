"""Controlled A(original) / B(soft bands) / C(B + fre2 Top-2) study.

All arms load the same official checkpoint and use reconstruction L1 only.
The expert package includes its extra parameters and unsupervised task cue;
C-B does NOT isolate routing from capacity. A keeps the original integer mask,
so B-A includes correction of the empty-low-band implementation behavior.
"""

import torch
import torch.nn.functional as F
from net.model_original import AdaIR as OriginalAdaIR
from net.model_original import FreModule as OriginalFreModule
from net.model_cart import CartFreModule, TaskFeatureEncoder
from net.model_cart_expert import ExpertFreModule
from net.model_cart_expert_v2 import StableRoutedFreRefine


class AmpSafeOriginalFreModule(OriginalFreModule):
    """Original hard masks and real FFT path, with FP32 spectral operations.

    cuFFT rejects FP16 non-power-of-two sizes (e.g. 24/48/96 from 192px
    crops). Keep conv1/rate_conv under the caller's autocast like B/C, then
    promote only the FFT/IFFT path. No changes to the original source file,
    checkpoint keys, band definition or small-feature empty-mask behavior.
    """

    def fft(self, x, n=128):
        embedded = self.conv1(x)
        mask = torch.zeros(embedded.shape, device=embedded.device, dtype=torch.float32)
        height, width = embedded.shape[-2:]
        threshold = self.rate_conv(F.adaptive_avg_pool2d(embedded, 1)).sigmoid()
        for index in range(mask.shape[0]):
            half_height = (height // n * threshold[index, 0, :, :]).int()
            half_width = (width // n * threshold[index, 1, :, :]).int()
            mask[index, :, height // 2 - half_height:height // 2 + half_height,
                 width // 2 - half_width:width // 2 + half_width] = 1
        with torch.autocast(device_type=embedded.device.type, enabled=False):
            spectrum = self.shift(torch.fft.fft2(embedded.float(), norm="forward", dim=(-2, -1)))
            high = torch.fft.ifft2(self.unshift(spectrum * (1 - mask)),
                                   norm="forward", dim=(-2, -1)).abs()
            low = torch.fft.ifft2(self.unshift(spectrum * mask),
                                  norm="forward", dim=(-2, -1)).abs()
        return high, low


class AdaIR(OriginalAdaIR):
    def __init__(self, *args, configuration="original", task_dim=64, num_experts=4, **kwargs):
        if configuration not in {"original", "frequency_fixed", "frequency", "experts"}:
            raise ValueError(f"Unknown ablation arm: {configuration}")
        if num_experts != 4:
            raise ValueError("Controlled study fixes the expert count to four")
        super().__init__(*args, **kwargs)
        if not self.decoder:
            raise ValueError("Frequency/expert study requires the decoder")
        self.configuration = configuration
        self.task_classifier = None  # no label-based auxiliary loss in ANY arm
        self.task_feature = None
        self.latest_task_logits = None
        self.latest_task_feature = None
        # Infer dimensions/heads from original blocks, including tiny tests.
        for level in (1, 2, 3):
            previous = getattr(self, f"fre{level}")
            dim = previous.para1.shape[0]
            heads = previous.channel_cross_l.num_head
            if configuration == "original":
                module = AmpSafeOriginalFreModule(dim, heads, previous.channel_cross_l.q.bias is not None,
                                                 previous.conv1.in_channels)
                module.load_state_dict(previous.state_dict(), strict=True)
            else:
                module = CartFreModule(dim, heads, previous.channel_cross_l.q.bias is not None,
                                       previous.conv1.in_channels, "mask", task_dim)
            setattr(self, f"fre{level}", module)
            if configuration == "frequency_fixed":
                # Same architecture/mask initialization as B; only cutoff
                # learning is disabled, fixing both radii at0.12.
                module.band_cutoff.requires_grad_(False)
        if configuration == "experts":
            previous = self.fre2
            dim = previous.para1.shape[0]
            self.fre2 = ExpertFreModule(dim, previous.channel_cross_l.num_head,
                                        previous.channel_cross_l.q.bias is not None,
                                        previous.conv1.in_channels, task_dim, 4, 2)
            self.fre2.frequency_refine = StableRoutedFreRefine(dim, task_dim, 4, 2,
                                                             band_statistics=False)
            # With the same construction seed, B/C must also start from the
            # same NEW cutoff tensors, not just the same official parameters.
            self.fre2.band_cutoff.load_state_dict(previous.band_cutoff.state_dict())
            self.task_feature = TaskFeatureEncoder(self.fre1.para1.shape[0], task_dim)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        if self.configuration == "frequency_fixed":
            for level in (1, 2, 3):
                for suffix in ("weight", "bias"):
                    key = f"fre{level}.band_cutoff.2.{suffix}"
                    if key in state and state[key].count_nonzero().item():
                        raise RuntimeError("Fixed0.12 cutoff arm cannot load a learned cutoff head")
        prefix = "fre2.frequency_refine."
        if self.configuration == "experts":
            legacy = [key for key in state if key.startswith(tuple(
                prefix + name for name in ("SpatialGate.", "ChannelGate.", "proj.")))]
            if legacy and any(key.startswith(prefix + "experts.") for key in state):
                raise RuntimeError("Mixed single-fusion and expert checkpoint")
            for key in legacy:
                value = state.pop(key)
                for index in range(4):
                    state[f"{prefix}experts.{index}.{key[len(prefix):]}"] = value.clone()
        return super().load_state_dict(state, strict=strict, assign=assign)

    def allowed_missing_from_original(self):
        if self.configuration == "original":
            return ()
        prefixes = tuple(f"fre{level}.band_cutoff." for level in (1, 2, 3))
        return prefixes + (("task_feature.", "fre2.frequency_refine.router.")
                           if self.configuration == "experts" else ())

    def is_adapter_parameter(self, name):
        if self.configuration == "frequency_fixed" and ".band_cutoff." in name:
            return False
        return name.startswith(("task_feature.", "fre1.band_cutoff.", "fre2.band_cutoff.",
                                "fre3.band_cutoff.", "fre2.frequency_refine.router."))

    def is_permanently_frozen_parameter(self, name):
        return self.configuration == "frequency_fixed" and ".band_cutoff." in name

    def is_frequency_parameter(self, name):
        if self.configuration == "frequency_fixed" and ".band_cutoff." in name:
            return False
        return name.startswith(("fre1.", "fre2.", "fre3.")) and not any(
            f".{unused}." in name for unused in ("conv", "score_gen", "rate_conv"))

    def forward(self, image, noise_emb=None):
        del noise_emb
        enc1 = self.encoder_level1(self.patch_embed(image))
        enc2 = self.encoder_level2(self.down1_2(enc1))
        enc3 = self.encoder_level3(self.down2_3(enc2))
        latent = self.latent(self.down3_4(enc3))
        task = self.task_feature(latent) if self.task_feature is not None else None
        self.latest_task_feature = task

        def frequency(module, value):
            return module(image, value, task) if self.configuration == "experts" else module(image, value)

        latent = frequency(self.fre1, latent)
        dec3 = self.decoder_level3(self.reduce_chan_level3(torch.cat((self.up4_3(latent), enc3), dim=1)))
        dec3 = frequency(self.fre2, dec3)
        dec2 = self.decoder_level2(self.reduce_chan_level2(torch.cat((self.up3_2(dec3), enc2), dim=1)))
        dec2 = frequency(self.fre3, dec2)
        dec1 = self.decoder_level1(torch.cat((self.up2_1(dec2), enc1), dim=1))
        return self.output(self.refinement(dec1)) + image

    def set_router_temperature(self, temperature):
        if self.configuration == "experts":
            self.fre2.frequency_refine.temperature = float(temperature)

    def set_routing_progress(self, epoch, dense_epochs, noise_scale, noise_anneal_epochs):
        if self.configuration == "experts":
            fusion = self.fre2.frequency_refine
            fusion.dense_warmup = epoch < dense_epochs
            progress = min(max(epoch - dense_epochs, 0) / max(noise_anneal_epochs, 1), 1.)
            fusion.noise_scale = noise_scale * (1 - progress) if noise_anneal_epochs else 0.

    def router_balance_loss(self):
        if self.configuration == "experts":
            value = self.fre2.frequency_refine.latest_balance_loss
            if value is not None:
                return value
        return self.output.weight.new_zeros(())

    def adapter_diagnostics(self):
        result = {}
        if self.configuration != "original":
            for level in (1, 2, 3):
                result.update({f"cart_{name}_level{level}": value for name, value in
                               getattr(self, f"fre{level}").latest_frequency_stats.items()})
        if self.configuration == "experts":
            fusion = self.fre2.frequency_refine
            if fusion.latest_weights is not None:
                for index in range(4):
                    result[f"cart_expert_load_{index}"] = (fusion.latest_weights[:, index] > 0).float().mean()
                    result[f"cart_expert_weight_{index}"] = fusion.latest_weights[:, index].mean()
                result["cart_router_noise_scale"] = self.output.weight.new_tensor(fusion.noise_scale if self.training else 0.)
        return result
