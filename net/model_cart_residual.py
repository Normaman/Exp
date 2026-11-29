"""Frozen successful AdaIR carrier plus low-rank residual specialists at fre2.

Inspired by common/residual MoE and error-driven multiple-choice learning;
not a reproduction of CoRE-UIR, CART, or sMCL. Old checkpoint keys are unchanged.
The always-present carrier is the EXISTING learned Top-2 fusion, not one
averaged FreRefine expert. Only ``residual_bank`` is trained in this experiment.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from net.model_cart_expert_v2 import AdaIR as CarrierAdaIR
from net.model_original import LayerNorm


EXPERT_KINDS = ("detail", "context", "direction", "photometric")


class ResidualExpert(nn.Module):
    """Bottleneck correction, with an operator bias (not a task assignment)."""

    def __init__(self, dim, hidden, kind):
        super().__init__()
        if kind not in (*EXPERT_KINDS, "general"):
            raise ValueError(f"Unknown residual operator: {kind}")
        self.kind = kind
        self.norm = LayerNorm(2 * dim, "WithBias")
        self.down = nn.Conv2d(2 * dim, hidden, 1)
        if kind == "direction":
            self.operator = nn.Sequential(
                nn.Conv2d(hidden, hidden, (1, 7), padding=(0, 3), groups=hidden),
                nn.GELU(),
                nn.Conv2d(hidden, hidden, (7, 1), padding=(3, 0), groups=hidden),
            )
        elif kind == "photometric":
            # Per-channel scale/shift from global feature statistics, broadcast
            # over the feature map. Not histogram equalization or an RGB fit.
            self.operator = nn.Sequential(
                nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 2 * hidden),
            )
        else:
            self.operator = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.up = nn.Conv2d(hidden, dim, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, low, high):
        value = F.gelu(self.down(self.norm(torch.cat((low, high), dim=1))))
        if self.kind == "detail":
            value = value - F.avg_pool2d(value, 3, 1, 1, count_include_pad=False)
        if self.kind == "context":
            pooled = F.adaptive_avg_pool2d(value, (max(1, value.shape[-2] // 4),
                                                  max(1, value.shape[-1] // 4)))
            value = F.interpolate(self.operator(pooled), size=value.shape[-2:],
                                  mode="bilinear", align_corners=False)
        elif self.kind == "photometric":
            stats = torch.cat((value.float().mean((2, 3)),
                               value.float().var((2, 3), unbiased=False).add(1e-6).sqrt()), dim=1)
            scale, shift = self.operator(stats).chunk(2, dim=1)
            value = value * scale.tanh().to(value.dtype)[:, :, None, None]
            value = value + shift.to(value.dtype)[:, :, None, None]
        else:
            value = self.operator(value)
        return self.up(F.gelu(value))


class ResidualBank(nn.Module):
    def __init__(self, dim, task_dim, mode):
        super().__init__()
        if mode not in {"single", "uniform", "specialize", "routed"}:
            raise ValueError(f"Unsupported residual experiment: {mode}")
        self.mode = mode
        hidden = max(4, dim // 8)
        kinds = EXPERT_KINDS
        self.experts = nn.ModuleList([
            ResidualExpert(dim, hidden, kind)
            for kind in kinds
        ])
        self.router = None
        if mode in {"routed", "single"}:
            self.router = nn.Sequential(
                nn.LayerNorm(task_dim + 4 * dim),
                nn.Linear(task_dim + 4 * dim, task_dim), nn.GELU(),
                nn.Linear(task_dim, len(kinds) + 1),  # index 0 is zero correction
            )
            nn.init.zeros_(self.router[-1].weight)
            nn.init.zeros_(self.router[-1].bias)
        if mode == "single":
            # Match ALL new routed parameters, including its router. A general
            # expert has 5*dim + (3*dim+11)*hidden parameters. At dim=192,
            # task_dim=64 this gives hidden=199 and an exact 117,773 match.
            budget = sum(p.numel() for p in self.parameters())
            width = max(1, round((budget - 5 * dim) / (3 * dim + 11)))
            self.experts = nn.ModuleList([ResidualExpert(dim, width, "general")])
            self.router = None
        self.latest_weights = None
        self.scale = 0.1  # fixed, nonzero: do not also zero a trainable gate

    def logits(self, low, high, task):
        if self.router is None:
            raise RuntimeError("This control does not have a residual router")
        stats = []
        for band in (low, high):
            values = band.float()
            stats.extend((values.abs().mean((2, 3)).log1p(),
                          values.var((2, 3), unbiased=False).add(1e-6).sqrt().log1p()))
        return self.router(torch.cat((task.float(), *stats), dim=1))

    def weights(self, low, high, task):
        if self.router is None:
            weights = low.new_full((low.shape[0], len(self.experts)), 1 / len(self.experts))
        else:
            logits = self.logits(low, high, task).float()
            # Softmax over the two selected logits avoids underflow if all
            # residual experts have tiny full-softmax probabilities.
            values, indices = logits.topk(2, dim=1)
            weights = torch.zeros_like(logits).scatter(1, indices, values.softmax(dim=1))
            # A true no-correction decision, not merely a small nonzero blend:
            # if bypass ranks first, deploy the unchanged carrier exactly.
            bypass = F.one_hot(torch.zeros(logits.shape[0], device=logits.device,
                                           dtype=torch.long), logits.shape[1]).to(logits.dtype)
            weights = torch.where(logits.argmax(dim=1, keepdim=True).eq(0), bypass, weights)
        self.latest_weights = weights.detach()
        return weights

    def correction(self, low, high, weights):
        offset = 1 if weights.shape[1] == len(self.experts) + 1 else 0
        output = torch.zeros_like(low)
        for index, expert in enumerate(self.experts):
            coefficient = weights[:, index + offset]
            active = coefficient.detach().ne(0).nonzero(as_tuple=True)[0]
            if active.numel():
                response = expert(low[active], high[active])
                output = output.index_add(0, active, response.to(output.dtype)
                                          * coefficient[active].to(output.dtype)[:, None, None, None])
        return self.scale * output


@dataclass
class ResidualContext:
    image: torch.Tensor
    enc1: torch.Tensor
    enc2: torch.Tensor
    dec3: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor
    aggregate: torch.Tensor
    task: torch.Tensor


class AdaIR(CarrierAdaIR):
    def __init__(self, *args, residual_mode="routed", **kwargs):
        super().__init__(*args, **kwargs)
        dim = self.fre2.para1.shape[0]
        self.residual_bank = ResidualBank(dim, self.task_dim, residual_mode)
        self.configure_residual_trainability()

    def configure_residual_trainability(self):
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith("residual_bank."))
        # In particular, keep carrier routing deterministic even in training.
        for name, child in self.named_children():
            if name != "residual_bank":
                child.eval()

    def train(self, mode=True):
        super().train(mode)
        for name, child in self.named_children():
            if name != "residual_bank":
                child.eval()
        return self

    @staticmethod
    def is_adapter_parameter(name):
        return name.startswith("residual_bank.")

    @classmethod
    def allowed_missing_from_original(cls):
        # This experiment REQUIRES a complete V2 carrier, not official AdaIR
        # or an uninitialized router. The only allowed new keys are below.
        return ("residual_bank.",)

    @torch.no_grad()
    def encode_context(self, image):
        enc1 = self.encoder_level1(self.patch_embed(image))
        enc2 = self.encoder_level2(self.down1_2(enc1))
        enc3 = self.encoder_level3(self.down2_3(enc2))
        latent = self.latent(self.down3_4(enc3))
        task = self.task_feature(latent)
        self.latest_task_feature = task
        self.latest_task_logits = self.task_classifier(task)
        latent = self.fre1(image, latent, task)
        dec3 = self.decoder_level3(
            self.reduce_chan_level3(torch.cat((self.up4_3(latent), enc3), dim=1)))
        fre = self.fre2
        guidance = F.interpolate(image, dec3.shape[-2:], mode="bilinear", align_corners=False)
        high, low = fre.fft(guidance)
        high = fre.channel_cross_l(high, dec3)
        low = fre.channel_cross_h(low, dec3)
        aggregate = fre.frequency_refine(low, high, task)
        return ResidualContext(image, enc1, enc2, dec3, low, high, aggregate, task)

    def decode_context(self, context, correction, checkpoint_suffix=False):
        def decode(delta):
            fre = self.fre2
            feature = fre.channel_cross_agg(context.dec3, context.aggregate + delta)
            feature = feature * fre.para1 + context.dec3 * fre.para2
            dec2 = self.decoder_level2(self.reduce_chan_level2(
                torch.cat((self.up3_2(feature), context.enc2), dim=1)))
            dec2 = self.fre3(context.image, dec2, context.task)
            dec1 = self.decoder_level1(torch.cat((self.up2_1(dec2), context.enc1), dim=1))
            return self.output(self.refinement(dec1)) + context.image
        if checkpoint_suffix and correction.requires_grad:
            return checkpoint(decode, correction, use_reentrant=False)
        return decode(correction)

    def forward(self, inp_img, noise_emb=None, task_targets=None):
        del noise_emb, task_targets
        context = self.encode_context(inp_img)
        weights = self.residual_bank.weights(context.low, context.high, context.task)
        correction = self.residual_bank.correction(context.low, context.high, weights)
        return self.decode_context(context, correction, checkpoint_suffix=self.training)

    def adapter_diagnostics(self):
        weights = self.residual_bank.latest_weights
        if weights is None:
            return {}
        return {f"cart_residual_weight_{index}": weights[:, index].float().mean()
                for index in range(weights.shape[1])}

    def routing_diagnostics(self, family_targets, prefix="cart"):
        # Carrier's route diagnostics remain available in its own experiments;
        # these experiments must not report those as the NEW residual router.
        from net.model_cart import TASK_FAMILY_NAMES
        weights = self.residual_bank.latest_weights
        if weights is None:
            return {}
        result = {}
        for family, name in enumerate(TASK_FAMILY_NAMES):
            mask = family_targets == family
            count = int(mask.sum())
            if count:
                for index in range(weights.shape[1]):
                    result[f"{prefix}_residual_route_{name}_{index}"] = (weights[mask, index].mean(), count)
        return result
