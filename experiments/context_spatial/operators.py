"""Weight-compatible MDTA with overlapping local spatial relations.

The signed coefficient tanh(gamma) is zero initially, not a probability or a
reliability estimate. Only gamma receives a new-path gradient on the first
backward; the other new parameters become active after gamma moves. Their
projections must NOT also be initialized to zero.

local/context have identical parameters and arithmetic: local constructs its
condition from pooled current features, context uses the half-resolution fre3
output. This isolates the information source, not merely extra capacity.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from einops import rearrange

from net.model_original import Attention


class ContextSpatialAttention(Attention):
    def __init__(self, dim, num_heads, bias, mode, window=8, halo=2,
                 spatial_heads=4, condition_dim=16, window_batch=128,
                 checkpoint_windows=True):
        super().__init__(dim, num_heads, bias)
        if mode not in {"scale", "local", "context"}:
            raise ValueError(f"Unknown attention mode: {mode}")
        if (dim % spatial_heads or condition_dim % spatial_heads or
                min(window, spatial_heads, condition_dim, window_batch) < 1 or halo < 0):
            raise ValueError("Invalid spatial attention dimensions")
        self.mode, self.window, self.halo = mode, window, halo
        self.spatial_heads, self.window_batch = spatial_heads, window_batch
        self.checkpoint_windows = checkpoint_windows
        self.gamma = nn.Parameter(torch.zeros(()))
        if mode != "scale":
            self.condition_qk = nn.Conv2d(dim, 2 * condition_dim, 1, bias=False)
            self.context_strength = nn.Parameter(torch.tensor(math.log(math.expm1(.1))))
            self.spatial_log_temperature = nn.Parameter(torch.tensor(math.log(4.)))
            relative_size = 2 * (window + halo) - 1
            self.relative_bias = nn.Parameter(torch.zeros(spatial_heads, relative_size**2))
            qy, qx = torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")
            ky, kx = torch.meshgrid(torch.arange(-halo, window + halo),
                                    torch.arange(-halo, window + halo), indexing="ij")
            dy = qy.flatten()[:, None] - ky.flatten()[None, :] + window + halo - 1
            dx = qx.flatten()[:, None] - kx.flatten()[None, :] + window + halo - 1
            self.register_buffer("relative_index", dy * relative_size + dx, persistent=False)

    @staticmethod
    def normalize_condition(x):
        # Same non-affine channel normalization in the capacity-matched arms.
        dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            value = x.float().permute(0, 2, 3, 1)
            value = F.layer_norm(value, (x.shape[1],), eps=1e-5)
        return value.permute(0, 3, 1, 2).to(dtype)

    def _views(self, x, key=False):
        """Return strided views, NEVER a full-image materialized unfold."""
        h, w = x.shape[-2:]
        pad_h, pad_w = (-h) % self.window, (-w) % self.window
        halo = self.halo if key else 0
        padded = F.pad(x, (halo, halo + pad_w, halo, halo + pad_h))
        size = self.window + 2 * halo
        return padded.unfold(2, size, self.window).unfold(3, size, self.window)

    def _tokens(self, view, batches, rows, cols):
        # Only this chunk's windows are materialized by advanced indexing.
        pixels = view[batches, :, rows, cols]
        return rearrange(pixels, "n (heads d) h w -> n heads (h w) d", heads=self.spatial_heads)

    def _attend(self, q, k, v, cq, ck, valid):
        # Explicit FP32 logits avoid FP16 overflow. Checkpointing prevents all
        # window logits being retained for backward on high-resolution images.
        dtype = v.dtype
        with torch.autocast(device_type=q.device.type, enabled=False):
            # MDTA's inherited Q/K have been trained with spatial-axis
            # normalization, so their magnitudes are not calibrated for
            # spatial matching. Normalize along channels and learn a separate
            # temperature; the original channel relation is unchanged.
            qn, kn = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
            cqn, ckn = F.normalize(cq.float(), dim=-1), F.normalize(ck.float(), dim=-1)
            temperature = self.spatial_log_temperature.float().clamp(-4., 4.).exp()
            logits = (qn @ kn.transpose(-2, -1)) * temperature
            condition = cqn @ ckn.transpose(-2, -1)
            logits = logits + F.softplus(self.context_strength.float()) * condition
            logits = logits + self.relative_bias.float()[:, self.relative_index][None]
            logits = logits.masked_fill(~valid[:, None, None, :], float("-inf"))
            result = logits.softmax(-1) @ v.float()
        return result.to(dtype)

    def spatial(self, q, k, v, x, context=None):
        if self.mode == "context":
            if (context is None or context.shape[:2] != x.shape[:2] or
                    context.shape[-2:] != (x.shape[-2] // 2, x.shape[-1] // 2)):
                raise ValueError("Context arm requires the aligned half-resolution fre3 feature")
            source = context
        else:
            source = F.avg_pool2d(x, 2)
        cq, ck = F.interpolate(self.condition_qk(self.normalize_condition(source)),
                              size=x.shape[-2:], mode="bilinear", align_corners=False).chunk(2, dim=1)
        views = (self._views(q), self._views(k, True), self._views(v, True),
                 self._views(cq), self._views(ck, True))
        b, _, h, w = x.shape
        nh, nw = views[0].shape[2:4]
        extent = torch.arange(self.window + 2 * self.halo, device=x.device) - self.halo
        pieces = []
        for start in range(0, b * nh * nw, self.window_batch):
            indices = torch.arange(start, min(start + self.window_batch, b * nh * nw), device=x.device)
            batches, positions = indices // (nh * nw), indices % (nh * nw)
            rows, cols = positions // nw, positions % nw
            tokens = [self._tokens(view, batches, rows, cols) for view in views]
            yy, xx = rows[:, None] * self.window + extent, cols[:, None] * self.window + extent
            valid = (((yy >= 0) & (yy < h))[:, :, None] &
                     ((xx >= 0) & (xx < w))[:, None, :]).flatten(1)
            if self.checkpoint_windows and self.training and torch.is_grad_enabled():
                value = checkpoint(self._attend, *tokens, valid, use_reentrant=False,
                                   preserve_rng_state=False)
            else:
                value = self._attend(*tokens, valid)
            pieces.append(value)
        tokens = torch.cat(pieces, dim=0)
        output = rearrange(tokens, "(b nh nw) heads (wh ww) d -> b (heads d) (nh wh) (nw ww)",
                           b=b, nh=nh, nw=nw, wh=self.window, ww=self.window)
        return output[:, :, :h, :w]

    def forward(self, x, context=None):
        _, _, h, w = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        qc = rearrange(q, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        kc = rearrange(k, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        vc = rearrange(v, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        qc, kc = F.normalize(qc, dim=-1), F.normalize(kc, dim=-1)
        attention = ((qc @ kc.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        channel = rearrange(attention @ vc, "b head c (h w) -> b (head c) h w", h=h, w=w)
        gamma = self.gamma.tanh().to(channel.dtype)
        if self.mode == "scale":
            mixed = channel * (1 - gamma)
        else:
            # Do not skip at gamma==0 in training: gamma needs this difference.
            spatial = self.spatial(q, k, v, x, context)
            mixed = channel + gamma * (spatial - channel)
        return self.project_out(mixed)

    def diagnostics(self):
        result = {"spatial_gamma": self.gamma.detach().tanh()}
        if self.mode != "scale":
            result["spatial_context_strength"] = F.softplus(self.context_strength.detach())
            result["spatial_temperature"] = self.spatial_log_temperature.detach().clamp(-4., 4.).exp()
        return result
