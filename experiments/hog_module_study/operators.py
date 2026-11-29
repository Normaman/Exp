"""HOGformer-derived DHOGSA and DIFF; see THIRD_PARTY_LICENSE.txt.

Adaptations: FP32 gradient/attention statistics under AMP, stable null-token
softmax, vectorized histograms, non-inplace inverse permutations, and DIFF
hidden widths rounded to multiples of four. Sorting/bin assignments are
discrete, NOT differentiable; gathered values and histogram magnitudes are.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange


def restore_order(sorted_values, indices):
    return torch.zeros_like(sorted_values).scatter(-1, indices, sorted_values)


class HOGAttention(nn.Module):
    def __init__(self, dim, num_heads, bias=False, patch_size=8, bins=9):
        super().__init__()
        if dim % 2 or dim % num_heads or patch_size < 1 or bins < 1:
            raise ValueError("HOG attention requires even C, C divisible by heads, positive patch/bins")
        self.dim, self.num_heads = dim, num_heads
        self.patch_size, self.bins = patch_size, bins
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, 5 * dim, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(5 * dim, 5 * dim, 3, padding=1,
                                    groups=5 * dim, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)
        self.bin_proj = nn.Conv2d(bins, dim // 2, 1, bias=bias)
        sobel = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        self.register_buffer("sobel_x", sobel[None, None].repeat(dim, 1, 1, 1))
        self.register_buffer("sobel_y", sobel.T[None, None].repeat(dim, 1, 1, 1))

    def gradients(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            c = x.shape[1]
            gx = F.conv2d(x.float(), self.sobel_x[:c].float(), padding=1, groups=c)
            gy = F.conv2d(x.float(), self.sobel_y[:c].float(), padding=1, groups=c)
            magnitude = (gx.square() + gy.square() + 1e-6).sqrt()
            # No gradient through discrete indices; avoid atan2(0,0) backward.
            orientation = (torch.atan2(gy.detach(), gx.detach()) + math.pi) / (2 * math.pi)
        return magnitude, orientation

    def patches(self, x):
        h, w = x.shape[-2:]
        p = self.patch_size
        x = F.pad(x, (0, (-w) % p, 0, (-h) % p))
        nh, nw = x.shape[-2] // p, x.shape[-1] // p
        return rearrange(x, "b c (nh ph) (nw pw) -> b (nh nw) c (ph pw)",
                         nh=nh, nw=nw, ph=p, pw=p), (h, w, nh, nw)

    def unpatches(self, x, shape):
        h, w, nh, nw = shape
        return rearrange(x, "b (nh nw) c (ph pw) -> b c (nh ph) (nw pw)",
                         nh=nh, nw=nw, ph=self.patch_size, pw=self.patch_size)[..., :h, :w]

    def local_hog(self, x):
        magnitude, orientation = self.gradients(x)
        bins = (orientation * self.bins).long().remainder(self.bins)
        values, shape = self.patches(x)
        mags, _ = self.patches(magnitude)
        bin_patches, _ = self.patches(bins)
        rank = (mags * (bin_patches + 1)).sum(dim=2, keepdim=True)
        valid, _ = self.patches(torch.ones_like(x[:, :1], dtype=torch.bool))
        # Fix padded slots in place. Otherwise sorting a partial boundary patch
        # can move real pixels into padding that unpatches() would crop away.
        ordered = rank.masked_fill(~valid, float("inf")).argsort(dim=-1, stable=True)
        valid_rank = (valid.long().cumsum(dim=-1) - 1).clamp_min(0)
        indices = ordered.gather(-1, valid_rank)
        positions = torch.arange(values.shape[-1], device=x.device).view(1, 1, 1, -1)
        indices = torch.where(valid, indices, positions).expand_as(values)
        sorted_x = self.unpatches(values.gather(-1, indices), shape)
        histogram = mags.new_zeros((*mags.shape[:2], self.bins))
        histogram = histogram.scatter_add(-1, bin_patches.flatten(2), mags.flatten(2))
        histogram = histogram / (histogram.sum(dim=-1, keepdim=True) + 1e-8)
        _, _, nh, nw = shape
        histogram = rearrange(histogram, "b (nh nw) bins -> b bins nh nw", nh=nh, nw=nw)
        prior = F.interpolate(self.bin_proj(histogram.to(x.dtype)), size=x.shape[-2:],
                              mode="bilinear", align_corners=False)
        return sorted_x + prior, indices, shape

    def grouped_attention(self, q, k, v, contiguous):
        """Two histogram reshapes; not plain MDTA after a cancelling permutation."""
        factor = self.num_heads
        length = q.shape[-1]
        pad = (-length) % factor
        pattern = "b (head c) (factor n) -> b head (c factor) n" if contiguous else \
                  "b (head c) (n factor) -> b head (c factor) n"
        inverse = "b head (c factor) n -> b (head c) (factor n)" if contiguous else \
                  "b head (c factor) n -> b (head c) (n factor)"
        with torch.autocast(device_type=q.device.type, enabled=False):
            q, k, v = [rearrange(F.pad(t.float(), (0, pad)), pattern,
                                 head=factor, factor=factor) for t in (q, k, v)]
            logits = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1))
            logits = logits * self.temperature.float()
            # exp(z)/(sum(exp(z))+1), evaluated without overflowing FP16 exp.
            attention = F.softmax(F.pad(logits, (0, 1), value=0.), dim=-1)[..., :-1]
            out = rearrange(attention @ v, inverse, head=factor, factor=factor)
        return out[..., :length]

    def forward(self, x):
        b, c, h, w = x.shape
        local, patch_indices, shape = self.local_hog(x[:, :c // 2])
        enriched = torch.cat((local, x[:, c // 2:]), dim=1)
        q1, k1, q2, k2, v = self.qkv_dwconv(self.qkv(enriched)).chunk(5, dim=1)
        magnitude, orientation = self.gradients(v)
        ranking = (magnitude * orientation).sum(dim=1).flatten(1)
        indices = ranking.argsort(dim=-1, stable=True)[:, None].expand(b, c, h * w)
        q1, k1, q2, k2, v = [t.flatten(2).gather(-1, indices) for t in (q1, k1, q2, k2, v)]
        first = restore_order(self.grouped_attention(q1, k1, v, True), indices)
        second = restore_order(self.grouped_attention(q2, k2, v, False), indices)
        out = self.project_out((first * second).reshape(b, c, h, w).to(enriched.dtype))
        half_patches, _ = self.patches(out[:, :c // 2])
        half = self.unpatches(restore_order(half_patches, patch_indices), shape)
        return torch.cat((half, out[:, c // 2:]), dim=1)


class DynamicInteractionFFN(nn.Module):
    def __init__(self, dim, expansion=2.66, bias=False):
        super().__init__()
        hidden = max(4, math.ceil(int(dim * expansion) / 4) * 4)
        self.hidden = hidden
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dense = nn.Conv2d(hidden // 4, hidden // 4, 5, padding=2,
                               groups=hidden // 4, bias=bias)
        self.dilated = nn.Conv2d(hidden // 4, hidden // 4, 3, padding=2, dilation=2,
                                 groups=hidden // 4, bias=bias)
        self.decompose = nn.Conv2d(hidden // 4, 1, 1)
        self.scale = nn.Parameter(torch.full((1, hidden // 4, 1, 1), 1e-5))
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        first, second = F.pixel_shuffle(self.project_in(x), 2).chunk(2, dim=1)
        mixed = self.dense(first) * F.mish(self.dilated(second))
        mixed = mixed + self.scale * (mixed - F.gelu(self.decompose(mixed)))
        return self.project_out(F.pixel_unshuffle(mixed, 2))
