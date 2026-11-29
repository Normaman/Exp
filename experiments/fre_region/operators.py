"""Frequency-conditioned global/regional CHANNEL attention, not spatial NxN.

The original FreRefine and final cross-attention are replaced, not bypassed
by a permanent parallel branch. No task labels or GT enter these operators.
"""
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('control', 'global', 'regional_shared', 'feature_condition', 'proposal')
INTERVENTIONS = ('native', 'global_only', 'regional_only', 'fixed_alpha', 'shuffle_condition')


def partition(x, window):
    """BCHW -> B,R,C,P, with zero padding at bottom/right only."""
    b, c, h, w = x.shape
    ph, pw = (-h) % window, (-w) % window
    x = F.pad(x, (0, pw, 0, ph))
    nh, nw = (h + ph) // window, (w + pw) // window
    blocks = x.reshape(b, c, nh, window, nw, window)
    return blocks.permute(0, 2, 4, 1, 3, 5).reshape(b, nh*nw, c, window**2), (h, w, nh, nw)


def unpartition(blocks, shape, window):
    h, w, nh, nw = shape
    b, _, c, _ = blocks.shape
    value = blocks.reshape(b, nh, nw, c, window, window)
    return value.permute(0, 3, 1, 4, 2, 5).reshape(b, c, nh*window, nw*window)[..., :h, :w]


class CooperativeAggregation(nn.Module):
    def __init__(self, dim, heads, window=8, arm='proposal', bias=False):
        super().__init__()
        if dim % heads or window < 2 or arm not in ARMS[1:]:
            raise ValueError('Invalid regional channel attention configuration')
        self.dim, self.heads, self.window, self.arm = dim, heads, window, arm
        self.joint = nn.Conv2d(3*dim, dim, 1, bias=bias)
        self.qkv = nn.Conv2d(dim, 3*dim, 1, bias=bias)
        self.qkv_local = nn.Conv2d(3*dim, 3*dim, 3, padding=1, groups=3*dim, bias=bias)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        hidden = max(dim//8, 8)
        self.condition = nn.Sequential(nn.Conv2d(3*dim, hidden, 1), nn.GELU(),
                                       nn.Conv2d(hidden, heads, 1))
        # Small NONZERO final weights: initial alpha approximately 0.5, while
        # still input-dependent and with gradients into the whole predictor.
        nn.init.normal_(self.condition[-1].weight, std=.01)
        nn.init.zeros_(self.condition[-1].bias)
        self.shared_alpha = nn.Parameter(torch.zeros(heads))
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)
        self.intervention = 'native'
        self.latest_stats = {}
        if arm not in ('feature_condition', 'proposal'):
            self.condition.requires_grad_(False)
        if arm != 'regional_shared':
            self.shared_alpha.requires_grad_(False)

    def alpha(self, current, low, high, valid):
        if self.arm == 'global':
            return current.new_zeros(valid.shape[0], valid.shape[1], self.heads, 1, 1)
        if self.arm == 'regional_shared':
            return self.shared_alpha.sigmoid()[None, None, :, None, None].expand(
                valid.shape[0], valid.shape[1], -1, -1, -1)
        # Same architecture/capacity: feature_condition removes frequency
        # information ONLY from the coefficient predictor, not from Q/K/V.
        context = torch.cat((current, current, current) if self.arm == 'feature_condition'
                            else (current, low, high), 1)
        field = self.condition(context)
        blocks, _ = partition(field, self.window)
        logits = (blocks*valid).sum(-1) / valid.sum(-1).clamp_min(1)
        return logits.sigmoid()[..., None, None]

    def forward(self, current, low, high):
        if current.shape != low.shape or current.shape != high.shape:
            raise ValueError('S/L/H must have identical BCHW shapes')
        b, c, h, w = current.shape
        q, k, v = self.qkv_local(self.qkv(self.joint(torch.cat((current, low, high), 1)))).chunk(3, 1)
        qb, shape = partition(q, self.window)
        kb, _ = partition(k, self.window)
        vb, _ = partition(v, self.window)
        valid, _ = partition(current.new_ones(b, 1, h, w), self.window)
        alpha = self.alpha(current, low, high, valid)
        if self.intervention == 'global_only': alpha = torch.zeros_like(alpha)
        elif self.intervention == 'regional_only': alpha = torch.ones_like(alpha)
        elif self.intervention == 'fixed_alpha': alpha = torch.full_like(alpha, .5)
        elif self.intervention == 'shuffle_condition':
            # Reorder region weights WITHIN an image; works at batch=1.
            # Single-region inputs necessarily admit no positional shuffle.
            nh, nw = shape[-2:]
            grid = alpha.reshape(b, nh, nw, self.heads, 1, 1)
            alpha = grid.roll((max(1, nh//2), max(1, nw//2)), (1, 2)).reshape_as(alpha)
        elif self.intervention != 'native': raise ValueError(self.intervention)
        # Padding never contributes to correlations, alpha pooling or V.
        # FP32 normalization/logits/softmax also keep BF16 attention stable.
        with torch.autocast(device_type=current.device.type, enabled=False):
            qg = F.normalize(q.float().reshape(b, self.heads, c//self.heads, h*w), dim=-1)
            kg = F.normalize(k.float().reshape(b, self.heads, c//self.heads, h*w), dim=-1)
            global_logits = (qg @ kg.transpose(-2, -1))*self.temperature.float()
            regions, pixels = qb.shape[1], qb.shape[-1]
            qr = F.normalize((qb.float()*valid.float()).reshape(b, regions, self.heads, c//self.heads, pixels), dim=-1)
            kr = F.normalize((kb.float()*valid.float()).reshape_as(qr), dim=-1)
            regional_logits = (qr @ kr.transpose(-2, -1))*self.temperature.float()
            a = alpha.float()
            attention = ((1-a)*global_logits[:, None] + a*regional_logits).softmax(-1)
            values = vb.float().reshape(b, regions, self.heads, c//self.heads, pixels)
            output = (attention @ values).reshape(b, regions, c, pixels)
            with torch.no_grad():
                self.latest_stats = dict(alpha_mean=a.mean().detach(),
                    alpha_region_std=a.std(dim=1, unbiased=False).mean().detach(),
                    attention_entropy=(-(attention.clamp_min(1e-12).log()*attention).sum(-1)).mean().detach(),
                    global_regional_logit_gap=(regional_logits-global_logits[:, None]).abs().mean().detach())
        return self.project_out(unpartition(output, shape, self.window).to(v.dtype))
