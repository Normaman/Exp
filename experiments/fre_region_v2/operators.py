"""Keep original Q/K/V/output weights; only change channel-relation estimation.

This is a mechanism repair/control study, not a validated novel method. It
does NOT subtract V's mean, multiply alpha variance losses, or add experts.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from net.model_original import Chanel_Cross_Attention, LayerNorm
from experiments.fre_region.operators import partition, unpartition

ARMS = ('global', 'fixed', 'condition')
INTERVENTIONS = ('native', 'global_only', 'regional_only', 'fixed_alpha', 'shuffle_condition')


class NormalizedNeighborhoodCondition(nn.Module):
    """Normalize each source separately; local 3x3 encoding before pooling.

    Alpha remains one scalar per head and region, NOT a semantic confidence
    or pixel-level rain/texture classification. No labels/GT are required.
    """
    def __init__(self, dim, heads):
        super().__init__()
        self.norms = nn.ModuleList([LayerNorm(dim, 'WithBias') for _ in range(3)])
        hidden = max(dim//8, 16)
        self.encoder = nn.Sequential(nn.Conv2d(3*dim, hidden, 1, bias=False),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False), nn.GELU())
        self.head = nn.Conv2d(hidden, heads, 1, bias=True)
        nn.init.xavier_uniform_(self.head.weight, gain=.25)
        nn.init.zeros_(self.head.bias)

    def forward(self, current, low, high):
        normalized = [norm(x) for norm, x in zip(self.norms, (current, low, high))]
        return self.head(self.encoder(torch.cat(normalized, 1)))


class ValuePreservingAttention(Chanel_Cross_Attention):
    def __init__(self, dim, num_head, bias, window=8, arm='condition'):
        if arm not in ARMS or dim % num_head or window < 2:
            raise ValueError('Invalid value-preserving regional attention recipe')
        super().__init__(dim, num_head, bias)
        self.window, self.arm, self.intervention = window, arm, 'native'
        # Same module layout in A/B/C; inactive condition parameters in A/B
        # are explicitly frozen and excluded from optimizer/trainable counts.
        self.conditioner = NormalizedNeighborhoodCondition(dim, num_head)
        self.conditioner.requires_grad_(arm == 'condition')
        self.latest_stats = {}

    def coefficients(self, current, low, high, valid, shape):
        b, regions = valid.shape[:2]
        if self.arm == 'condition':
            field = self.conditioner(current, low, high)
            blocks, _ = partition(field, self.window)
            logits = (blocks*valid).sum(-1)/valid.sum(-1).clamp_min(1)
            alpha = logits.sigmoid()[..., None, None]
        else:
            alpha = current.new_full((b, regions, self.num_head, 1, 1), 0. if self.arm == 'global' else .5)
        mode = self.intervention
        if mode == 'global_only': alpha = torch.zeros_like(alpha)
        elif mode == 'regional_only': alpha = torch.ones_like(alpha)
        elif mode == 'fixed_alpha': alpha = torch.full_like(alpha, .5)
        elif mode == 'shuffle_condition':
            nh, nw = shape[-2:]
            grid = alpha.reshape(b, nh, nw, self.num_head, 1, 1)
            alpha = grid.roll((max(1, nh//2), max(1, nw//2)), (1, 2)).reshape_as(alpha)
        elif mode != 'native': raise ValueError(mode)
        return alpha

    def forward(self, current, recovery, low, high):
        if any(x.shape != current.shape for x in (recovery, low, high)):
            raise ValueError('S/F/L/H must share BCHW shape')
        b, c, h, w = current.shape
        # EXACT original feature sources and projection parameter names.
        q = self.q_dwconv(self.q(current))
        k, v = self.kv_dwconv(self.kv(recovery)).chunk(2, 1)
        qb, shape = partition(q, self.window)
        kb, _ = partition(k, self.window)
        vb, _ = partition(v, self.window)
        valid, _ = partition(current.new_ones(b, 1, h, w), self.window)
        alpha = self.coefficients(current, low, high, valid, shape)
        heads, d = self.num_head, c//self.num_head
        regions, pixels = qb.shape[1], qb.shape[-1]
        with torch.autocast(device_type=current.device.type, enabled=False):
            qg = F.normalize(q.float().reshape(b, heads, d, h*w), dim=-1)
            kg = F.normalize(k.float().reshape(b, heads, d, h*w), dim=-1)
            zg = (qg @ kg.transpose(-2, -1))*self.temperature.float()
            qr = F.normalize((qb.float()*valid.float()).reshape(b, regions, heads, d, pixels), dim=-1)
            kr = F.normalize((kb.float()*valid.float()).reshape_as(qr), dim=-1)
            zr = (qr @ kr.transpose(-2, -1))*self.temperature.float()
            a = alpha.float()
            attention = ((1-a)*zg[:, None]+a*zr).softmax(-1)
            values = vb.float().reshape(b, regions, heads, d, pixels)
            output = attention @ values
            # V is kept intact. Uniform comparison is DIAGNOSTIC ONLY.
            with torch.no_grad():
                uniform = values.mean(-2, keepdim=True)
                entropy = -(attention.clamp_min(1e-12).log()*attention).sum(-1)
                self.latest_stats = dict(alpha_mean=a.mean().detach(),
                    alpha_region_std=a.std(dim=1, unbiased=False).mean().detach(),
                    normalized_entropy=(entropy.mean()/math.log(d)).detach() if d > 1 else entropy.new_zeros(()),
                    global_regional_logit_gap=(zr-zg[:, None]).abs().mean().detach(),
                    relation_vs_uniform_rms=((output-uniform).square().mean().sqrt()/output.square().mean().sqrt().clamp_min(1e-12)).detach())
            output = output.reshape(b, regions, c, pixels)
        return self.project_out(unpartition(output, shape, self.window).to(v.dtype))
