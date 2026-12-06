"""CSA-inspired bidirectional SPATIAL cross-attention inside FreRefine.

Adaptation of Concertormer's shared/local relation idea, NOT its official CSA
or complete architecture. No semantic clean/rain interpretation is imposed.
Values remain inside their spatial window; shared relations are NOT nonlocal
value retrieval. No Haar analysis or B/R image heads are introduced here.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('window', 'decomposed')
AUDITS = ('native', 'window_attention', 'no_shared', 'no_local',
          'shuffle_local', 'uniform_attention', 'no_cross', 'off')


class ChannelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, value):
        return self.norm(value.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class SpatialCrossBandRefine(nn.Module):
    """Replace the ENTIRE old FreRefine, preserving the surrounding Fre chain.

    Both arms have identical tensors, parameters and initial final images.
    window: all heads use ordinary per-window cross-attention.
    decomposed: half use the per-image mean spatial relation, half use each
    window's departure from that mean. Fixed head allocation, no learned alpha.
    """
    def __init__(self, channels, arm='decomposed', window=4, heads=4, old=None):
        super().__init__()
        if arm not in ARMS or window < 2 or heads < 2 or heads % 2:
            raise ValueError('Valid arm, window>=2 and positive even head count required')
        self.channels, self.arm, self.window, self.heads = channels, arm, window, heads
        self.inner = max(heads, (min(64, max(16, channels // 2)) // heads) * heads)
        self.low_norm, self.high_norm, self.current_norm = (ChannelNorm(channels) for _ in range(3))
        def matching():
            return nn.Sequential(nn.Conv2d(2 * channels, 2 * self.inner, 1, bias=False),
                nn.Conv2d(2 * self.inner, 2 * self.inner, 3, padding=1,
                          groups=2 * self.inner, bias=False))
        self.low_matching, self.high_matching = matching(), matching()
        self.low_value = nn.Conv2d(channels, self.inner, 1, bias=False)
        self.high_value = nn.Conv2d(channels, self.inner, 1, bias=False)
        self.log_temperature = nn.Parameter(torch.full((2, heads, 1, 1), math.log(2.)))
        # The only low-rank paths are attention corrections. The base retains
        # access to all C channels of low, high and current features.
        self.base_fusion = nn.Conv2d(3 * channels, channels, 1, bias=True)
        self.exchange_readout = nn.Conv2d(2 * self.inner, channels, 1, bias=False)
        nn.init.zeros_(self.exchange_readout.weight)
        with torch.no_grad():
            self.base_fusion.weight.zero_()
            self.base_fusion.bias.zero_()
            if old is not None:
                self.base_fusion.weight[:, :channels].copy_(old.proj.weight * .5)
                self.base_fusion.weight[:, channels:2*channels].copy_(old.proj.weight * .5)
                if old.proj.bias is not None:
                    self.base_fusion.bias.copy_(old.proj.bias)
            else:
                for i in range(channels):
                    self.base_fusion.weight[i, i, 0, 0] = .5
                    self.base_fusion.weight[i, channels+i, 0, 0] = .5
        self.audit, self.latest_stats = 'native', {}

    def base(self, low, high, current):
        return self.base_fusion(torch.cat((low, high, current), 1))

    def partition(self, value):
        b, c, h, w = value.shape
        n = self.window
        ph, pw = (h+n-1)//n*n, (w+n-1)//n*n
        value = F.pad(value, (0, pw-w, 0, ph-h))
        return value.reshape(b, c, ph//n, n, pw//n, n).permute(
            0, 2, 4, 3, 5, 1).reshape(b, -1, n*n, c), (h, w, ph, pw)

    def unpartition(self, tokens, shape):
        h, w, ph, pw = shape
        b, _, _, c = tokens.shape
        n = self.window
        value = tokens.reshape(b, ph//n, pw//n, n, n, c).permute(
            0, 5, 1, 3, 2, 4).reshape(b, c, ph, pw)
        return value[..., :h, :w]

    def valid_positions(self, shape, device):
        h, w, _, _ = shape
        tokens, _ = self.partition(torch.ones(1, 1, h, w, device=device))
        return tokens[..., 0].bool()

    def relation_logits(self, scores, valid):
        """B,W,heads,N,N -> logits and masked mean. Never mix images in a batch."""
        pair = valid[:, :, None, :, None] & valid[:, :, None, None, :]
        weight = pair.to(scores.dtype)
        mean = (scores * weight).sum(1, keepdim=True) / weight.sum(1, keepdim=True).clamp_min(1)
        difference = scores - mean
        if self.arm == 'window' or self.audit == 'window_attention':
            logits = scores
        else:
            local = difference
            if self.audit == 'shuffle_local':
                local = local.roll(max(1, local.shape[1]//2), 1)
            split = self.heads // 2
            logits = torch.cat((mean[:, :, :split].expand(-1, scores.shape[1], -1, -1, -1),
                                local[:, :, split:]), 2)
        if self.audit == 'uniform_attention':
            logits = torch.zeros_like(logits)
        return logits, mean, difference, pair

    def attend(self, query, key, value, direction):
        qt, shape = self.partition(query)
        kt, _ = self.partition(key)
        vt, _ = self.partition(value)
        b, nw, length, _ = qt.shape
        pack = lambda x: x.reshape(b, nw, length, self.heads, self.inner//self.heads).transpose(2, 3)
        q, k, v = map(pack, (qt, kt, vt))
        valid = self.valid_positions(shape, query.device)
        with torch.autocast(device_type=query.device.type, enabled=False):
            scores = F.normalize(q.float(), dim=-1) @ F.normalize(k.float(), dim=-1).transpose(-2, -1)
            scores = scores * self.log_temperature[direction].float().clamp(-4, 4).exp()[None, None]
            logits, mean, difference, pair = self.relation_logits(scores, valid)
            attention = logits.masked_fill(~valid[:, :, None, None, :], -torch.inf).softmax(-1)
            message = attention @ v.float()
            if self.audit == 'no_shared':
                keep = torch.arange(self.heads, device=query.device) >= self.heads//2
                message = message * keep[None, None, :, None, None]
            elif self.audit == 'no_local':
                keep = torch.arange(self.heads, device=query.device) < self.heads//2
                message = message * keep[None, None, :, None, None]
            # Padded query positions do not contribute to statistics or output.
            valid_queries = valid[:, :, None, :].expand(b, nw, self.heads, length)
            entropy = -(attention * attention.clamp_min(1e-12).log()).sum(-1)
            stats = dict(entropy=(entropy*valid_queries).sum()/valid_queries.sum().clamp_min(1),
                         local_relation_rms=((difference.square()*pair).sum()/
                            pair.expand_as(scores).sum().clamp_min(1)).sqrt())
        message = message.transpose(2, 3).reshape(b, nw, length, self.inner)
        return self.unpartition(message, shape).to(value.dtype), stats

    def forward_with_context(self, low, high, *, image=None, restoration):
        del image  # Never creates another RGB prompt/restoration branch.
        if self.audit not in AUDITS or low.shape != high.shape or low.shape != restoration.shape:
            raise ValueError('Matching low/high/current tensors and valid intervention required')
        current = self.current_norm(restoration)
        ql, kl = self.low_matching(torch.cat((self.low_norm(low), current), 1)).chunk(2, 1)
        qh, kh = self.high_matching(torch.cat((self.high_norm(high), current), 1)).chunk(2, 1)
        vl, vh = self.low_value(low), self.high_value(high)
        to_low, s0 = self.attend(ql, kh, vl if self.audit == 'no_cross' else vh, 0)
        to_high, s1 = self.attend(qh, kl, vh if self.audit == 'no_cross' else vl, 1)
        correction = self.exchange_readout(torch.cat((to_low, to_high), 1))
        base = self.base(low, high, restoration)
        if self.audit == 'off':
            correction = correction * 0
        with torch.no_grad():
            rms = lambda x: x.detach().float().square().mean().sqrt()
            self.latest_stats = dict(exchange_rms=rms(correction), base_rms=rms(base),
                attention_entropy=(s0['entropy']+s1['entropy']).detach()*.5,
                local_relation_rms=(s0['local_relation_rms']+s1['local_relation_rms']).detach()*.5)
        return base + correction
