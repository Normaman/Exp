"""Change the value source while keeping matching and native attention fixed."""
import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from net.model_original import Attention

from experiments.reference_recovery.operators import ReferenceAttention, OFFSETS, gather_candidates
from experiments.reference_recovery_fast.cache import CandidateCache
from experiments.reference_recovery_fast.execution import scores_without_checkpoint


class ValueSourceAttention(ReferenceAttention):
    """Native channel attention plus a scheduled, local value correction.

    pre/post use identical matching, parameters and correction formula; only
    the aggregation source differs. Conv uses a parameter-matched ordinary
    bottleneck convolution on pre-attention V, without unused routing weights.
    """
    def __init__(self, dim, num_heads, bias, source, chunk=1024):
        if source not in ('pre', 'conv', 'post'):
            raise ValueError(source)
        super().__init__(dim, num_heads, bias, 'compatible', chunk)
        self.source = source
        self.geometry = CandidateCache()
        self.value_projection = nn.Conv2d(dim, dim, 1, bias=False)
        with torch.no_grad():
            self.value_projection.weight.copy_(torch.eye(dim).view(dim, dim, 1, 1))
        if source == 'conv':
            routing_count = sum(p.numel() for p in self.routing.parameters()) + 3
            hidden = max(1, round(routing_count / (2 * dim + 9)))
            del self.routing, self.self_bias, self.rgb_strength, self.feature_strength
            self.local = nn.Sequential(
                nn.Conv2d(dim, hidden, 1, bias=False), nn.GELU(),
                nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False), nn.GELU(),
                nn.Conv2d(hidden, dim, 1, bias=False))

    # Keep the small matching graph; checkpoint only the large value gather.
    scores = scores_without_checkpoint

    def _scores(self, q, k, tone, compatibility, start, end):
        h, w = q.shape[-2:]
        indices, valid = self.geometry(h, w, start, end, q.device)
        with torch.autocast(device_type=q.device.type, enabled=False):
            query = q.float().flatten(2)[:, :, start:end].unsqueeze(-1)
            keys = gather_candidates(k.float(), indices)
            logits = (query * keys).sum(1) * 5.
            color = tone.float().flatten(2)[:, :, start:end].unsqueeze(-1)
            rgb_distance = (gather_candidates(tone.float(), indices) - color).square().mean(1) / .1**2
            feature = compatibility.float().flatten(2)[:, :, start:end].unsqueeze(-1)
            feature_distance = (gather_candidates(compatibility.float(), indices) - feature).square().mean(1)
            logits = logits - F.softplus(self.rgb_strength) * rgb_distance - F.softplus(self.feature_strength) * feature_distance
            bias = F.one_hot(torch.zeros(end-start, dtype=torch.long, device=q.device), len(OFFSETS)).float()
            logits = logits + self.self_bias.clamp(-4, 8) * bias[None]
            return logits.masked_fill(~valid[None], -1e4)

    def _aggregate(self, value, weights, start, end):
        h, w = value.shape[-2:]
        indices, _ = self.geometry(h, w, start, end, value.device)
        neighbours = gather_candidates(value, indices)
        attention = weights.flatten(2)[:, :, start:end].transpose(1, 2)
        return (neighbours * attention[:, None].to(value.dtype)).sum(-1)

    def forward(self, x, observation=None):
        beta = self._progress * self._max_mix
        if beta == 0 or self.audit_mode == 'bypass':
            return Attention.forward(self, x)
        if observation is None:
            raise ValueError('Value-source attention requires the degraded observation')
        b, _, h, w = x.shape
        q, k, raw_v = self.qkv_dwconv(self.qkv(x)).chunk(3, 1)
        q, k, v = [rearrange(t, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
                   for t in (q, k, raw_v)]
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        channel = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(-1) @ v
        channel = rearrange(channel, 'b head c (h w) -> b (head c) h w', h=h, w=w)
        raw_source = channel if self.source == 'post' else raw_v
        # Match value units per image. Otherwise pre-V can be much larger
        # than channel-V, confounding source information with correction size.
        # This is a detached unit conversion, not a trainable gate or GT cue.
        with torch.no_grad():
            channel_rms = channel.float().square().mean((1,2,3), keepdim=True).sqrt()
            source_rms = raw_source.float().square().mean((1,2,3), keepdim=True).sqrt()
            value_scale = channel_rms / source_rms.clamp_min(1e-6)
        source = raw_source * value_scale.to(raw_source.dtype)
        probability = None
        if self.source == 'conv':
            if self.audit_mode != 'native':
                raise ValueError('Conv supports native and bypass interventions only')
            correction = self.local(source)
        else:
            tone = F.interpolate(observation, size=(h, w), mode='bilinear', align_corners=False)
            tone = F.avg_pool2d(F.pad(tone, (2, 2, 2, 2), mode='replicate'), 5, 1)
            # Matching always uses the same x/tone/channel, including in pre.
            probability = self.scores(x, tone, channel).log_softmax(1).exp()
            if self.audit_mode == 'uniform':
                probability = torch.ones_like(probability)
            elif self.audit_mode == 'shuffle':
                probability = probability.roll((h//2, w//2), dims=(-2, -1))
            elif self.audit_mode != 'native':
                raise ValueError(self.audit_mode)
            if self.audit_mode in ('uniform', 'shuffle'):
                for start in range(0, h*w, self.chunk):
                    end = min(start+self.chunk, h*w)
                    _, valid = self.geometry(h, w, start, end, x.device)
                    probability.flatten(2)[:, :, start:end] *= valid.T[None]
                probability = probability / probability.sum(1, keepdim=True).clamp_min(1e-12)
            correction = self.aggregate(source, probability) - source
        delta = beta * self.value_projection(correction)
        if self.capture:
            self.cache = dict(
                relative_change=delta.detach().float().norm() / channel.detach().float().norm().clamp_min(1e-12),
                correction_rms=delta.detach().float().square().mean().sqrt(),
                value_scale=value_scale.detach().mean())
            if probability is not None:
                self.cache['self_probability'] = probability[:, 0].detach().mean()
        return self.project_out(channel + delta)
