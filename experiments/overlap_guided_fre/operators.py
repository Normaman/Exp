"""Replace FreRefine by overlapping PIXEL aggregation; keep Fre front/tail.

Inspired by HAT/X-Restormer's window8 / overlapping-neighborhood12 pattern.
This is a two-input adaptation, NOT their official block. No image-domain
low/high suppression is added. The main payload always passes spatial
attention; only the additive K/V condition projection starts at zero.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from net.model_original import LayerNorm, FeedForward

ARMS = ('spatial', 'guided')
AUDITS = ('native', 'no_guidance', 'mean_guidance', 'shuffle_guidance',
          'uniform_attention', 'shuffle_attention', 'identity_attention', 'bypass_core')


class OverlapRecovery(nn.Module):
    def __init__(self, previous, heads, arm, window=8, overlap=4, chunk=64):
        super().__init__()
        channels = previous.proj.in_channels
        if arm not in ARMS or channels % heads or window < 1 or overlap < 0 or overlap % 2 or chunk < 1:
            raise ValueError('Valid arm, divisible heads, even overlap and positive window/chunk required')
        self.arm, self.channels, self.heads = arm, channels, heads
        self.window, self.neighbor, self.chunk = window, window + overlap, chunk
        self.margin = overlap // 2
        self.norm = LayerNorm(channels, 'WithBias')
        self.q = nn.Conv2d(channels, channels, 1, bias=False)
        self.q_dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.kv = nn.Conv2d(channels, channels * 2, 1, bias=False)
        self.kv_dw = nn.Conv2d(channels * 2, channels * 2, 3, padding=1, groups=channels * 2, bias=False)
        # No trainable upstream guide encoder hidden behind this zero projection.
        # Both arms use the SAME projection shape: spatial takes [S,S], guided
        # takes [L,H]. Equal stored size does not mean equal effective capacity.
        self.guide_delta = nn.Conv2d(2 * channels, 2 * channels, 1, bias=False)
        nn.init.zeros_(self.guide_delta.weight)
        self.project_out = copy.deepcopy(previous.proj)
        self.norm_ffn = LayerNorm(channels, 'WithBias')
        self.ffn = FeedForward(channels, 1.5, False)
        side = window + self.neighbor - 1
        self.relative_bias = nn.Parameter(torch.zeros(side * side, heads))
        qy, qx = torch.meshgrid(torch.arange(window), torch.arange(window), indexing='ij')
        ky, kx = torch.meshgrid(torch.arange(self.neighbor) - self.margin,
                                torch.arange(self.neighbor) - self.margin, indexing='ij')
        dy = qy.flatten()[:, None] - ky.flatten()[None, :]
        dx = qx.flatten()[:, None] - kx.flatten()[None, :]
        offset = (side - 1) // 2
        self.register_buffer('relative_index', (dy + offset) * side + dx + offset)
        self.register_buffer('aligned_key', ((qy + self.margin) * self.neighbor + qx + self.margin).flatten())
        self.audit_mode = 'native'
        self.collect_diagnostics = False
        self.latest_stats = {}

    def _condition(self, current, low, high):
        if self.arm == 'spatial':
            low, high = current, current
        elif self.audit_mode == 'mean_guidance':
            low = low.mean((-2, -1), keepdim=True).expand_as(low)
            high = high.mean((-2, -1), keepdim=True).expand_as(high)
        elif self.audit_mode == 'shuffle_guidance':
            shift = (max(1, current.shape[-2] // 2), max(1, current.shape[-1] // 3))
            low, high = low.roll(shift, (-2, -1)), high.roll(shift, (-2, -1))
        # Fixed normalization: no unused guide-norm parameters in either arm.
        condition = F.layer_norm(torch.cat((low, high), 1).permute(0, 2, 3, 1), (2 * self.channels,))
        return condition.permute(0, 3, 1, 2)

    def _queries(self, x):
        b, c, h, w = x.shape
        s, heads = self.window, self.heads
        return x.reshape(b, heads, c // heads, h // s, s, w // s, s).permute(
            0, 3, 5, 1, 4, 6, 2).reshape(-1, heads, s * s, c // heads)

    def _neighbors(self, x):
        b, c, h, w = x.shape
        k, heads = self.neighbor, self.heads
        patches = F.unfold(x, k, padding=self.margin, stride=self.window)
        return patches.reshape(b, heads, c // heads, k * k, -1).permute(
            0, 4, 1, 3, 2).reshape(-1, heads, k * k, c // heads)

    def forward(self, current, low, high):
        if current.shape != low.shape or current.shape != high.shape:
            raise ValueError('Current and guide shapes must match')
        if self.audit_mode == 'bypass_core':
            return current
        b, c, h, w = current.shape
        source = self.norm(current)
        base = self.kv(source)
        delta = self.guide_delta(self._condition(current, low, high))
        if self.audit_mode == 'no_guidance':
            delta = delta * 0
        q = self.q_dw(self.q(source))
        k, v = self.kv_dw(base + delta).chunk(2, 1)
        pad = (0, (-w) % self.window, 0, (-h) % self.window)
        q, k, v = [F.pad(x, pad) for x in (q, k, v)]
        hp, wp = q.shape[-2:]
        q, k, v = self._queries(q), self._neighbors(k), self._neighbors(v)
        valid = F.pad(current.new_ones((1, 1, h, w)), pad)
        valid = F.unfold(valid, self.neighbor, padding=self.margin, stride=self.window)
        valid = valid[0].transpose(0, 1).bool().repeat(b, 1)
        bias = self.relative_bias[self.relative_index].permute(2, 0, 1)
        outputs, stats = [], []
        for start in range(0, q.shape[0], self.chunk):
            stop = min(start + self.chunk, q.shape[0])
            qq, kk, vv = q[start:stop], k[start:stop], v[start:stop]
            mask = bias[None].expand(stop - start, -1, -1, -1).to(qq.dtype)
            mask = mask.masked_fill(~valid[start:stop, None, None, :], float('-inf'))
            mode = self.audit_mode
            if mode == 'identity_attention':
                out = vv[:, :, self.aligned_key]
            elif mode in ('uniform_attention', 'shuffle_attention'):
                logits = (qq.float() @ kk.float().transpose(-2, -1)) / math.sqrt(c // self.heads)
                if mode == 'uniform_attention':
                    logits = torch.zeros_like(logits)
                    logits = logits.masked_fill(~valid[start:stop, None, None, :], float('-inf'))
                else:
                    logits = logits.roll(max(1, self.neighbor ** 2 // 3), -1) + mask.float()
                out = logits.softmax(-1).to(vv.dtype) @ vv
            else:
                out = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, dropout_p=0.)
            outputs.append(out)
            if self.collect_diagnostics:
                with torch.no_grad(), torch.autocast(device_type=current.device.type, enabled=False):
                    logits = qq.float() @ kk.float().transpose(-2, -1) / math.sqrt(c // self.heads) + mask.float()
                    weights = logits.softmax(-1)
                    index = self.aligned_key[None, None, :, None].expand(*weights.shape[:-1], 1)
                    aligned = weights.gather(-1, index).mean()
                    entropy = -(weights * weights.clamp_min(1e-12).log()).sum(-1).mean()
                    stats.append((stop - start, aligned, entropy))
        result = torch.cat(outputs).reshape(b, hp // self.window, wp // self.window, self.heads,
            self.window, self.window, c // self.heads).permute(0, 3, 6, 1, 4, 2, 5).reshape(b, c, hp, wp)
        aggregate = self.project_out(result[:, :, :h, :w])
        output = aggregate + self.ffn(self.norm_ffn(aggregate))
        if self.collect_diagnostics:
            total = sum(n for n, _, _ in stats)
            self.latest_stats = dict(condition_delta_rms=delta.detach().float().square().mean().sqrt(),
                condition_relative_rms=delta.detach().float().square().mean().sqrt() /
                    base.detach().float().square().mean().sqrt().clamp_min(1e-8),
                spatial_aligned_mass=sum(n * a for n, a, _ in stats) / total,
                spatial_entropy=sum(n * e for n, _, e in stats) / total,
                aggregate_rms=aggregate.detach().float().square().mean().sqrt(),
                core_output_rms=output.detach().float().square().mean().sqrt())
        return output

    def forward_with_context(self, low, high, *, image, restoration):
        return self(restoration, low, high)
