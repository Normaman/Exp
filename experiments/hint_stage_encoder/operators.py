"""Independent HINT-inspired encoder-stage adaptation, not official HINT.

HINT's HMHA/QKCU are in its latent/decoder, NOT its FFN-only encoder.
Here unequal channel groups, sample-wise ranking, cross-group feature mixing
and stage-local detached relation history are experimentally moved upstream.
No batch-mean ranking/cache, persistent image cache or floor-division update.
Reference inspected: joshyZhou/HINT, HINT_arch.py blob
96326a44dff31671d1053043312eb6038dbc0b70.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from net.model_original import FeedForward

ARMS = ('independent', 'collaborative')
AUDITS = ('native', 'current_only', 'shuffle_history', 'zero_context',
          'no_intra', 'identity_ranking', 'uniform_attention')
RATIOS = (1, 2, 2, 3)


def group_sizes(channels):
    if channels < 8 or channels % 8:
        raise ValueError('Encoder widths must be positive multiples of8')
    return tuple(channels * r // 8 for r in RATIOS)


def gather_channels(value, order):
    return value.gather(1, order[:, :, None].expand(-1, -1, value.shape[-1]))


def gather_relation(value, order):
    b, c = order.shape
    return value.gather(1, order[:, :, None].expand(b, c, c)).gather(
        2, order[:, None, :].expand(b, c, c))


@torch.no_grad()
def sample_ranking(query):
    """Per-image channel correlation ranking; no batch reduction or clean claim."""
    with torch.autocast(device_type=query.device.type, enabled=False):
        q = query.float() - query.float().mean(-1, keepdim=True)
        q = F.normalize(q, dim=-1, eps=1e-6)
        score = (q @ q.transpose(-1, -2)).mean(-1)
        return torch.argsort(score, dim=-1, descending=True, stable=True)


def standardized_relation(value):
    centered = value - value.mean(-1, keepdim=True)
    return centered / centered.square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt()


class HistoryModulator(nn.Module):
    """Shared relation-cell MLP; zero readout preserves paired initial function.

    Upstream MLP gradients open after the readout's first update. This is not
    a zero gamma on the entire attention/value path; all ordinary restoration
    blocks and their nonzero intra-head mixer remain active throughout.
    """
    def __init__(self):
        super().__init__()
        self.hidden = nn.Conv2d(2, 8, 1)
        self.readout = nn.Conv2d(8, 1, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, current, context):
        value = torch.stack((current, standardized_relation(context)), 1)
        return self.readout(F.gelu(self.hidden(value))).squeeze(1).tanh()


class HierarchicalAttention(nn.Module):
    def __init__(self, previous, channels, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.channels, self.arm = channels, arm
        self.sizes = group_sizes(channels)
        if hasattr(previous, 'qkv'):
            bias = previous.qkv.bias is not None
        else:
            bias = previous.to_hidden.bias is not None
        self.qkv = nn.Conv2d(channels, 3 * channels, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(3 * channels, 3 * channels, 3, padding=1,
                                  groups=3 * channels, bias=bias)
        self.project_out = copy.deepcopy(previous.project_out)
        self.temperature = nn.Parameter(torch.ones(4, 1, 1))
        self.history_modulators = nn.ModuleList(HistoryModulator() for _ in self.sizes)
        self.intra_down = nn.Conv1d(channels, channels // 2, 1)
        self.intra_up = nn.Conv1d(channels // 2, channels, 1)
        nn.init.normal_(self.intra_up.weight, std=.002)
        nn.init.zeros_(self.intra_up.bias)
        self.audit_mode = 'native'
        self.fitting = False
        self.collect_diagnostics = False
        self.latest_stats = {}
        self.transfer(previous)

    @torch.no_grad()
    def transfer(self, previous):
        if hasattr(previous, 'qkv'):
            self.qkv.load_state_dict(previous.qkv.state_dict())
            self.qkv_dwconv.load_state_dict(previous.qkv_dwconv.state_dict())
            self.temperature.fill_(float(previous.temperature.mean()))
        else:
            # Star projection provides Q/V; K starts from Q, not an equivalent
            # replacement of the old multiplicative/spectral Star operator.
            for target, origin in ((self.qkv, previous.to_hidden),
                                   (self.qkv_dwconv, previous.to_hidden_dw)):
                for suffix in ('weight', 'bias'):
                    p = getattr(target, suffix)
                    if p is not None:
                        q, v = getattr(origin, suffix).chunk(2, 0)
                        p.copy_(torch.cat((q, q, v), 0))

    def forward(self, x, history=None):
        if self.audit_mode not in AUDITS:
            raise ValueError(self.audit_mode)
        b, c, h, w = x.shape
        q, k, v = [t.flatten(2) for t in self.qkv_dwconv(self.qkv(x)).chunk(3, 1)]
        if self.audit_mode == 'identity_ranking':
            order = torch.arange(c, device=x.device)[None].expand(b, -1)
        else:
            order = sample_ranking(q)
        qs, ks, vs = [gather_channels(t, order) for t in (q, k, v)]
        qheads, kheads, vheads = [t.split(self.sizes, 1) for t in (qs, ks, vs)]
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = [F.normalize(a.float(), dim=-1) @ F.normalize(z.float(), dim=-1).transpose(-1, -2)
                      * self.temperature[i].float() for i, (a, z) in enumerate(zip(qheads, kheads))]
            # Store relations in original channel order, NOT the transient
            # ranked order. The cache is still not a certified semantic basis.
            blocks = x.new_zeros((b, c, c), dtype=torch.float32)
            start = 0
            for size, matrix in zip(self.sizes, logits):
                blocks[:, start:start + size, start:start + size] = matrix.detach()
                start += size
            inverse_order = torch.argsort(order, dim=-1)
            current = gather_relation(blocks, inverse_order).detach()
            if history is not None and history.shape != current.shape:
                raise ValueError('History must be sample-local and from the same stage width')
            use_previous = self.arm == 'collaborative' and history is not None and self.audit_mode != 'current_only'
            context = history if use_previous else current
            if self.audit_mode == 'zero_context':
                context = torch.zeros_like(context)
            elif self.audit_mode == 'shuffle_history' and use_previous:
                shift = max(1, c // 3)
                context = context.roll((shift, shift), (-2, -1))
            context_sorted = gather_relation(context, order)
        outputs, amplitudes, entropies = [], [], []
        start = 0
        for i, (size, score, values) in enumerate(zip(self.sizes, logits, vheads)):
            ctx = context_sorted[:, start:start + size, start:start + size]
            with torch.autocast(device_type=x.device.type, enabled=False):
                # A complete arm-matched head exists in BOTH groups. During
                # fitting it is frozen/bypassed; formal current-only control
                # uses the current relation, rather than idle parameters.
                delta = self.history_modulators[i](score.float(), ctx.float())
                if self.fitting:
                    delta = delta * 0
                weights = (score.float() + delta.float()).softmax(-1)
                if self.audit_mode == 'uniform_attention':
                    weights = torch.ones_like(weights) / size
                result = weights @ values.float()
            outputs.append(result.to(x.dtype))
            if self.collect_diagnostics:
                amplitudes.append(delta.detach().float().square().mean())
                entropies.append(-(weights.detach() * weights.detach().clamp_min(1e-12).log()).sum(-1).mean())
            start += size
        mixed = gather_channels(torch.cat(outputs, 1), inverse_order)
        qk = ((q + k) * .5).detach()
        intra = self.intra_up(F.gelu(self.intra_down(mixed + qk)))
        if self.audit_mode == 'no_intra':
            intra = intra * 0
        out = self.project_out((mixed + intra).reshape(b, c, h, w))
        # No autograd history across layers, no state kept on the module.
        next_history = current if history is None else (.9 * history + .1 * current).detach()
        if self.collect_diagnostics:
            self.latest_stats = dict(history_delta_rms=torch.stack(amplitudes).mean().sqrt(),
                context_vs_current_rms=(context - current).detach().square().mean().sqrt(),
                intra_rms=intra.detach().float().square().mean().sqrt(),
                attention_entropy=torch.stack(entropies).mean(),
                history_rms=next_history.detach().square().mean().sqrt(),
                output_rms=out.detach().float().square().mean().sqrt())
        return out, next_history


class EncoderBlock(nn.Module):
    def __init__(self, previous, arm):
        super().__init__()
        channels = previous.norm1.body.weight.numel()
        self.norm1 = copy.deepcopy(previous.norm1)
        self.norm2 = copy.deepcopy(previous.norm2)
        self.attn = HierarchicalAttention(previous.attn, channels, arm)
        expansion = (previous.ffn.project_in.out_channels // 2) / channels
        self.ffn = FeedForward(channels, expansion, previous.ffn.project_in.bias is not None)
        self.ffn.load_state_dict({k: v for k, v in previous.ffn.state_dict().items()
                                 if not k.startswith('filter.')}, strict=True)

    def forward(self, value, history):
        update, history = self.attn(self.norm1(value), history)
        value = value + update
        return value + self.ffn(self.norm2(value)), history


class EncoderStage(nn.Module):
    def __init__(self, previous, arm):
        super().__init__()
        self.blocks = nn.ModuleList(EncoderBlock(block, arm) for block in previous)

    def forward(self, value):
        history = None
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                value, history = checkpoint(block, value, history, use_reentrant=False)
            else:
                value, history = block(value, history)
        return value
