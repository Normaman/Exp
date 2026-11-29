import copy
import torch
from torch import nn
import torch.nn.functional as F


class BandWindowAttention(nn.Module):
    """Shared spatial attention, with explicit same/other-band key selection.

    Low/high maps remain distinct. Windows and shifts use the same coordinates
    for both bands. Padding and cyclic-wrap boundaries cannot supply keys.
    This adapts LDT's band masks, not its Dformer or attention-map FFT.
    """
    def __init__(self, channels, heads, window=8, shift=0, cross=False):
        super().__init__()
        self.channels, self.heads, self.window, self.shift = channels, heads, window, shift
        self.cross = cross
        self.inner = max(heads, (channels // 4 // heads) * heads)
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * self.inner)
        self.project = nn.Linear(self.inner, channels)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.relative_bias = nn.Parameter(torch.zeros(heads, (2 * window - 1) ** 2))
        xy = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing='ij')).flatten(1)
        delta = xy[:, :, None] - xy[:, None, :] + window - 1
        self.register_buffer('relative_index', delta[0] * (2 * window - 1) + delta[1], persistent=False)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def _partition(self, x):
        b, bands, h, w, c = x.shape
        n = self.window
        return x.reshape(b, bands, h // n, n, w // n, n, c).permute(0, 2, 4, 1, 3, 5, 6).reshape(-1, bands, n*n, c)

    def _unpartition(self, x, batch, height, width):
        n = self.window
        return x.reshape(batch, height//n, width//n, 2, n, n, self.channels).permute(0, 3, 1, 4, 2, 5, 6).reshape(batch, 2, height, width, self.channels)

    def _allowed(self, height, width, padded_h, padded_w, device):
        n, s = self.window, self.shift
        valid = torch.zeros(1, 1, padded_h, padded_w, 1, device=device, dtype=torch.bool)
        valid[:, :, :height, :width] = True
        if s:
            valid = torch.roll(valid, (-s, -s), (2, 3))
        keys = self._partition(valid)[:, 0, :, 0]
        region = torch.zeros(1, 1, padded_h, padded_w, 1, device=device, dtype=torch.long)
        if s:
            count = 0
            for hs in (slice(0, -n), slice(-n, -s), slice(-s, None)):
                for ws in (slice(0, -n), slice(-n, -s), slice(-s, None)):
                    region[:, :, hs, ws] = count
                    count += 1
        r = self._partition(region)[:, 0, :, 0]
        allowed = (r[:, :, None] == r[:, None, :]) & keys[:, None, :]
        # Only padded queries can have no allowed key. A self fallback keeps
        # their softmax finite; their outputs are discarded after unpadding.
        empty = ~allowed.any(-1, keepdim=True)
        return allowed | (empty & torch.eye(n*n, device=device, dtype=torch.bool)[None])

    def forward(self, bands, mode='native'):
        b, two, c, h, w = bands.shape
        if two != 2 or c != self.channels:
            raise ValueError('Expected paired low/high maps: B,2,C,H,W')
        n, s = self.window, self.shift
        ph, pw = (h+n-1)//n*n, (w+n-1)//n*n
        x = F.pad(bands, (0, pw-w, 0, ph-h)).permute(0, 1, 3, 4, 2)
        x = self.norm(x)
        reference = torch.roll(x, (max(1, h//2), max(1, w//2)), (2, 3)) if mode == 'shuffle_reference' else x
        if s:
            x = torch.roll(x, (-s, -s), (2, 3))
            reference = torch.roll(reference, (-s, -s), (2, 3))
        tokens = self._partition(x)
        split = lambda t: self.qkv(t).reshape(t.shape[0], 2, n*n, 3, self.heads, self.inner//self.heads).permute(3, 0, 1, 4, 2, 5)
        q, k, v = split(tokens).unbind(0)
        if mode == 'shuffle_reference':
            _, k, v = split(self._partition(reference)).unbind(0)
        if self.cross:
            k, v = k.flip(1), v.flip(1)
        with torch.autocast(device_type=bands.device.type, enabled=False):
            logits = (F.normalize(q.float(), dim=-1) @ F.normalize(k.float(), dim=-1).transpose(-2, -1)) * self.temperature.float()
            logits = logits + self.relative_bias.float()[:, self.relative_index][None, None]
            if mode == 'uniform_attention':
                logits = torch.zeros_like(logits)
            allowed = self._allowed(h, w, ph, pw, bands.device).repeat(b, 1, 1)
            weights = logits.masked_fill(~allowed[:, None, None], float('-inf')).softmax(-1)
        out = (weights.to(v.dtype) @ v).transpose(2, 3).reshape(tokens.shape[0], 2, n*n, self.inner)
        out = self._unpartition(self.project(out), b, ph, pw)
        if s:
            out = torch.roll(out, (s, s), (2, 3))
        if mode in ('no_low_to_high', 'no_high_to_low'):
            # Query band0 receives high->low; query band1 receives low->high.
            gate = out.new_tensor([1., 0.] if mode == 'no_low_to_high' else [0., 1.])
            out = out * gate[None, :, None, None, None]
        return bands + out[:, :, :h, :w].permute(0, 1, 4, 2, 3)


class BandRefine(nn.Module):
    """Replace global cross-band gates by same/other-band spatial aggregation."""
    def __init__(self, legacy, heads, cross):
        super().__init__()
        self.legacy = legacy.requires_grad_(False)
        channels = legacy.proj.in_channels
        self.intra = BandWindowAttention(channels, heads)
        self.exchange = BandWindowAttention(channels, heads, shift=4, cross=cross)
        self.proj = copy.deepcopy(legacy.proj).requires_grad_(True)
        self.progress, self.audit_mode = 0., 'native'

    def forward(self, low, high):
        if self.progress == 0. or self.audit_mode == 'legacy':
            return self.legacy(low, high)
        pair = self.intra(torch.stack((low, high), 1))
        if self.audit_mode != 'no_exchange':
            pair = self.exchange(pair, self.audit_mode)
        # Neutral 1/2 scaling avoids doubling the inherited projection input.
        # It approximates neither the learned gates nor a clean-frequency target.
        refined = self.proj(pair.mean(1))
        if self.progress < 1.:
            refined = (1-self.progress)*self.legacy(low, high) + self.progress*refined
        return refined
