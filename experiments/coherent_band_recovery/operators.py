"""Joint geometric references, band-specific values, centered spatial updates.

Haar and polyphase are matched 2x2 invertible representations, NOT a semantic
rain/texture separation. No task label, GT, optimizer, or known-clean feature
is consumed. A centered operator is initially neutral, but its score head has
a nonzero first-backward Jacobian through nonzero restoration values.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
import torch.nn.functional as F

from experiments.local_band_transfer_v2.operators import (
    LocalCrossBandRefine, haar_analysis, haar_synthesis,
)

BASES = ("haar", "polyphase")
AUDITS = ("native", "fixed_weights", "no_condition", "shuffle_condition", "shuffle_weights")
OFFSETS = ((0, 0),) + tuple((dy*d, dx*d) for d in (1, 2)
    for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))


def analysis(x, basis):
    if basis not in BASES:
        raise ValueError(basis)
    if basis == "haar":
        return haar_analysis(x)
    h, w = x.shape[-2:]
    x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
    return (x[..., 0::2, 0::2], x[..., 0::2, 1::2],
            x[..., 1::2, 0::2], x[..., 1::2, 1::2]), (h, w)


def synthesis(bands, size, basis):
    if basis not in BASES:
        raise ValueError(basis)
    if basis == "haar":
        return haar_synthesis(bands, size)
    a, b, c, d = bands
    out = a.new_empty((*a.shape[:-2], 2*a.shape[-2], 2*a.shape[-1]))
    out[..., 0::2, 0::2], out[..., 0::2, 1::2] = a, b
    out[..., 1::2, 0::2], out[..., 1::2, 1::2] = c, d
    return out[..., :size[0], :size[1]]


class NoMessageCorrection(nn.Module):
    """Copy the trained V2 function WITH messages=0; remove dead prompt/gates.

    This does NOT copy the native V2 function exactly. The omitted message
    contribution was tiny in the epoch61 audit, but migration must be checked
    for each actual checkpoint. No teacher/function-fitting loop is hidden.
    """
    def __init__(self, source):
        super().__init__()
        if not isinstance(source, LocalCrossBandRefine):
            raise TypeError("Requires an actual V2 operator")
        self.guide_encoder = copy.deepcopy(source.guide_encoder)
        self.band_embedding = nn.Parameter(source.band_embedding.detach().clone())
        self.update_scale = nn.Parameter(source.update_scale.detach().clone())
        self.band_update = copy.deepcopy(source.band_update)
        first = source.band_update[0]
        c = source.band_embedding.shape[2]
        replacement = nn.Conv2d(2*c, first.out_channels, 1, bias=first.bias is not None,
                               device=first.weight.device, dtype=first.weight.dtype)
        with torch.no_grad():
            replacement.weight.copy_(torch.cat((first.weight[:, :c], first.weight[:, 2*c:]), 1))
            if first.bias is not None:
                replacement.bias.copy_(first.bias)
        self.band_update[0] = replacement

    def forward(self, low, high, current):
        values, size = haar_analysis(current)
        guide = self.guide_encoder(torch.cat((low, high), 1))
        guides, _ = haar_analysis(guide)
        b, c, h, w = values[0].shape
        targets = torch.stack(values, 1) + self.band_embedding
        inputs = torch.cat((targets.reshape(b*4, c, h, w),
                            torch.stack(guides, 1).reshape(b*4, c, h, w)), 1)
        updates = self.band_update(inputs).reshape(b, 4, c, h, w)
        correction = self.update_scale * haar_synthesis(tuple(updates.unbind(1)), size)
        return current + correction, guide


class BandSpatialRecovery(nn.Module):
    """Condition selects same-band spatial VALUES, not other-band coefficients.

    One reference distribution per head is shared across four aligned bands.
    Different nonlinear value transforms avoid reducing the entire mechanism
    to a common linear 2x2-cell average that commutes with Haar synthesis.
    Polyphase remains necessary as a capacity/representation control.

    Delta_b = sum_offset (A(C)-A_prior) * V_b(Z_b at offset).
    The signed, zero-sum difference permits both smoothing and enhancement;
    this is NOT a guarantee of texture protection or useful reference choices.
    """
    def __init__(self, dim, *, basis="haar", heads=4, width=16, row_chunk=8):
        super().__init__()
        if basis not in BASES or dim % heads or min(dim, width, row_chunk) < 1:
            raise ValueError("Invalid basis/dim/head/chunk")
        self.basis, self.dim, self.heads, self.row_chunk = basis, dim, heads, row_chunk
        self.state_descriptor = nn.Sequential(nn.Conv2d(4*dim+8, width, 1, bias=False), nn.GELU())
        self.guide_descriptor = nn.Sequential(nn.Conv2d(4*dim+8, width, 1, bias=False), nn.GELU())
        self.score = nn.Sequential(nn.Conv2d(6*width, width, 1), nn.GELU(),
                                   nn.Conv2d(width, heads, 1, bias=False))
        # Only the score readout is zero; values and direct writeback are NOT.
        nn.init.zeros_(self.score[-1].weight)
        self.values = nn.ModuleList([nn.Conv2d(dim, dim, 3, padding=1,
            padding_mode="replicate", groups=dim, bias=False) for _ in range(4)])
        for value in self.values:
            nn.init.normal_(value.weight, std=.02)
        self.audit = "native"
        self.latest_stats = {}

    @staticmethod
    def descriptor_input(bands):
        fields, moments = [], []
        for band in bands:
            mean = band.mean(1, keepdim=True)
            var = band.var(1, keepdim=True, unbiased=False)
            fields.append((band-mean) * (var+1e-5).rsqrt())
            moments.extend((mean, (var+1e-5).sqrt()))
        return torch.cat((*fields, *moments), 1)

    @staticmethod
    def _neighbors(padded, start, stop, width):
        return torch.stack([padded[..., start+2+dy:stop+2+dy, 2+dx:2+dx+width]
                            for dy, dx in OFFSETS], 1)

    def probabilities(self, state, guide):
        if self.audit not in AUDITS:
            raise ValueError(self.audit)
        if self.audit == "no_condition":
            guide = torch.zeros_like(guide)
        elif self.audit == "shuffle_condition":
            guide = guide.roll((max(1, guide.shape[-2]//2), max(1, guide.shape[-1]//2)), (-2, -1))
        b, d, h, w = state.shape
        sp = F.pad(state, (2,)*4, mode="replicate")
        gp = F.pad(guide, (2,)*4, mode="replicate")
        valid = F.pad(state.new_ones((1,1,h,w)), (2,)*4)
        probabilities, priors, masks = [], [], []
        for start in range(0, h, self.row_chunk):
            stop = min(h, start+self.row_chunk)
            sn = self._neighbors(sp, start, stop, w)
            gn = self._neighbors(gp, start, stop, w)
            st = state[..., start:stop, :].unsqueeze(1).expand_as(sn)
            gt = guide[..., start:stop, :].unsqueeze(1).expand_as(gn)
            paired = torch.cat((st, sn, (st-sn).abs(), gt, gn, (gt-gn).abs()), 2)
            scores = self.score(paired.reshape(b*len(OFFSETS), 6*d, stop-start, w))
            scores = scores.reshape(b, len(OFFSETS), self.heads, stop-start, w).transpose(1, 2).float()
            mask = self._neighbors(valid, start, stop, w)[:, :, 0].unsqueeze(1) > 0
            bias = scores.new_zeros((1,1,len(OFFSETS),1,1))
            bias[:, :, 0] = math.log(len(OFFSETS)-1)  # interior prior: 1/2 self, 1/2 neighbors
            prior = bias.expand(1,1,len(OFFSETS),stop-start,w).masked_fill(~mask, -torch.inf).softmax(2)
            probability = (scores+bias).masked_fill(~mask, -torch.inf).softmax(2)
            probabilities.append(probability); priors.append(prior); masks.append(mask)
        probability, prior = torch.cat(probabilities, -2), torch.cat(priors, -2)
        if self.audit == "fixed_weights":
            probability = prior.expand_as(probability)
        elif self.audit == "shuffle_weights":
            probability = probability.roll((max(1,h//2),max(1,w//2)), (-2,-1))
            probability = probability * torch.cat(masks, -2)
            probability = probability / probability.sum(2, keepdim=True).clamp_min(1e-12)
        return probability, prior

    def forward(self, current, guide):
        bands, size = analysis(current, self.basis)
        guides, _ = analysis(guide, self.basis)
        state = self.state_descriptor(self.descriptor_input(bands))
        context = self.guide_descriptor(self.descriptor_input(guides))
        probability, prior = self.probabilities(state, context)
        difference = probability-prior
        # Chunk only the large VALUE neighborhoods; do not materialize B*4*C*K*H*W.
        values = torch.stack([z+op(F.gelu(z)) for z, op in zip(bands, self.values)], 1)
        b, _, c, h, w = values.shape
        padded = F.pad(values.reshape(b,4*c,h,w), (2,)*4, mode="replicate")
        pieces = []
        for start in range(0, h, self.row_chunk):
            stop = min(h,start+self.row_chunk)
            neighbors = self._neighbors(padded,start,stop,w).reshape(
                b,len(OFFSETS),4,self.heads,c//self.heads,stop-start,w)
            weights = difference[..., start:stop, :].transpose(1,2)[:, :, None, :, None]
            update = (neighbors.float()*weights).sum(1).reshape(b,4,c,stop-start,w)
            pieces.append(update)
        updates = torch.cat(pieces, -2).to(current.dtype)
        innovation = synthesis(tuple(updates.unbind(1)), size, self.basis)
        with torch.no_grad():
            self.latest_stats = dict(
                self_reference_mass=probability[:, :, 0].mean().detach(),
                reference_spatial_std=probability.std((-2,-1),unbiased=False).mean().detach(),
                probability_change=(difference.square().mean().sqrt()).detach(),
                innovation_rms=innovation.float().square().mean().sqrt().detach())
        return innovation
