"""Haar coding + nonlinear coefficient restoration + group support recovery.

GroupCDL-inspired approximate group shrinkage, NOT official GroupCDL/CircAtt.
References select ENERGY support, never a weighted average of signed values.
The graph is input-adaptive but NONPARAMETRIC and stop-gradient. It is NOT
supervised clean structure, a degradation mask, or semantic texture grouping.
"""
import copy

import torch
from torch import nn
import torch.nn.functional as F

from experiments.wavelet_proximal.operators import (
    ProximalCore as PointwiseCore, TiedDictionary, pack_bands, unpack_bands,
    soft_threshold, haar_analysis, haar_synthesis,
)

ARMS = ('pointwise', 'nonlinear', 'group')
AUDITS = ('native', 'identity_groups', 'uniform_groups', 'shuffle_groups',
          'no_nonlinear', 'no_shrink', 'one_step', 'no_feedback',
          'identity_restorer', 'bypass_fre')
DEPTH = 2
# One sliding, overlapping candidate set; NOT disjoint windows or all-image NN.
OFFSETS = tuple((dy, dx) for dy in (-4, -1, 0, 1, 4) for dx in (-4, -1, 0, 1, 4))
RADIUS = 4
SELF = OFFSETS.index((0, 0))


def shifted(padded, dy, dx, h, w):
    return padded[..., RADIUS+dy:RADIUS+dy+h, RADIUS+dx:RADIUS+dx+w]


class CoefficientRestorer(nn.Module):
    """Same ordinary nonlinear restorer in nonlinear and group arms.

    Full code width, group-local channel mixing, DW3x3 neighborhood. A fixed
    .1 residual factor (not a trainable near-zero gamma); NONZERO final weights
    give interior layers gradients immediately when enabled. No RGB head.
    """
    def __init__(self, channels, groups):
        super().__init__()
        width = 4 * channels
        self.groups = groups
        self.body = nn.Sequential(
            nn.Conv2d(2*width, width, 1, groups=groups), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width), nn.GELU(),
            nn.Conv2d(width, width, 1, groups=groups))

    def forward(self, proposal, observed):
        b, c, h, w = proposal.shape
        g = self.groups
        with torch.no_grad():
            scale = observed.detach().reshape(b, g, -1, h, w).square().mean(2, keepdim=True).add(1e-6).sqrt()
        # Interleave inputs PER group, not cat all U then all Z across groups.
        normalized = torch.cat((proposal.reshape(b,g,-1,h,w)/scale,
                                observed.reshape(b,g,-1,h,w)/scale), 2).flatten(1,2)
        correction = .1 * self.body(normalized).reshape(b,g,-1,h,w) * scale
        correction = correction.flatten(1,2)
        return proposal + correction, correction


@torch.no_grad()
def group_weights(observed, groups, mode='native'):
    """Fixed compatibility: local structure + level + relative scale.

    All computed from current feature bands; no GT/task/noise-level input.
    Stop-gradient prevents a second hidden matching-loss route. Similar rain
    can still be matched. No claim that the selected peers are clean.
    Invalid coordinates have exactly zero weight; no cyclic image wrap.
    """
    b, _, h, w = observed.shape
    z = observed.detach().float().reshape(b, groups, -1, h, w)
    mean = F.avg_pool2d(observed.detach().float(), 3, 1, 1, count_include_pad=False).reshape_as(z)
    scale = z.square().mean(2, keepdim=True).add(1e-4).sqrt()
    structure = (z - mean) / scale
    pad = lambda x:F.pad(x.flatten(1,2), (RADIUS,)*4, mode='replicate').reshape(
        b, groups, -1, h+2*RADIUS, w+2*RADIUS)
    pm, ps, pt = pad(mean), pad(scale), pad(structure)
    yy, xx = torch.meshgrid(torch.arange(h, device=z.device), torch.arange(w, device=z.device), indexing='ij')
    logits, masks = [], []
    for dy, dx in OFFSETS:
        other_scale = shifted(ps, dy, dx, h, w)
        distance = (structure - shifted(pt, dy, dx, h, w)).square().mean(2)
        level = (mean - shifted(pm, dy, dx, h, w)).square().mean(2)
        level = level / (scale.square()+other_scale.square()).squeeze(2).clamp_min(1e-4)
        contrast = (scale.log()-other_scale.log()).square().squeeze(2)
        logits.append(-(distance + level + .25*contrast))
        masks.append((yy+dy>=0)&(yy+dy<h)&(xx+dx>=0)&(xx+dx<w)&((dy,dx)!=(0,0)))
    valid = torch.stack(masks)[None,None].expand(b,groups,-1,-1,-1).clone()
    # At 1x1 no nonself peer exists; exact self fallback instead of NaNs.
    valid[:,:,SELF] = ~valid.any(2)
    scores = torch.stack(logits, 2)
    if mode == 'identity_groups':
        valid.zero_(); valid[:,:,SELF] = True
    if mode == 'uniform_groups':
        scores.zero_()
    weights = scores.masked_fill(~valid, -torch.inf).softmax(2)
    if mode == 'shuffle_groups':
        weights = weights.roll((max(1,h//2), max(1,w//3)), (-2,-1)) * valid
        # Roll can leave no allowed peer mass at an edge; retain native there.
        total = weights.sum(2,keepdim=True)
        fallback = scores.masked_fill(~valid,-torch.inf).softmax(2)
        weights = torch.where(total>1e-12,weights/total.clamp_min(1e-12),fallback)
    return weights, valid


def group_shrink(proposal, threshold, weights, groups):
    """Approximate overlapping-group prior; NOT a guaranteed exact prox.

    xi^2 = .5 * |u_center|^2 + .5 * sum_q w_pq |u_q|^2.
    a_p = u_p * relu(1 - tau_p/xi_p).
    No signed value averaging: each coordinate retains its own sign. This is
    NOT a statement about physical image/Fourier phase preservation.
    Self-only weights reduce algebraically to ordinary soft-thresholding.
    """
    b, c, h, w = proposal.shape
    square = proposal.reshape(b, groups, -1, h, w).square()
    padded = F.pad(square.flatten(1,2), (RADIUS,)*4, mode='replicate').reshape(
        b, groups, -1, h+2*RADIUS, w+2*RADIUS)
    energy = torch.zeros_like(square)
    for k, (dy,dx) in enumerate(OFFSETS):
        energy = energy + weights[:,:,k,None] * shifted(padded,dy,dx,h,w)
    energy = (.5*square+.5*energy).flatten(1,2)
    # Clamp BEFORE sqrt: finite derivative even for an exactly zero code.
    denominator = energy.clamp_min(1e-12).sqrt()
    return proposal * F.relu(1-threshold/denominator), denominator


class GroupPriorCore(PointwiseCore):
    def __init__(self, channels, arm='group', depth=DEPTH):
        if arm not in ARMS:
            raise ValueError(arm)
        # Reuse the UNMODIFIED, hash-pinned tied dictionary/threshold recipe.
        super().__init__(channels, arm='conditional', depth=depth)
        self.arm = arm
        self.priors = nn.ModuleList(CoefficientRestorer(channels,self.dictionary.groups) for _ in range(depth))

    def forward(self, current):
        if self.audit_mode not in AUDITS:
            raise ValueError(self.audit_mode)
        if self.audit_mode == 'identity_restorer':
            self.latest_stats = {}
            return current
        with torch.autocast(device_type=current.device.type,enabled=False):
            bands,size = haar_analysis(current.float())
            observed = pack_bands(bands)
            lambdas,modulation = self._thresholds(observed)
            bound = self.dictionary.lipschitz_bound()
            steps = .99*self.step_logits.sigmoid()/bound[None]
            steps = steps.repeat_interleave(self.dictionary.width,1)[:,None,:,None,None]
            use_nonlinear = self.arm!='pointwise' and not self.fitting and self.audit_mode!='no_nonlinear'
            use_group = self.arm=='group' and not self.fitting and self.audit_mode!='identity_groups'
            weights = valid = None
            if use_group:
                weights,valid = group_weights(observed,self.dictionary.groups,self.audit_mode)
            codes = torch.zeros_like(observed)
            errors,thresholds,zeros,nonlinear_changes,support_changes = [],[],[],[],[]
            count = 1 if self.audit_mode=='one_step' else self.depth
            for index in range(count):
                residual = observed-self.dictionary.synthesis(codes)
                gradient = self.dictionary.analysis(residual)
                if self.audit_mode=='no_feedback' and index>0:
                    gradient = gradient*0.
                proposal = codes+steps[index]*gradient
                correction = torch.zeros_like(proposal)
                if use_nonlinear:
                    proposal,correction = self.priors[index](proposal,observed)
                threshold = steps[index]*lambdas[index]
                pointwise = soft_threshold(proposal,threshold)
                codes = group_shrink(proposal,threshold,weights,self.dictionary.groups)[0] if use_group else pointwise
                if self.collect_diagnostics:
                    with torch.no_grad():
                        errors.append((observed-self.dictionary.synthesis(codes)).square().mean().sqrt())
                        thresholds.append(threshold.mean());zeros.append((codes==0).float().mean())
                        nonlinear_changes.append(correction.square().mean().sqrt())
                        support_changes.append((codes-pointwise).square().mean().sqrt())
            restored = self.dictionary.synthesis(codes)
            if self.collect_diagnostics:
                with torch.no_grad():
                    rms = observed.square().mean().sqrt().clamp_min(1e-6)
                    self.latest_stats = dict(
                        first_residual_rms=errors[0], reconstruction_residual_rms=errors[-1],
                        relative_reconstruction_residual=errors[-1]/rms,
                        threshold_mean=torch.stack(thresholds).mean(), zero_code_fraction=torch.stack(zeros).mean(),
                        nonlinear_update_rms=torch.stack(nonlinear_changes).mean(),
                        group_vs_pointwise_rms=torch.stack(support_changes).mean(),
                        condition_spatial_std=modulation.std((-2,-1),unbiased=False).mean(),
                        band_update_rms=(restored-observed).square().mean().sqrt(),
                        step_min=steps.min(),step_max=steps.max(),dictionary_bound_max=bound.max())
                    if weights is not None:
                        self.latest_stats.update(
                            group_nonself_mass=1-weights[:,:,SELF].mean(),
                            group_effective_neighbors=weights.square().sum(2).clamp_min(1e-8).reciprocal().mean(),
                            invalid_group_mass=(weights*(~valid)).sum(2).mean())
            return haar_synthesis(unpack_bands(restored),size).to(current.dtype)


class RecoveryFre(nn.Module):
    def __init__(self, old, arm):
        super().__init__()
        self.para1 = nn.Parameter(old.para1.detach().clone())
        self.para2 = nn.Parameter(old.para2.detach().clone())
        self.core = GroupPriorCore(self.para1.numel(),arm)
        self.output = copy.deepcopy(old.frequency_refine.proj)

    def forward(self,image,current):
        del image
        if self.core.audit_mode=='bypass_fre':return current
        return self.para1*self.output(self.core(current))+self.para2*current
