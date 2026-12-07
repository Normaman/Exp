"""Same V1 fields/parameters; a fixed-coordinate reference opens offset gradients.

Per band, channel and pixel, using signed coefficients a (NOT probabilities):
  U = sum_j (old_prior*1_center + a_j) * V(p+r_j+d_j)
      + m * sum_j q_j * [V(p+r_j+d_j) - V(p+r_j)].
q is uniform over valid NONCENTER anchor positions, zero if none exist.
m=0 (coupled) is V1 exactly; m=1 (decoupled) is the new parameterization.
Both arms have trainable offsets, identical parameters/fields and source output.
The reference coordinate is fixed, but reference VALUES are NOT detached.
This is a trainability experiment, not a claim of texture/rain separation.
"""
import torch
from experiments.deformable_band_fre.operators import (
    SampledFreRefine, bilinear_values, OFFSETS, CENTER, AUDITS as OLD_AUDITS,
)

ARMS = ('coupled', 'decoupled')
AUDITS = OLD_AUDITS + ('no_reparam',)


class ReparameterizedFreRefine(SampledFreRefine):
    def __init__(self, previous, arm, groups=4, row_chunk=8, max_offset=4.):
        if arm not in ARMS:
            raise ValueError(arm)
        # BOTH arms use precisely the V1 deformable condition/offset heads.
        super().__init__(previous, 'deformable', groups, row_chunk, max_offset)
        self.reparam_arm = arm
        self.register_buffer('neighbor_reference_mass', torch.tensor(float(arm == 'decoupled')))

    def _piece(self, value, prior, coefficients, offsets, start, stop):
        b, c, h, w = value.shape
        g = self.groups
        with torch.autocast(device_type=value.device.type, enabled=False):
            move = offsets[..., start:stop, :].permute(0, 1, 4, 5, 2, 3)
            y = torch.arange(start, stop, device=value.device).float()[None, None, :, None, None]
            x = torch.arange(w, device=value.device).float()[None, None, None, :, None]
            anchor_y = y + self.point_offsets[:, 0]
            anchor_x = x + self.point_offsets[:, 1]
            yy, xx = anchor_y + move[..., 0], anchor_x + move[..., 1]
            packed = value.float().reshape(b, g, c // g, h, w)
            samples = bilinear_values(packed, yy, xx)
            # Fixed anchors need ONE integer gather, not four bilinear reads.
            # Their feature gradients remain: at d=0 the extra value Jacobians
            # cancel, avoiding a spurious gradient into the existing backbone.
            index = (anchor_y.clamp(0,h-1).long()*w + anchor_x.clamp(0,w-1).long()).expand_as(yy)
            index = index.flatten(2).unsqueeze(2).expand(-1,-1,c//g,-1)
            fixed = packed.flatten(-2).gather(-1,index).reshape_as(samples)
            valid = ((anchor_y >= 0) & (anchor_y < h) & (anchor_x >= 0) & (anchor_x < w))
            valid = valid & (self.center_mask == 0)
            q = valid.float() / valid.sum(-1, keepdim=True).clamp_min(1)
            mass = self.neighbor_reference_mass * (self.audit_mode != 'no_reparam')
            # Subtract samples BEFORE summation for exactly zero initial delta.
            correction = (samples - fixed) * q.unsqueeze(2) * mass
            delta = coefficients[..., start:stop, :].permute(0, 1, 3, 4, 2).unsqueeze(2)
            center_prior = prior.float().expand(b, c, h, w)[..., start:stop, :].reshape(
                b, g, c // g, stop - start, w)
            weights = delta + center_prior[..., None] * self.center_mask
            # Keep V1 reduction order in the base, including coupled arithmetic.
            return ((samples * weights).sum(-1) + correction.sum(-1)).reshape(b, c, stop-start, w)

    def forward(self, current, low, high):
        if self.audit_mode not in AUDITS:
            raise ValueError(self.audit_mode)
        output = super().forward(current, low, high)
        if self.collect_diagnostics:
            with torch.no_grad():
                _, offsets = self.sampling(current, low, high, self.audit_mode, True)
                neighbors = offsets[:, :, :, [j for j in range(len(OFFSETS)) if j != CENTER]]
                self.latest_stats.update(
                    neighbor_offset_absmean=neighbors.abs().mean(),
                    neighbor_offset_spatial_std=neighbors.std((-2, -1), unbiased=False).mean(),
                    neighbor_reference_mass=self.neighbor_reference_mass.detach())
        return output


def field_gradient_summary(core):
    """Inspect center/noncenter readout gradients separately, not just full norm."""
    result = {}
    for name in ('coefficient_head', 'offset_head'):
        head = getattr(core.sampling, name)
        for field in ('weight', 'bias'):
            grad = getattr(head, field).grad
            if grad is None:
                result[name+'_'+field+'_missing'] = True
                continue
            shape = (2, core.groups, len(OFFSETS))
            if name == 'offset_head':
                shape += (2,)
            grad = grad.float().reshape(*shape, -1)
            result[name+'_'+field+'_center_norm'] = float(grad[:, :, CENTER].norm())
            result[name+'_'+field+'_neighbor_norm'] = float(
                grad[:, :, [j for j in range(len(OFFSETS)) if j != CENTER]].norm())
    return result
