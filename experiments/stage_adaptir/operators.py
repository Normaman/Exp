"""Local restoration kernels, conditioned by current features and soft-band cues.

Unlike the old KBA addition, this operator carries the actual restoration
payload. FFT acts on 7x7 kernels, never on a presumed clean/dirty image split.
The matched dynamic arm retains location-dependent kernels and mean gain.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from experiments.adaptive_kernel.operators import apply_local_kernels
from experiments.bottleneck_afem.operators import ReceptiveFieldExpansion


class ConditionedKernel(nn.Module):
    MODES = ('native', 'flat_groups', 'shuffle_condition', 'zero_condition', 'kernel_identity')

    def __init__(self, channels, arm, kernel_size=7, row_chunk=16):
        super().__init__()
        if arm not in ('dynamic', 'spectral') or kernel_size < 3 or kernel_size % 2 != 1:
            raise ValueError('Expected dynamic/spectral and an odd kernel >=3')
        self.arm, self.kernel_size, self.row_chunk = arm, kernel_size, row_chunk
        hidden = max(8, channels // 4)
        # No extra LN of the kernel condition: retain feature scale/mean cues.
        self.condition = nn.Sequential(nn.Conv2d(2*channels, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.GELU())
        self.kernel_generator = nn.Conv2d(hidden, kernel_size**2, 1)
        self.gain_generator = nn.Conv2d(hidden, 2, 1)
        for layer in (self.kernel_generator, self.gain_generator):
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        identity = torch.zeros(kernel_size, kernel_size)
        identity[kernel_size//2, kernel_size//2] = 1
        self.register_buffer('identity_kernel', identity)
        fy = torch.fft.fftfreq(kernel_size)[:, None]
        fx = torch.fft.rfftfreq(kernel_size)[None, :]
        radius = (fy.square()+fx.square()).sqrt()
        low = (radius <= radius.max()/2).float()
        self.register_buffer('group_masks', torch.stack((low, 1-low)))
        self.audit_mode = 'native'
        self.neutral_gains = False

    def correction_kernels(self, current, guidance):
        if current.shape != guidance.shape:
            raise ValueError('Current features and aligned band condition must match')
        b, _, h, w = current.shape
        k = self.kernel_size
        with torch.autocast(device_type=current.device.type, enabled=False):
            guidance = guidance.float()
            if self.audit_mode == 'zero_condition':
                guidance = torch.zeros_like(guidance)
            elif self.audit_mode == 'shuffle_condition':
                guidance = guidance.roll((max(1,h//2), max(1,w//3)), (-2,-1))
            condition = self.condition(torch.cat((current.float(), guidance), 1))
            residual = self.kernel_generator(condition).permute(0,2,3,1).reshape(b,h,w,k,k)
            delta = self.gain_generator(condition).permute(0,2,3,1)
            # Linear gain 1+delta, initialized at 1, not a confidence or sigmoid.
            if self.neutral_gains:
                delta = delta * 0
            if self.arm == 'dynamic' or self.audit_mode == 'flat_groups':
                delta = delta.mean(-1, keepdim=True).expand_as(delta)
            response = torch.einsum('bhwn,nij->bhwij', delta, self.group_masks)
            spectrum = torch.fft.rfft2(residual, norm='ortho')
            full = torch.fft.rfft2(self.identity_kernel+residual, norm='ortho')
            correction = torch.fft.irfft2(spectrum+full*response, s=(k,k), norm='ortho')
            if self.audit_mode == 'kernel_identity':
                correction = correction * 0
            return correction

    def forward(self, value, current, guidance):
        if value.shape != current.shape:
            raise ValueError('Value and kernel condition must have equal feature shape')
        kernels = self.correction_kernels(current, guidance)
        # Exact identity kernel at initialization, but NOT old-MDTA equivalence.
        return value + apply_local_kernels(value, kernels, self.row_chunk,
                                           recompute=torch.is_grad_enabled())


class LocalAttention(nn.Module):
    """Replace MDTA Q/K mixing; reuse its trained V path and output projection."""
    def __init__(self, previous, arm):
        super().__init__()
        channels = previous.qkv.in_channels
        bias = previous.qkv.bias is not None
        self.value = nn.Conv2d(channels, channels, 1, bias=bias)
        self.value_dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels,
                                  bias=previous.qkv_dwconv.bias is not None)
        with torch.no_grad():
            self.value.weight.copy_(previous.qkv.weight[2*channels:])
            self.value_dw.weight.copy_(previous.qkv_dwconv.weight[2*channels:])
            if self.value.bias is not None:self.value.bias.copy_(previous.qkv.bias[2*channels:])
            if self.value_dw.bias is not None:self.value_dw.bias.copy_(previous.qkv_dwconv.bias[2*channels:])
        self.project_out = copy.deepcopy(previous.project_out)
        self.restore = ConditionedKernel(channels, arm)

    def forward(self, normalized, current, guidance):
        value = self.value_dw(self.value(normalized))
        return self.project_out(self.restore(value, current, guidance))


class RestorationBlock(nn.Module):
    """Original GDFN and norms; new local mixer, except the trained TKSA block."""
    def __init__(self, previous, arm, keep_tksa=False):
        super().__init__()
        self.norm1, self.norm2 = copy.deepcopy(previous.norm1), copy.deepcopy(previous.norm2)
        self.ffn = copy.deepcopy(previous.ffn)
        self.keep_tksa = keep_tksa
        self.attn = copy.deepcopy(previous.attn) if keep_tksa else LocalAttention(previous.attn, arm)

    def forward(self, feature, guidance):
        normalized = self.norm1(feature)
        delta = self.attn(normalized) if self.keep_tksa else self.attn(normalized, feature, guidance)
        feature = feature + delta
        return feature + self.ffn(self.norm2(feature))


class StageContext(nn.Module):
    """Once per stage, NOT an RFEM before every decoder block."""
    def __init__(self, channels):
        super().__init__()
        self.rfem = ReceptiveFieldExpansion(channels, depth=1)

    def forward(self, feature):
        return self.rfem(feature)
