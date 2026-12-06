"""Four directed, signed LOCAL kernel fields, not band-channel gate weights.

FFT acts on small convolution kernels. The input-image soft masks are kept
in the guide front-end; they are not redefined by these spectral gains.
"""
import torch
from torch import nn
from torch.nn import functional as F

from net.model_original import LayerNorm
from experiments.adaptive_kernel.operators import apply_local_kernels


MODES = ("native", "no_cross", "shuffle_condition", "flat_spectrum", "shuffle_gains", "bypass")


class CrossBandKernel(nn.Module):
    # Order: LL, LH (high -> low), HH, HL (low -> high).
    def __init__(self, channels, groups=4, kernel_size=3, row_chunk=8, spectral=True):
        super().__init__()
        if channels % groups or kernel_size < 3 or kernel_size % 2 != 1:
            raise ValueError("Channels divisible by groups; odd kernel >=3")
        self.channels, self.groups, self.kernel_size = channels, groups, kernel_size
        self.row_chunk, self.spectral, self.audit = row_chunk, spectral, "native"
        hidden = max(channels // 4, 24)
        self.norm = LayerNorm(3 * channels, "WithBias")
        self.condition = nn.Sequential(nn.Conv2d(3 * channels, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.GELU())
        self.kernel_head = nn.Conv2d(hidden, 4 * groups * kernel_size**2, 1)
        self.gain_head = nn.Conv2d(hidden, 4 * groups * 2, 1)
        self.value_low = nn.Conv2d(channels, channels, 1, bias=False)
        self.value_high = nn.Conv2d(channels, channels, 1, bias=False)
        self.fuse = nn.Conv2d(2 * channels, channels, 1)
        # Nonzero condition heads: the reference and spectrum paths have an
        # immediate gradient. No learnable tiny residual gamma, no double-zero.
        nn.init.normal_(self.kernel_head.weight, std=.01)
        nn.init.zeros_(self.kernel_head.bias)
        nn.init.normal_(self.gain_head.weight, std=.01)
        nn.init.zeros_(self.gain_head.bias)
        nn.init.dirac_(self.value_low.weight)
        nn.init.dirac_(self.value_high.weight)
        nn.init.zeros_(self.fuse.bias)
        with torch.no_grad():
            self.fuse.weight.zero_()
            for i in range(channels):
                self.fuse.weight[i, i, 0, 0] = .5
                self.fuse.weight[i, i + channels, 0, 0] = .5
        base = torch.zeros(4, 1, 1, 1, kernel_size, kernel_size)
        base[0, ..., kernel_size//2, kernel_size//2] = 1
        base[2, ..., kernel_size//2, kernel_size//2] = 1
        self.register_buffer("base_kernel", base)
        fy = torch.fft.fftfreq(kernel_size)[:, None]
        fx = torch.fft.rfftfreq(kernel_size)[None, :]
        radius = (fy.square() + fx.square()).sqrt()
        inner = (radius <= radius.max() / 2).float()
        self.register_buffer("spectral_groups", torch.stack((inner, 1-inner)))
        self.latest_stats = {}

    def kernel_fields(self, current, low, high):
        b, _, h, w = current.shape
        k, g = self.kernel_size, self.groups
        condition = self.condition(self.norm(torch.cat((current, low, high), 1)))
        if self.audit == "shuffle_condition":
            condition = condition.roll((max(1, h//2), max(1, w//3)), (-2, -1))
        raw = self.kernel_head(condition).float().reshape(b, 4, g, k*k, h, w)
        raw = raw.permute(0, 1, 2, 4, 5, 3).reshape(b, 4, g, h, w, k, k)
        gains = 2 * self.gain_head(condition).float().reshape(b, 4, g, 2, h, w).sigmoid()
        gains = gains.permute(0, 1, 2, 4, 5, 3)
        if self.audit == "shuffle_gains":
            gains = gains.roll((max(1, h//2), max(1, w//3)), (3, 4))
        with torch.autocast(device_type=current.device.type, enabled=False):
            kernels = raw + self.base_kernel[None]
            if self.spectral:
                if self.audit == "flat_spectrum":
                    gains = gains.mean(-1, keepdim=True).expand_as(gains)
                response = torch.einsum("bnghwf,fij->bnghwij", gains, self.spectral_groups)
                kernels = torch.fft.irfft2(torch.fft.rfft2(kernels, norm="ortho") * response,
                                          s=(k, k), norm="ortho")
            if self.audit == "no_cross":
                kernels = kernels * kernels.new_tensor([1, 0, 1, 0])[None, :, None, None, None, None, None]
        self.latest_stats = {"cross_kernel_abs": kernels[:, (1, 3)].detach().abs().mean(),
            "kernel_spatial_std": kernels.detach().std((3, 4), unbiased=False).mean(),
            "gain_spatial_std": gains.detach().std((3, 4), unbiased=False).mean(),
            "gain_group_difference": (gains[..., 0]-gains[..., 1]).detach().abs().mean()}
        return kernels

    def forward(self, current, low, high):
        if self.audit == "bypass":
            return current
        fields = self.kernel_fields(current, low, high)
        vl, vh = self.value_low(low), self.value_high(high)
        b, c, h, w = vl.shape
        g, k = self.groups, self.kernel_size
        # Grouping is across feature channels, not experts/tasks. Cross fields
        # filter the OTHER band's VALUES, not merely its scalar statistics.
        messages = []
        for index, value in enumerate((vl, vh, vh, vl)):
            grouped = value.reshape(b*g, c//g, h, w)
            kernels = fields[:, index].reshape(b*g, h, w, k, k)
            message = apply_local_kernels(grouped, kernels, self.row_chunk,
                                          recompute=torch.is_grad_enabled())
            messages.append(message.reshape(b, c, h, w))
        zl, zh = messages[0]+messages[1], messages[2]+messages[3]
        return self.fuse(torch.cat((zl, zh), 1))


class RecoveryFre(nn.Module):
    """Reuse only the trained soft-guide front-end and original outer scales."""
    def __init__(self, old, spectral=True):
        super().__init__()
        self.para1, self.para2 = old.para1, old.para2
        self.core = CrossBandKernel(self.para1.numel(), spectral=spectral)
        # Kept under guide to preserve the original fft()/shift()/unshift()
        # implementation. Remove ALL unused/old recovery parameters explicitly.
        for name in ("frequency_refine", "channel_cross_agg", "para1", "para2", "conv", "score_gen", "rate_conv"):
            if hasattr(old, name):
                delattr(old, name)
        self.guide = old

    def forward(self, image, current):
        image = F.interpolate(image, current.shape[-2:], mode="bilinear", align_corners=False)
        high, low = self.guide.fft(image)
        high = self.guide.channel_cross_l(high, current)
        low = self.guide.channel_cross_h(low, current)
        payload = self.core(current, low, high)
        return self.para1 * payload + self.para2 * current
