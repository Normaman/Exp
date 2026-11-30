"""Order-aware cross-frequency interaction inside AdaIR's FreRefine.

The original FreRefine mapping is retained as a pretrained anchor. A
zero-initialized residual then lets a bidirectional sequence mixer couple
Fourier coefficients in either raster or low-to-high zigzag order. The model
uses the same fixed, non-empty soft-band carrier in every arm; thus the
experiment isolates frequency-order interaction from band-cutoff changes.

This is a lightweight hypothesis test inspired by FourierMamba, not an exact
FourierMamba reproduction: the selective SSM is replaced by a standard PyTorch
GRU so the study has no mamba_ssm/CUDA-extension dependency.
"""
from functools import lru_cache
import math

import torch
from torch import nn

from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR


ARMS = ("control", "raster", "zigzag")
VERSION = 1
MARKERS = ("_fourier_order_arm", "_fourier_order_version")
ORDERS = ("zigzag", "raster", "shuffle")


@lru_cache(maxsize=64)
def _order_indices(height, width, mode):
    """Return a stable permutation of fftshifted 2-D frequency coordinates."""
    if mode == "raster":
        return tuple(range(height * width))
    if mode == "shuffle":
        generator = torch.Generator().manual_seed(9173 + height * 31 + width)
        return tuple(torch.randperm(height * width, generator=generator).tolist())
    if mode != "zigzag":
        raise ValueError(f"Unknown Fourier scan order: {mode}")

    # The spectrum is fftshifted, so DC is at the center. Sort by radial
    # frequency and alternate angular traversal to form a low-to-high zigzag.
    cy, cx = height // 2, width // 2
    coords = []
    for y in range(height):
        fy = (y - cy) / max(height, 1)
        for x in range(width):
            fx = (x - cx) / max(width, 1)
            radius = math.hypot(fy, fx)
            angle = math.atan2(fy, fx)
            coords.append((radius, angle, y * width + x))
    coords.sort(key=lambda item: (round(item[0], 12), item[1], item[2]))
    ordered, start = [], 0
    while start < len(coords):
        radius = round(coords[start][0], 12)
        end = start + 1
        while end < len(coords) and round(coords[end][0], 12) == radius:
            end += 1
        ring = coords[start:end]
        if len(ordered) and (len(ordered) % 2):
            ring.reverse()
        ordered.extend(item[2] for item in ring)
        start = end
    return tuple(ordered)


class FourierOrderMixer(nn.Module):
    """Bidirectional sequence mixing across ordered complex Fourier bins."""
    def __init__(self, channels, hidden=16, order="zigzag"):
        super().__init__()
        if order not in ORDERS:
            raise ValueError(order)
        self.channels = int(channels)
        self.hidden = int(hidden)
        self.order = order
        self.intervention = "native"
        self.scan = nn.GRU(2 * channels, hidden, batch_first=True,
                           bidirectional=True)
        self.project = nn.Linear(2 * hidden, 2 * channels)
        self.latest_stats = {}

    def _permutation(self, h, w, device):
        mode = self.order if self.intervention == "native" else self.intervention
        return torch.tensor(_order_indices(h, w, mode), device=device, dtype=torch.long)

    @staticmethod
    def _hermitian_projection(spectrum):
        # Pairs coefficient (u,v) with (-u,-v), enforcing a real inverse FFT.
        partner = torch.roll(torch.flip(spectrum, dims=(-2, -1)), shifts=(1, 1), dims=(-2, -1))
        return 0.5 * (spectrum + partner.conj())

    def forward(self, feature):
        b, c, h, w = feature.shape
        if c != self.channels:
            raise ValueError(f"Expected {self.channels} channels, got {c}")
        with torch.autocast(device_type=feature.device.type, enabled=False):
            spectrum = torch.fft.fftshift(
                torch.fft.fft2(feature.float(), norm="ortho"), dim=(-2, -1))
            permutation = self._permutation(h, w, feature.device)
            # Tokens retain all channels and both complex components. No band
            # pooling or coefficient truncation is performed.
            tokens = torch.cat((spectrum.real, spectrum.imag), dim=1)
            tokens = tokens.flatten(2).index_select(2, permutation).transpose(1, 2)
        # Respect the trainer's mixed-precision context for the learned scan;
        # FFT/IFFT themselves remain FP32 for stable complex arithmetic.
        mixed, _ = self.scan(tokens)
        delta = self.project(mixed).transpose(1, 2).float()
        with torch.autocast(device_type=feature.device.type, enabled=False):
            inverse = torch.argsort(permutation)
            delta = delta.index_select(2, inverse).reshape(b, 2 * c, h, w)
            delta_spectrum = torch.complex(delta[:, :c], delta[:, c:])
            delta_spectrum = self._hermitian_projection(delta_spectrum)
            spatial_delta = torch.fft.ifft2(
                torch.fft.ifftshift(delta_spectrum, dim=(-2, -1)), norm="ortho").real
        with torch.no_grad():
            self.latest_stats = {
                "scan_delta_rms": spatial_delta.square().mean().sqrt().detach(),
                "input_rms": feature.float().square().mean().sqrt().detach(),
            }
        return spatial_delta.to(feature.dtype)


class OrderAwareFreRefine(nn.Module):
    """Replace FreRefine with a pretrained-anchor plus spectral-order update."""
    def __init__(self, previous, order):
        super().__init__()
        self.SpatialGate = previous.SpatialGate
        self.ChannelGate = previous.ChannelGate
        self.proj = previous.proj
        channels = self.proj.in_channels
        self.frequency_scan = FourierOrderMixer(channels, hidden=16, order=order)
        # At step zero this replacement is exactly the pretrained FreRefine.
        self.scan_gain = nn.Parameter(torch.zeros(()))

    def forward(self, low, high):
        spatial = self.SpatialGate(high)
        channel = self.ChannelGate(low)
        base = low * spatial + high * channel
        corrected = base + self.scan_gain * self.frequency_scan(base)
        return self.proj(corrected)


class AdaIR(FrequencyAdaIR):
    """Shared fixed-soft-band carrier with control/raster/zigzag Fre arms."""
    def __init__(self, *args, configuration="fourier_order_zigzag", **kwargs):
        arm = configuration.removeprefix("fourier_order_")
        if arm not in ARMS:
            raise ValueError(f"configuration must be one of fourier_order_{ARMS}")
        # All arms use the same fixed nonempty soft masks and pretrained
        # original AdaIR weights. This prevents empty-mask behavior from
        # becoming a confound in the frequency-interaction comparison.
        super().__init__(*args, configuration="frequency_fixed", **kwargs)
        self.fourier_order_arm = arm
        if arm != "control":
            order = arm
            for level in (1, 2, 3):
                fre = getattr(self, f"fre{level}")
                previous = fre.frequency_refine
                replacement = OrderAwareFreRefine(previous, order)
                setattr(fre, "frequency_refine", replacement)
        self.register_buffer(MARKERS[0], torch.tensor(ARMS.index(arm)))
        self.register_buffer(MARKERS[1], torch.tensor(VERSION))

    def is_adapter_parameter(self, name):
        return (super().is_adapter_parameter(name) or
                ".frequency_refine.frequency_scan." in name or
                ".frequency_refine.scan_gain" in name)

    def is_permanently_frozen_parameter(self, name):
        return ".band_cutoff." in name

    def allowed_missing_from_original(self):
        return (MARKERS + tuple(f"fre{i}.band_cutoff." for i in (1, 2, 3)) +
                tuple(f"fre{i}.frequency_refine.frequency_scan." for i in (1, 2, 3)) +
                tuple(f"fre{i}.frequency_refine.scan_gain" for i in (1, 2, 3)))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        if MARKERS[0] in state:
            if int(state[MARKERS[0]]) != ARMS.index(self.fourier_order_arm):
                raise RuntimeError("Fourier-order checkpoint arm mismatch")
            if int(state[MARKERS[1]]) != VERSION or set(state) != set(self.state_dict()):
                raise RuntimeError("Incomplete or incompatible Fourier-order checkpoint")
        elif strict:
            raise RuntimeError("Official initialization must use strict=False")
        return super().load_state_dict(state, strict=strict, assign=assign)

    def set_frequency_order_intervention(self, mode):
        if mode not in ("native", *ORDERS):
            raise ValueError(mode)
        for level in (1, 2, 3):
            fre = getattr(self, f"fre{level}")
            if hasattr(fre.frequency_refine, "frequency_scan"):
                fre.frequency_refine.frequency_scan.intervention = mode

    def adapter_diagnostics(self):
        result = super().adapter_diagnostics()
        for level in (1, 2, 3):
            refine = getattr(self, f"fre{level}").frequency_refine
            if hasattr(refine, "frequency_scan"):
                result[f"fourier_order_fre{level}_gain"] = refine.scan_gain.detach()
                for name, value in refine.frequency_scan.latest_stats.items():
                    result[f"fourier_order_fre{level}_{name}"] = value
        return result
