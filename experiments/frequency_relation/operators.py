"""Frequency-conditioned local spatial attention for one AdaIR Fre scale.

The spectrum is used to modify *where restoration features attend*. Values
remain projections of the current restoration feature; no low/high FreRefine
fusion is used at the replaced scale.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


def radial_frequency_bands(image, bands=4):
    """Return complementary real-valued annular Fourier components (B,K,C,H,W)."""
    b, c, h, w = image.shape
    fy = torch.fft.fftfreq(h, device=image.device, dtype=torch.float32)
    fx = torch.fft.fftfreq(w, device=image.device, dtype=torch.float32)
    radius = torch.sqrt(fy[:, None].square() + fx[None, :].square())
    # Triangular, overlapping radial windows, normalized to form a partition.
    centers = torch.linspace(0.0, math.sqrt(0.5), bands, device=image.device)
    spacing = math.sqrt(0.5) / max(bands - 1, 1)
    weights = (1.0 - (radius[None] - centers[:, None, None]).abs() / spacing).clamp_min(0)
    weights = weights / weights.sum(0, keepdim=True).clamp_min(1e-8)
    with torch.autocast(device_type=image.device.type, enabled=False):
        spectrum = torch.fft.fft2(image.float(), norm="ortho")
        components = torch.fft.ifft2(
            spectrum[:, None] * weights[None, :, None], norm="ortho"
        ).real
    return components.to(image.dtype)


def spatial_scale_maps(image, bands=4):
    """Matched non-spectral control: fixed spatial smoothing scales of the image."""
    kernels = (1, 3, 5, 9)[:bands]
    result = []
    for kernel in kernels:
        result.append(image if kernel == 1 else F.avg_pool2d(
            image, kernel, stride=1, padding=kernel // 2, count_include_pad=False
        ))
    return torch.stack(result, dim=1)


def _window_tokens(x, window):
    b, c, h, w = x.shape
    ph = (window - h % window) % window
    pw = (window - w % window) % window
    x = F.pad(x, (0, pw, 0, ph))
    hp, wp = h + ph, w + pw
    tokens = x.view(b, c, hp // window, window, wp // window, window)
    tokens = tokens.permute(0, 2, 4, 3, 5, 1).reshape(
        b, (hp // window) * (wp // window), window * window, c
    )
    return tokens, (h, w, hp, wp)


def _window_map(x, window, shape):
    h, w, hp, wp = shape
    b, c, _, _ = x.shape
    x = F.pad(x, (0, wp - w, 0, hp - h))
    x = x.view(b, c, hp // window, window, wp // window, window)
    return x.permute(0, 2, 4, 3, 5, 1).reshape(
        b, (hp // window) * (wp // window), window * window, c
    )


class FrequencyRelationAttention(nn.Module):
    """Window spatial attention whose logits are biased by per-band relations."""
    def __init__(self, channels, heads, in_channels=3, bands=4, window=8):
        super().__init__()
        if channels % heads:
            raise ValueError("channels must be divisible by heads")
        self.channels, self.heads = channels, heads
        self.head_dim, self.bands, self.window = channels // heads, bands, window
        self.source_encoder = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=True)
        self.band_q = nn.Conv2d(channels, channels, 1, bias=False)
        self.band_k = nn.Conv2d(channels, channels, 1, bias=False)
        self.band_gate = nn.Sequential(
            nn.Linear(channels * 2, channels // 4), nn.GELU(),
            nn.Linear(channels // 4, heads),
        )
        self.proj = nn.Conv2d(channels, channels, 1, bias=True)
        self.temperature = nn.Parameter(torch.full(
            (heads, 1, 1), math.log(math.expm1(math.sqrt(self.head_dim)))
        ))
        self.relation_strength = nn.Parameter(torch.zeros(()))
        self.intervention = "native"
        self.latest_stats = {}

    def _conditioning_maps(self, image):
        if self.intervention == "spatial":
            return spatial_scale_maps(image, self.bands)
        if self.intervention in ("native", "no_frequency", "shuffle_frequency"):
            return radial_frequency_bands(image, self.bands)
        raise ValueError(f"Unknown frequency-relation intervention: {self.intervention}")

    def forward(self, image, feature):
        b, c, h, w = feature.shape
        if c != self.channels or image.shape[1] != self.source_encoder[0].in_channels:
            raise ValueError("FrequencyRelationAttention input channel mismatch")
        image = F.interpolate(image, size=(h, w), mode="bilinear", align_corners=False)
        maps = self._conditioning_maps(image)
        if self.intervention == "shuffle_frequency":
            # Reassign spectral content across windows while leaving restoration
            # queries and values untouched; a causal-use diagnostic at inference.
            self.intervention = "native"
            try:
                encoded = self._encode_maps(maps, h, w)
                encoded = self._shuffle_windows(encoded)
            finally:
                self.intervention = "shuffle_frequency"
        else:
            encoded = self._encode_maps(maps, h, w)

        q, k, v = self.qkv(feature).chunk(3, dim=1)
        qw, shape = _window_tokens(q, self.window)
        kw, _ = _window_tokens(k, self.window)
        vw, _ = _window_tokens(v, self.window)
        def split_heads(z):
            return z.reshape(b, z.shape[1], z.shape[2], self.heads,
                             self.head_dim).permute(0, 1, 3, 2, 4)
        qw, kw, vw = map(split_heads, (qw, kw, vw))

        # Keep learned projections under the caller's autocast context. The
        # attention products below are intentionally FP32, but running these
        # convolutions inside the disabled-autocast block would feed BF16
        # activations to FP32 weights and fail on mixed-precision training.
        encoded_flat = encoded.flatten(0, 1).reshape(
            b * self.bands, c, h, w
        )
        band_q = self.band_q(encoded_flat).reshape(b, self.bands, c, h, w)
        band_k = self.band_k(encoded_flat).reshape(b, self.bands, c, h, w)
        qband = torch.stack([_window_tokens(band_q[:, i], self.window)[0]
                             for i in range(self.bands)], dim=2)
        kband = torch.stack([_window_tokens(band_k[:, i], self.window)[0]
                             for i in range(self.bands)], dim=2)
        qband = qband.reshape(b, qband.shape[1], self.bands,
                              self.window * self.window, self.heads,
                              self.head_dim).permute(0, 1, 2, 4, 3, 5)
        kband = kband.reshape(b, kband.shape[1], self.bands,
                              self.window * self.window, self.heads,
                              self.head_dim).permute(0, 1, 2, 4, 3, 5)
        band_tokens = torch.stack(
            [_window_tokens(encoded[:, idx], self.window)[0]
             for idx in range(self.bands)], dim=2
        )  # B,windows,K,T,C
        source_pool = band_tokens.mean(dim=3)
        restore_pool = qw.mean(dim=3).reshape(b, qw.shape[1], c)
        gate_logits = []
        for idx in range(self.bands):
            band_pool = source_pool[:, :, idx]
            gate_logits.append(self.band_gate(torch.cat((restore_pool, band_pool), -1)))
        band_weights = torch.stack(gate_logits, dim=2).permute(0, 1, 3, 2).softmax(-1)

        with torch.autocast(device_type=feature.device.type, enabled=False):
            qn = F.normalize(qw.float(), dim=-1)
            kn = F.normalize(kw.float(), dim=-1)
            scale = F.softplus(self.temperature.float())[None, None]
            logits = (qn @ kn.transpose(-1, -2)) * scale

            band_logits = F.normalize(qband.float(), dim=-1) @ F.normalize(
                kband.float(), dim=-1
            ).transpose(-1, -2)

            relation_bias = (
                band_logits
                * band_weights.float().permute(0, 1, 3, 2)[..., None, None]
            ).sum(2)
            if self.intervention == "no_frequency":
                relation_bias = torch.zeros_like(relation_bias)
            logits = logits + torch.tanh(self.relation_strength.float()) * relation_bias
            attention = logits.softmax(-1)
            out = attention @ vw.float()
            out = out.permute(0, 1, 3, 2, 4).reshape(
                b, qw.shape[1], self.window * self.window, c
            )
        h0, w0, hp, wp = shape
        out = out.reshape(b, hp // self.window, wp // self.window,
                          self.window, self.window, c)
        out = out.permute(0, 5, 1, 3, 2, 4).reshape(b, c, hp, wp)[..., :h0, :w0]
        out = self.proj(out.to(feature.dtype))
        with torch.no_grad():
            self.latest_stats = {
                "relation_strength": torch.tanh(self.relation_strength).detach(),
                "relation_bias_rms": relation_bias.detach().float().square().mean().sqrt(),
                "spectral_gate_entropy": (-(band_weights.detach().float().clamp_min(1e-8) *
                                            band_weights.detach().float().clamp_min(1e-8).log())
                                           .sum(-1).mean()),
            }
        return out

    def _encode_maps(self, maps, h, w):
        b, k, ci, _, _ = maps.shape
        maps = maps.reshape(b * k, ci, h, w)
        return self.source_encoder(maps).reshape(b, k, self.channels, h, w)

    def _shuffle_windows(self, encoded):
        b, k, c, h, w = encoded.shape
        result = []
        for i in range(k):
            tokens, shape = _window_tokens(encoded[:, i], self.window)
            if tokens.shape[1] > 1:
                tokens = tokens.roll(shifts=1, dims=1)
            h0, w0, hp, wp = shape
            nrow, ncol = hp // self.window, wp // self.window
            value = tokens.reshape(b, nrow, ncol, self.window, self.window, c)
            value = value.permute(0, 5, 1, 3, 2, 4).reshape(b, c, hp, wp)[..., :h0, :w0]
            result.append(value)
        return torch.stack(result, dim=1)


class FrequencyRelationFre(nn.Module):
    """Fre3 replacement: frequency-conditioned spatial relation, no L/H fusion."""
    def __init__(self, legacy, mode):
        super().__init__()
        if mode not in ("spatial", "spectral"):
            raise ValueError(mode)
        self.legacy = legacy
        self.legacy.requires_grad_(False)
        self.relation = FrequencyRelationAttention(
            channels=legacy.para1.shape[0],
            heads=legacy.channel_cross_agg.num_head,
            in_channels=legacy.conv1.in_channels,
        )
        self.mode = mode
        self.relation.intervention = "spatial" if mode == "spatial" else "native"
        # The shared AdaIR diagnostic hook expects this field on every Fre
        # module. Relation-specific statistics are reported separately below.
        self.latest_frequency_stats = {}

    def forward(self, image, feature):
        response = self.relation(image, feature)
        return response * self.legacy.para1 + feature * self.legacy.para2
