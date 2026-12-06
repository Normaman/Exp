"""Opt-in training-only execution adapter; no new/replaced Parameters.

Native evaluation/intervention forwards and pinned experiment sources remain
unchanged. 'lean' only removes detached diagnostics. 'grouped' additionally
packs SCB's four independent 1x1 convolutions into groups=4 convolutions.
The latter is algebraically equivalent, not guaranteed bitwise identical or
faster on every GPU. Runtime provenance is separate from the original recipe.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F

from utils.evaluation_progress import file_digest
from .operators import AFRFre, AdaptiveFrequencyRecombination, SubbandCompensation
from .operators import haar_analysis, haar_synthesis

BACKENDS = ("lean", "grouped")


def fingerprint(backend):
    if backend not in BACKENDS:
        raise ValueError(backend)
    return dict(version=1, backend=backend, source_sha256=file_digest(Path(__file__)),
                scope="training only; original evaluation; unchanged Parameters/optimizer/recipe")


def _recombine(self, bands, audit="native"):
    if not self.training or audit != "native":
        return self._afr_native_forward(bands, audit)
    batch, count, channels, height, width = bands.shape
    if count != 4:
        raise ValueError("Expected LL/LH/HL/HH")
    pooled = F.adaptive_avg_pool2d(bands.reshape(batch, 4 * channels, height, width),
        (max(1, math.ceil(height / self.grid_stride)), max(1, math.ceil(width / self.grid_stride))))
    logits = self.mix(pooled)
    with torch.autocast(device_type=bands.device.type, enabled=False):
        coarse = logits.float().reshape(batch, 4, 4, *logits.shape[-2:]).softmax(dim=2)
        weights = F.interpolate(coarse.reshape(batch, 16, *coarse.shape[-2:]),
            size=(height, width), mode="bilinear", align_corners=False).reshape(batch, 4, 4, height, width)
        eye = torch.eye(4, device=bands.device, dtype=torch.float32)[None, :, :, None, None]
        matrix = eye + self.alpha_logit.sigmoid() * (weights - eye)
        output = torch.einsum("bijhw,bjchw->bichw", matrix, bands.float())
    return output.to(bands.dtype), {}


def _compensate(self, encoder_bands, audit="native"):
    if not self.training or audit != "native":
        return self._afr_native_forward(encoder_bands, audit)
    batch, _, channels, height, width = encoder_bands.shape
    if self._afr_backend == "grouped":
        # Concatenation retains autograd links to the SAME original Parameters.
        weight = torch.cat([layer[0].weight for layer in self.embeddings])
        bias = torch.cat([layer[0].bias for layer in self.embeddings])
        embedded = F.gelu(F.conv2d(encoder_bands.reshape(batch, 4 * channels, height, width),
                                   weight, bias, groups=4))
    else:
        embedded = torch.cat([layer(encoder_bands[:, i]) for i, layer in enumerate(self.embeddings)], dim=1)
    q, k, v = self.qkv_local(self.qkv(embedded)).chunk(3, dim=1)

    def tokens(value):
        return value.reshape(batch, 4, self.heads, self.hidden // self.heads, height, width).permute(
            0, 2, 1, 3, 4, 5).flatten(3)

    with torch.autocast(device_type=encoder_bands.device.type, enabled=False):
        query, key, value = (tokens(t).float() for t in (q, k, v))
        attention = (F.normalize(query, dim=-1) @ F.normalize(key, dim=-1).transpose(-2, -1)
                     * self.temperature.float()).softmax(dim=-1)
        message = (attention @ value).reshape(batch, self.heads, 4, self.hidden // self.heads,
            height, width).permute(0, 2, 1, 3, 4, 5).reshape(batch, 4, self.hidden, height, width)
    if self._afr_backend == "grouped":
        weight = torch.cat([layer.weight for layer in self.outputs])
        correction = F.conv2d(message.to(embedded.dtype).reshape(batch, 4 * self.hidden, height, width),
                              weight, groups=4).reshape(batch, 4, channels, height, width)
    else:
        correction = torch.stack([layer(message[:, i].to(embedded.dtype))
                                  for i, layer in enumerate(self.outputs)], dim=1)
    return correction * self.beta, {}


def _recover(self, current, encoder):
    if not self.training or self.audit != "native":
        return self._afr_native_forward(current, encoder)
    if current.shape != encoder.shape:
        raise ValueError(f"Current/encoder must be aligned: {current.shape}/{encoder.shape}")
    current_bands, size = haar_analysis(current)
    bands = torch.stack(current_bands, dim=1)
    if self.afrm is not None:
        bands, _ = self.afrm(bands)
    if self.scb is not None:
        memory, _ = haar_analysis(encoder)
        correction, _ = self.scb(torch.stack(memory, dim=1))
        bands = bands + correction
    restored = haar_synthesis(tuple(bands.unbind(1)), size)
    update = self.output(restored - current) * self.change_scale
    self.latest_stats = {}  # No stale validation diagnostics during training.
    return current * self.skip_scale + update


def install(net, backend="lean"):
    """Idempotent per-instance adaptation; keys, order and Parameter ids intact."""
    metadata = fingerprint(backend)
    existing = getattr(net, "_afr_fast_runtime", None)
    if existing is not None:
        if existing != metadata:
            raise RuntimeError("Runtime already installed with a different fingerprint")
        return metadata
    before = [(name, id(p)) for name, p in net.named_parameters()]
    keys = tuple(net.state_dict())
    found = 0
    for module in list(net.modules()):
        forward = next((fn for cls, fn in ((AFRFre, _recover),
            (AdaptiveFrequencyRecombination, _recombine), (SubbandCompensation, _compensate))
            if isinstance(module, cls)), None)
        if forward is not None:
            object.__setattr__(module, "_afr_native_forward", module.forward)
            module._afr_backend = backend
            module.forward = MethodType(forward, module)
            found += 1
    if not found:
        raise ValueError("No AFR Fre modules found")
    if before != [(name, id(p)) for name, p in net.named_parameters()] or keys != tuple(net.state_dict()):
        raise RuntimeError("Runtime changed parameter/checkpoint identity")
    net._afr_fast_runtime = metadata
    return metadata


def validate_resume(checkpoint, expected):
    recorded = checkpoint.get("afr_fre_fast_runtime")
    if recorded is not None and recorded != expected:
        raise RuntimeError("Fast runtime changed since checkpoint; refusing implicit migration")
    return "legacy_native_to_equivalent_runtime" if recorded is None else "same_fast_runtime"
