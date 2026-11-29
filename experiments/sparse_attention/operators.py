"""DRSformer-inspired Top-K sparse CHANNEL attention, not spatial routing.

Reference: Chen et al., Learning a Sparse Transformer Network for Effective
Image Deraining, CVPR 2023. Official implementation inspected at:
https://github.com/cschenxiang/DRSformer/blob/main/basicsr/models/archs/DRSformer_arch.py

Only the attention relationship selection is adapted. QKV, depthwise QKV,
temperature and output projection retain AdaIR's names and weights. GDFN,
frequency modules and the rest of the backbone are not replaced.

Two deliberate adaptations, NOT an exact DRSformer reproduction:
* Four sparsities (1/2, 2/3, 3/4, 4/5) use a softmax-normalized convex mixture,
  initialized to 1/4 each, rather than four unconstrained scalars at 0.2.
* A deterministic migration schedule attenuates discarded probabilities by
  (1-progress); progress=0 is exactly AdaIR, progress=1 is exact Top-K. This is
  a temporary logit-mask schedule, NOT a learned residual/output gate. The
  model checkpoint stores progress; inference never silently resets it.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

from net.model_original import Attention


class SparseChannelAttention(Attention):
    RATIOS = ((1, 2), (2, 3), (3, 4), (4, 5))

    def __init__(self, dim, num_heads, bias):
        if num_heads < 1 or dim < 1 or dim % num_heads:
            raise ValueError("Attention dimensions must be positive and divisible by heads")
        super().__init__(dim, num_heads, bias)
        self.mixture_logits = nn.Parameter(torch.zeros(len(self.RATIOS)))
        self.register_buffer("sparse_progress", torch.zeros(()))
        # Host-side mirror avoids a GPU synchronization on every forward.
        # It is always refreshed by the setter and checkpoint load hook.
        self._progress = 0.0

    def set_sparse_progress(self, fraction):
        fraction = float(fraction)
        if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError("Sparse progress must be finite and within [0, 1]")
        # Round with the serialized buffer's dtype on CPU, without forcing a
        # device synchronization on every scheduled optimizer update.
        self._progress = float(torch.tensor(fraction, dtype=self.sparse_progress.dtype).item())
        self.sparse_progress.fill_(self._progress)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        key = prefix + "sparse_progress"
        progress = state_dict.get(key)
        if progress is not None:
            if progress.shape != torch.Size([]) or not torch.isfinite(progress).all() or not 0 <= float(progress) <= 1:
                raise RuntimeError("Invalid serialized sparse progress")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)
        self._progress = float(self.sparse_progress.item())

    def component_weights(self, logits):
        """Return four row-normalized channel matrices; mask selection has no gradient.

        Top-K is per query channel and attention head, along the key-channel
        axis. At partial progress the dropped keys have finite weights, so
        the model gradually adapts instead of suffering an abrupt replacement.
        """
        if logits.ndim != 4 or logits.shape[-2] != logits.shape[-1]:
            raise ValueError("Expected square (batch, heads, channels, channels) logits")
        width = logits.shape[-1]
        with torch.autocast(device_type=logits.device.type, enabled=False):
            value = logits.float()
            if self._progress == 0:
                return value.softmax(-1).unsqueeze(0).expand(len(self.RATIOS), *value.shape)
            outputs = []
            for numerator, denominator in self.RATIOS:
                count = max(1, width * numerator // denominator)
                index = value.topk(count, dim=-1, largest=True).indices
                keep = torch.zeros_like(value, dtype=torch.bool).scatter_(-1, index, True)
                if self._progress == 1:
                    masked = value.masked_fill(~keep, float("-inf"))
                else:
                    # exp(log(1-p)) = 1-p: discarded probability mass tends
                    # continuously to zero, with retained logits unchanged.
                    masked = value + (~keep) * math.log1p(-self._progress)
                outputs.append(masked.softmax(-1))
            return torch.stack(outputs)

    def attention_weights(self, logits):
        components = self.component_weights(logits)
        mixture = self.mixture_logits.float().softmax(0)
        return (components * mixture[:, None, None, None, None]).sum(0)

    def forward(self, x):
        if self._progress == 0:
            # Exact inherited arithmetic, including autocast, ensures official
            # weights have an undamaged pre-migration reference point.
            return super().forward(x)
        _, _, height, width = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        q, k, v = [rearrange(value, "b (head c) h w -> b head c (h w)",
                            head=self.num_heads) for value in (q, k, v)]
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        logits = (q @ k.transpose(-2, -1)) * self.temperature
        weights = self.attention_weights(logits)
        # Mixing attention matrices before applying V is algebraically the
        # same convex combination and requires only one matrix-times-V.
        output = weights.to(v.dtype) @ v
        output = rearrange(output, "b head c (h w) -> b (head c) h w",
                           h=height, w=width)
        return self.project_out(output)

    def diagnostics(self):
        weights = self.mixture_logits.detach().float().softmax(0)
        result = {"sparse_progress": self.sparse_progress.detach()}
        result.update({f"sparse_mixture_{index}": weight for index, weight in enumerate(weights)})
        result["sparse_mixture_entropy"] = -(weights * weights.clamp_min(1e-12).log()).sum()
        return result

