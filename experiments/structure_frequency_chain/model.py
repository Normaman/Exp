"""Pure sublayer replacements; original skips and bottleneck RFEM+AFEM stay.

A: encoder L1/L2 last attention. B: fre2/fre3 FreRefine. AB: both.
No old attention/FreRefine branches survive in their replacements.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net.model_cart import CartFreModule
from experiments.bottleneck_afem.model import AdaIR as AFEMSource
from .operators import AxialStructureAttention, LocalSpectralRefine

ARMS = ("encoder", "frequency", "joint")
PREFIX, VERSION = "structure_frequency_", 1
AUDITS = ("native", "no_axial_context", "no_spectral", "mean_affine", "shuffle_affine")


class ContextFrequency(CartFreModule):
    def forward(self, x, y, task_feature=None):
        x = F.interpolate(x, y.shape[-2:], mode="bilinear", align_corners=False)
        high, low = self.fft(x)
        high, low = self.channel_cross_l(high, y), self.channel_cross_h(low, y)
        low, high = self._modulate(low, high, y, task_feature)
        aggregate = self.frequency_refine(low, high, y)
        return self.channel_cross_agg(y, aggregate)*self.para1 + y*self.para2


class AdaIR(AFEMSource):
    def __init__(self, *args, configuration=PREFIX+"joint", source_state=None, **kwargs):
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError("Choose encoder/frequency/joint")
        super().__init__(*args, configuration="bottleneck_afem_rfem_afem", **kwargs)
        if source_state is not None:
            super().load_state_dict(source_state, strict=True)
        self.chain_arm = arm
        self.encoder_targets = tuple(f"encoder_level{i}.{len(getattr(self, f'encoder_level{i}'))-1}.attn" for i in (1, 2))
        self.replacement_paths = []
        if arm in ("encoder", "joint"):
            for path in self.encoder_targets:
                old = self.get_submodule(path)
                channels = old.qkv.in_channels if hasattr(old, "qkv") else old.dim
                level = int(path.split('.')[0][-1])
                heads = getattr(old, "num_heads", kwargs.get("heads", [1, 2, 4, 8])[level-1])
                with torch.random.fork_rng(devices=[]):
                    replacement = AxialStructureAttention(channels, heads)
                    replacement.transfer(old)
                self.get_submodule(path.rsplit('.', 1)[0]).attn = replacement
                self.replacement_paths.append(path)
        if arm in ("frequency", "joint"):
            for level in (2, 3):
                old = getattr(self, f"fre{level}")
                # Preserve exact existing FFT/cutoff/CA/scaling parameters.
                old.__class__ = ContextFrequency
                with torch.random.fork_rng(devices=[]):
                    replacement = LocalSpectralRefine(old.para1.shape[0])
                replacement.proj.load_state_dict(old.frequency_refine.proj.state_dict())
                old.frequency_refine = replacement
                self.replacement_paths.append(f"fre{level}.frequency_refine")
        self.replacement_paths = tuple(self.replacement_paths)
        self.register_buffer("_structure_frequency_version", torch.tensor(VERSION))
        self.register_buffer("_structure_frequency_arm", torch.tensor(ARMS.index(arm)))
        for name, p in self.named_parameters():
            p.requires_grad_(not self.is_permanently_frozen_parameter(name))

    def is_replacement_parameter(self, name):
        return any(name.startswith(p+'.') for p in self.replacement_paths)

    def is_adapter_parameter(self, name):
        return self.is_replacement_parameter(name) or super().is_adapter_parameter(name)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if (int(state_dict.get("_structure_frequency_version", -1)) != VERSION or
            int(state_dict.get("_structure_frequency_arm", -1)) != ARMS.index(self.chain_arm)):
            raise RuntimeError("Wrong native structure-frequency arm/version; use source_state for AFEM")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if '_structure_frequency_version' in self._buffers and (
            int(state.get(prefix+'_structure_frequency_version', -1)) != VERSION or
            int(state.get(prefix+'_structure_frequency_arm', -1)) != ARMS.index(self.chain_arm)):
            raise RuntimeError('Recursive structure-frequency arm/version mismatch')
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def load_joint_replacements(self, joint):
        state = self.state_dict()
        keys = [k for k in state if self.is_replacement_parameter(k)]
        if any(k not in joint or joint[k].shape != state[k].shape for k in keys):
            raise RuntimeError("Incomplete shared fitted replacements")
        state.update({k:joint[k] for k in keys})
        self.load_state_dict(state)

    def set_chain_audit(self, mode):
        if mode not in AUDITS:
            raise ValueError(mode)
        for path in self.replacement_paths:
            module = self.get_submodule(path)
            module.audit_mode = mode
        # StarBlock.forward sets attn.audit_mode itself.
        if self.chain_arm in ("encoder", "joint"):
            for path in self.encoder_targets:
                block = self.get_submodule(path.rsplit('.', 1)[0])
                if hasattr(block, "audit_mode"):
                    block.audit_mode = mode if mode == "no_axial_context" else "native"

    def parameter_summary(self):
        return dict(total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
            replacement_parameters=sum(p.numel() for n,p in self.named_parameters() if self.is_replacement_parameter(n)),
            replacements=list(self.replacement_paths), original_skips=True,
            retained="RFEM+AFEM, fre1, soft masks, TKSA, other encoder/decoder/refinement blocks",
            note="ACE/FAFF-inspired adaptations; NOT official implementations; pure replacements, no old parallel branch")
