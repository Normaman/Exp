import torch

from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from experiments.sparse_attention.operators import SparseChannelAttention

ARMS = ('soft', 'control')
MARKERS = ('_soft_tksa_arm', '_soft_tksa_version')
TARGET = 'decoder_level1.2.attn'


class AdaIR(FrequencyAdaIR):
    def __init__(self, *args, configuration='soft_tksa_soft', **kwargs):
        arm = configuration.removeprefix('soft_tksa_')
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args, configuration='frequency' if arm == 'soft' else 'original', **kwargs)
        self.soft_arm, self.sparse_arm = arm, 'tksa'
        previous = self.decoder_level1[2].attn
        with torch.random.fork_rng(devices=[]):
            attention = SparseChannelAttention(previous.qkv.in_channels, previous.num_heads,
                                               previous.qkv.bias is not None)
        attention.load_state_dict(previous.state_dict(), strict=False)
        attention.set_sparse_progress(1.)
        self.decoder_level1[2].attn = attention
        self.register_buffer('_sparse_attention_arm', torch.tensor(1))
        self.register_buffer('_sparse_attention_version', torch.tensor(1))
        self.register_buffer(MARKERS[0], torch.tensor(ARMS.index(arm)))
        self.register_buffer(MARKERS[1], torch.tensor(1))
        self._source_keys = frozenset(k for k in self.state_dict()
            if k not in MARKERS and '.band_cutoff.' not in k)

    def is_adapter_parameter(self, name):
        return name == TARGET + '.mixture_logits' or '.band_cutoff.' in name

    def allowed_missing_from_original(self):
        # Migration is ONLY from a complete trained TKSA checkpoint, not from
        # official/RGB/expert weights. The historical name is a shared CLI API.
        return MARKERS + tuple(f'fre{i}.band_cutoff.' for i in (1,2,3))

    def set_sparse_progress(self, fraction):
        if float(fraction) != 1.:
            raise ValueError('This joint study keeps fully trained TKSA enabled')
        self.decoder_level1[2].attn.set_sparse_progress(1.)

    def get_sparse_progress(self):
        return self.decoder_level1[2].attn._progress

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        if any(k in state for k in MARKERS):
            if set(state) != set(self.state_dict()):
                raise RuntimeError('Incomplete native soft-TKSA checkpoint')
            if int(state[MARKERS[0]]) != ARMS.index(self.soft_arm) or int(state[MARKERS[1]]) != 1:
                raise RuntimeError('Wrong soft-TKSA arm/version')
        elif strict or set(state) != self._source_keys:
            raise RuntimeError('Initialization requires COMPLETE trained TKSA weights with strict=False')
        if (int(state['_sparse_attention_arm']) != 1 or int(state['_sparse_attention_version']) != 1
                or float(state[TARGET + '.sparse_progress']) != 1.):
            raise RuntimeError('Source must be full TKSA, not dense/partial attention')
        # Bypass SparseAdaIR's native-key check; FrequencyAdaIR supplies the
        # original backbone and exact same CartFreModule used by prior studies.
        return super().load_state_dict(state, strict=strict, assign=assign)

    def adapter_diagnostics(self):
        return {**super().adapter_diagnostics(), **self.decoder_level1[2].attn.diagnostics()}
