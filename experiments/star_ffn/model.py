import torch
from net.model_frequency_expert_ablation import AdaIR as OfficialCarrier
from .operators import StarFeedForward

ARMS = ('dffn', 'spatial')
TARGET = 'decoder_level1.2.ffn'
MARKERS = ('_star_ffn_arm', '_star_ffn_version')
NEW_NAMES = ('response_delta', 'spatial_delta')


class AdaIR(OfficialCarrier):
    def __init__(self, *args, configuration='star_ffn_dffn', **kwargs):
        arm = configuration.removeprefix('star_ffn_')
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args, configuration='original', **kwargs)
        self.structure_arm = arm
        self._official_keys = frozenset(self.state_dict())
        old = self.get_submodule(TARGET)
        dim = old.project_in.in_channels
        expansion = (old.project_in.out_channels//2)/dim
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed()+20261030)
            new = StarFeedForward(dim, expansion, old.project_in.bias is not None, arm)
        missing = new.load_state_dict(old.state_dict(), strict=False)
        if len(missing.missing_keys) != 1 or missing.unexpected_keys:
            raise RuntimeError('Unexpected GDFN-to-DFFN transfer layout')
        self.decoder_level1[2].ffn = new
        for name, value in zip(MARKERS, (ARMS.index(arm), 1)):
            self.register_buffer(name, torch.tensor(value))

    def is_adapter_parameter(self, name):
        return name.startswith(tuple(TARGET+'.'+key for key in NEW_NAMES))

    def allowed_missing_from_original(self):
        return MARKERS+tuple(TARGET+'.'+key for key in NEW_NAMES)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if MARKERS[0] in state_dict:
            if int(state_dict[MARKERS[0]]) != ARMS.index(self.structure_arm):
                raise RuntimeError('Wrong Star-FFN arm')
            if int(state_dict.get(MARKERS[1],0)) != 1 or set(state_dict) != set(self.state_dict()):
                raise RuntimeError('Incomplete Star-FFN state')
        elif strict or set(state_dict) != self._official_keys:
            raise RuntimeError('Initialization requires complete official AdaIR weights with strict=False')
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, image, noise_emb=None, return_relations=False, return_aux=False):
        layer = self.get_submodule(TARGET)
        layer.capture, layer.cache = return_aux, None
        try:
            restored = super().forward(image, noise_emb)
            if return_aux:
                return restored, layer.cache
            return (restored,None) if return_relations else restored
        finally:
            layer.capture, layer.cache = False, None

    def adapter_diagnostics(self):
        layer = self.get_submodule(TARGET)
        parameter = layer.response_delta if self.structure_arm == 'dffn' else layer.spatial_delta
        return dict(star_response_delta_rms=parameter.detach().float().square().mean().sqrt())
