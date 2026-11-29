import copy
import pytest
import torch

from experiments.spatial_calibration_audit import (
    MODES, mixture_map, protection_map, spatial_intervention, parser, run,
)
from experiments.relation_mechanism_audit import center_intervention
from net.model_original import Chanel_Cross_Attention


def test_matching_controls_preserve_mass_and_spatial_controls_histogram():
    torch.manual_seed(4)
    protect = (torch.rand(2, 1, 24, 32) > .6).float()
    local = mixture_map(protect, (12, 16), 'protected')
    assert local.min() >= 0 and local.max() <= .25
    for mode in ('matched_constant', 'shift_a', 'shift_b', 'permuted'):
        actual = mixture_map(protect, (12, 16), mode)
        torch.testing.assert_close(actual.mean((-2, -1)), local.mean((-2, -1)))
        if mode != 'matched_constant':
            torch.testing.assert_close(actual.flatten(2).sort().values, local.flatten(2).sort().values)
    assert mixture_map(torch.ones_like(protect), (12, 16), 'protected').count_nonzero() == 0
    assert (mixture_map(torch.zeros_like(protect), (12, 16), 'protected') == .25).all()


def test_proxy_does_not_depend_on_output_and_noise_is_not_near_clean_mask():
    torch.manual_seed(4)
    y = torch.rand(1, 3, 32, 32)
    x = (y + .15).clamp(0, 1)
    rain = protection_map(x, y, 3, 1)
    noise = protection_map(x, y, 1, 1)
    assert not rain.any() and .2 < noise.mean() < .3
    with pytest.raises(ValueError): protection_map(x, y, 4)
    with pytest.raises(ValueError): mixture_map(noise*float('nan'), (16, 16), 'protected')
    with pytest.raises(ValueError): mixture_map(noise, (16, 16), 'fixed', -.1)


@torch.inference_mode()
def test_fixed_matches_prior_intervention_zero_identity_and_unchanged_weights():
    class Holder(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.fre3 = torch.nn.Module()
            self.fre3.channel_cross_agg = Chanel_Cross_Attention(8, 2, True)
    torch.set_num_threads(2); torch.manual_seed(18)
    net = Holder().eval().requires_grad_(False); module = net.fre3.channel_cross_agg
    state = copy.deepcopy(net.state_dict())
    x, y = torch.randn(1, 8, 8, 12), torch.randn(1, 8, 8, 12)
    native = module(x, y); protect = torch.ones(1, 1, 16, 24)
    with spatial_intervention(net, protect, 'protected'):
        torch.testing.assert_close(module(x, y), native, rtol=0, atol=0)
    with center_intervention(net, dict(targets=['fre3'], mode='uniform', beta=.25)):
        expected = module(x, y)
    with spatial_intervention(net, protect, 'fixed') as stats:
        actual = module(x, y)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    assert stats[0]['beta_mean'] == .25
    with pytest.raises(RuntimeError, match='intentional'):
        with spatial_intervention(net, protect, 'protected'):
            raise RuntimeError('intentional')
    assert not module._forward_hooks
    for key, value in net.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)


def test_dry_run_writes_nothing(tmp_path):
    output = tmp_path/'new'
    run(parser().parse_args(['--dry-run', '--output', str(output)]))
    assert not output.exists()
