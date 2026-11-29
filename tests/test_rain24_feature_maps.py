import pytest
import torch

from experiments.rain24_feature_maps import capture, channel_attention, crop_map, attenuate
from experiments.sparse_attention.operators import SparseChannelAttention
from net.model_original import AdaIR, Attention, Chanel_Cross_Attention


@pytest.mark.parametrize('kind', ['mdta', 'cross', 'sparse0', 'sparse_half', 'sparse1'])
def test_exact_attention_reconstruction(kind):
    torch.manual_seed(17)
    x, y = torch.randn(1, 8, 8, 12), torch.randn(1, 8, 8, 12)
    if kind == 'cross':
        module = Chanel_Cross_Attention(8, 2, False)
        inputs = (x, y)
    else:
        module = SparseChannelAttention(8, 2, False) if kind.startswith('sparse') else Attention(8, 2, False)
        if kind.startswith('sparse'):
            module.set_sparse_progress({'sparse0': 0., 'sparse_half': .5, 'sparse1': 1.}[kind])
        inputs = (x,)
    module.eval()
    with torch.no_grad():
        matrix, _, reconstructed = channel_attention(module, inputs)
        assert torch.allclose(reconstructed, module(*inputs), atol=1e-6)
        assert torch.allclose(matrix.sum(-1), torch.ones_like(matrix.sum(-1)), atol=1e-6)


@pytest.mark.parametrize('implementation', ['original', 'star'])
def test_hooks_identity_and_cleanup(implementation):
    torch.set_num_threads(2)
    model_class = AdaIR
    kwargs = {}
    if implementation == 'star':
        from experiments.star_encoder_transfer.model import AdaIR as Star
        model_class = Star
        kwargs['configuration'] = 'star_encoder_transfer_l2_joint'
    model = model_class(dim=8, num_blocks=[3, 1, 1, 1], num_refinement_blocks=1,
                        heads=[1, 2, 4, 8], **kwargs).eval().requires_grad_(False)
    x = torch.randn(1, 3, 32, 32)
    before = {name: len(m._forward_hooks) for name, m in model.named_modules()}
    with torch.inference_mode():
        expected = model(x)
        with capture(model, x) as data:
            actual = model(x)
        assert torch.equal(actual, expected)
        assert 'encoder_level2' in data['maps']
        assert 'refinement' in data['maps']
        assert 'fre3.channel_cross_l' in data['matrices']
        assert 'refinement.0' in data['readouts']
        with attenuate(model, dict(targets='group:encoder_level2', gain=.9)):
            assert not torch.equal(model(x), actual)
        assert torch.equal(model(x), expected)
    assert before == {name: len(m._forward_hooks) for name, m in model.named_modules()}


def test_roi_upsampling():
    result = crop_map(torch.ones(2, 4).numpy(), (2, 1, 6, 4), (4, 8))
    assert result.shape == (3, 4)
    assert (result == 1).all()
