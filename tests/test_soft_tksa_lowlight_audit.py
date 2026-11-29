import pytest
import torch

from experiments.soft_tksa_lowlight_audit import dense_relations, errors
from experiments.sparse_attention.operators import SparseChannelAttention


def test_dense_intervention_restores_on_exception():
    layer = SparseChannelAttention(8, 1, False).eval().requires_grad_(False)
    layer.set_sparse_progress(1.)
    logits = torch.randn(1, 1, 8, 8)
    expected = layer.attention_weights(logits)
    before = {k:v.clone() for k,v in layer.state_dict().items()}
    with pytest.raises(ValueError):
        with dense_relations(layer):
            torch.testing.assert_close(layer.attention_weights(logits), logits.softmax(-1))
            raise ValueError('test')
    torch.testing.assert_close(layer.attention_weights(logits), expected)
    assert 'attention_weights' not in layer.__dict__
    assert all(torch.equal(v, layer.state_dict()[k]) for k,v in before.items())


def test_constant_brightness_offset():
    target = torch.full((1, 3, 16, 16), .1)
    result = errors(target+.05, target)
    assert result['luminance_bias'] == pytest.approx(.05, abs=1e-6)
    assert result['dark_mse'] == pytest.approx(.0025, abs=1e-6)
    assert result['highpass_mse'] < 1e-12
    assert result['chroma_mae'] < 1e-6
