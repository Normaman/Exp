import torch

from experiments.frequency_relation.operators import (
    FrequencyRelationAttention,
    radial_frequency_bands,
)


def test_radial_bands_reconstruct_input():
    image = torch.randn(2, 3, 19, 23)
    bands = radial_frequency_bands(image)
    assert bands.shape == (2, 4, 3, 19, 23)
    torch.testing.assert_close(bands.sum(1), image, atol=2e-5, rtol=2e-5)


def test_relation_operator_shape_and_gradient():
    module = FrequencyRelationAttention(channels=16, heads=4, window=4)
    image = torch.randn(2, 3, 13, 17, requires_grad=True)
    feature = torch.randn(2, 16, 13, 17, requires_grad=True)
    result = module(image, feature)
    assert result.shape == feature.shape
    # The zero-initialized spectral strength makes this initially spatial-only.
    result.square().mean().backward()
    assert module.relation_strength.grad is not None
    assert module.band_gate[0].weight.grad is not None


def test_frequency_bias_is_used_and_can_be_disabled():
    torch.manual_seed(7)
    module = FrequencyRelationAttention(channels=16, heads=4, window=4)
    with torch.no_grad():
        module.relation_strength.fill_(0.7)
    image = torch.randn(1, 3, 12, 12)
    feature = torch.randn(1, 16, 12, 12)
    native = module(image, feature)
    module.intervention = "no_frequency"
    disabled = module(image, feature)
    assert not torch.allclose(native, disabled)


def test_relation_operator_supports_cuda_bfloat16_autocast():
    if not torch.cuda.is_available():
        return
    module = FrequencyRelationAttention(channels=16, heads=4, window=4).cuda()
    image = torch.randn(1, 3, 12, 12, device="cuda")
    feature = torch.randn(1, 16, 12, 12, device="cuda", requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        result = module(image, feature)
        loss = result.float().square().mean()
    loss.backward()
    assert result.shape == feature.shape
    assert torch.isfinite(result).all()
