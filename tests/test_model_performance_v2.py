import torch

from net.model_performance_v2 import FreModule


def test_haar_round_trip_even_and_odd_sizes():
    for shape in ((2, 8, 16, 18), (1, 8, 17, 19)):
        source = torch.randn(*shape)
        bands = FreModule._haar_decompose(source)
        restored = FreModule._haar_reconstruct(
            *bands, output_size=source.shape[-2:]
        )
        torch.testing.assert_close(restored, source, rtol=1e-5, atol=1e-6)


def test_frequency_module_shape_and_gate_gradient():
    torch.manual_seed(0)
    module = FreModule(dim=16, num_heads=2, bias=False)
    image = torch.randn(2, 3, 17, 19)
    feature = torch.randn(2, 16, 17, 19, requires_grad=True)

    output = module(image, feature)
    output.square().mean().backward()

    assert output.shape == feature.shape
    gate_gradient = module.band_gate[-1].weight.grad
    assert gate_gradient is not None
    assert torch.isfinite(gate_gradient).all()
    assert gate_gradient.norm() > 1e-7
