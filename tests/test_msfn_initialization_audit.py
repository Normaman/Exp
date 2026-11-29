import torch

from experiments.msfn_initialization_audit import select_indices, tensor_comparison, capture_forward, bypass_forward
from experiments.official_msfn.model import AdaIR


def test_selection_is_fixed_and_complete_per_task():
    samples = [dict(clean_id=f"sample{i}", de_type=i % 2) for i in range(10)]
    full = select_indices(samples, [0, 1], 0, 42)
    assert sorted(full) == list(range(10))
    subset = select_indices(samples, [0, 1], 2, 42)
    assert subset == select_indices(samples, [0, 1], 2, 42)
    assert len(subset) == 4


def test_comparison_detects_scale_and_direction():
    tensor = torch.arange(1., 10.)
    same = tensor_comparison(tensor, tensor)
    assert same["relative_l2"] == 0
    scaled = tensor_comparison(tensor * 2, tensor)
    assert abs(scaled["relative_l2"] - 1) < 1e-6
    assert abs(scaled["rms_ratio"] - 2) < 1e-6
    assert abs(scaled["cosine"] - 1) < 1e-6


@torch.inference_mode()
def test_feature_hooks_and_bypass_leave_native_model_unchanged():
    torch.set_num_threads(2)
    model = AdaIR(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=2,
                  heads=[1, 1, 2, 4], task_dim=8, configuration="official_msfn_control").eval()
    image = torch.rand(1, 3, 32, 32)
    expected = model(image)
    actual, features = capture_forward(model, image)
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    assert len(features) == 6
    for i in model.replaced_indices:
        # Same-input evaluation exactly reproduces captured native operator output.
        torch.testing.assert_close(model.refinement[i].ffn(features[i, "ffn_input"]),
                                   features[i, "ffn_output"], rtol=0, atol=0)
    assert torch.isfinite(bypass_forward(model, image)).all()
    torch.testing.assert_close(model(image), expected, rtol=0, atol=0)
    assert not any(m._forward_hooks for m in model.modules())
