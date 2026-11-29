import copy

import pytest
import torch
import torch.nn.functional as F

from net.model_frequency_expert_ablation import AdaIR as Original
from experiments.context_spatial.model import AdaIR, ARMS, TARGET
from experiments.context_spatial.operators import ContextSpatialAttention

torch.set_num_threads(2)
TINY = dict(dim=8, num_blocks=[3, 1, 1, 1], num_refinement_blocks=2, heads=[1, 1, 2, 4])


def make(arm):
    return AdaIR(**TINY, configuration=f"context_spatial_{arm}")


@pytest.mark.parametrize("arm", ARMS)
def test_official_initialization_exact_and_strict_roundtrip(arm):
    torch.manual_seed(51)
    original = Original(**TINY, configuration="original").eval()
    with torch.no_grad():
        for level in (1, 2, 3):
            getattr(original, f"fre{level}").para1.fill_(.1)
    state = original.state_dict()
    model = make(arm).eval()
    loaded = model.load_state_dict(state, strict=False)
    assert not loaded.unexpected_keys
    assert set(loaded.missing_keys) == set(model.allowed_missing_from_original())
    for key, value in state.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    x = torch.rand(1, 3, 24, 40)
    with torch.no_grad():
        torch.testing.assert_close(model(x), original(x), rtol=0, atol=0)
    restored = make(arm).eval()
    restored.load_state_dict(model.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)
    assert model.configuration == "original"
    assert not any("experts." in k or "band_cutoff" in k or "state_" in k for k in model.state_dict())


def test_rejects_wrong_arm_incomplete_and_old_experiment_states():
    original = Original(**TINY, configuration="original").state_dict()
    with pytest.raises(RuntimeError, match="strict=False"):
        make("context").load_state_dict(original)
    bad = original.copy()
    del bad[TARGET + ".qkv.weight"]
    with pytest.raises(RuntimeError, match="complete official"):
        make("context").load_state_dict(bad, strict=False)
    bad = original.copy()
    bad["state_extra"] = torch.tensor(0.)
    with pytest.raises(RuntimeError, match="complete official"):
        make("context").load_state_dict(bad, strict=False)
    with pytest.raises(RuntimeError, match="different context spatial arm"):
        make("context").load_state_dict(make("local").state_dict(), strict=False)
    bad = make("context").state_dict()
    del bad["output.weight"]
    with pytest.raises(RuntimeError, match="Incomplete native"):
        make("context").load_state_dict(bad, strict=False)


def test_context_local_same_capacity_shared_initialization_and_rng():
    torch.manual_seed(33)
    local = make("local")
    local_rng = torch.get_rng_state()
    torch.manual_seed(33)
    context = make("context")
    assert torch.equal(local_rng, torch.get_rng_state())
    assert {n: p.shape for n, p in local.named_parameters()} == {n: p.shape for n, p in context.named_parameters()}
    for (name, a), (_, b) in zip(local.named_parameters(), context.named_parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert local.is_adapter_parameter(name) == (name in local._new_keys)
    assert not local.is_adapter_parameter(TARGET + ".qkv.weight")
    assert local.is_adapter_parameter(TARGET + ".condition_qk.weight")


@pytest.mark.parametrize("mode", ["scale", "local", "context"])
def test_zero_gate_starts_learning_and_new_branch_then_receives_gradients(mode):
    torch.manual_seed(19)
    layer = ContextSpatialAttention(16, 1, False, mode, window_batch=2)
    x = torch.randn(1, 16, 16, 24, requires_grad=True)
    context = torch.randn(1, 16, 8, 12, requires_grad=True)
    layer(x, context).square().mean().backward()
    assert layer.gamma.grad is not None and layer.gamma.grad.abs() > 0
    if mode != "scale":
        assert torch.count_nonzero(layer.condition_qk.weight.grad) == 0
    layer.zero_grad(set_to_none=True)
    with torch.no_grad():
        layer.gamma.fill_(.1)
    layer(x, context).square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters() if p.grad is not None)
    if mode != "scale":
        assert layer.condition_qk.weight.grad.norm() > 0
        assert layer.context_strength.grad.abs() > 0
    if mode == "context":
        assert context.grad.norm() > 0


def test_chunk_checkpoint_matches_unchunked_outputs_and_gradients():
    torch.manual_seed(47)
    small = ContextSpatialAttention(16, 1, False, "context", window_batch=2)
    large = copy.deepcopy(small)
    large.window_batch, large.checkpoint_windows = 1000, False
    with torch.no_grad():
        small.gamma.fill_(.2)
        large.gamma.fill_(.2)
    x = torch.randn(2, 16, 19, 27)
    c = torch.randn(2, 16, 9, 13)
    a, b = small(x, c), large(x, c)
    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
    a.square().mean().backward()
    b.square().mean().backward()
    for (_, p), (_, q) in zip(small.named_parameters(), large.named_parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=5e-5, atol=2e-7)


def test_overlap_neighborhood_and_mask_exclude_padding_exactly():
    layer = ContextSpatialAttention(4, 1, False, "local", condition_dim=4, window_batch=2).eval()
    with torch.no_grad():
        layer.condition_qk.weight.zero_()
    value = torch.arange(19 * 27).reshape(1, 1, 19, 27).float().expand(1, 4, -1, -1)
    zero = torch.zeros_like(value)
    actual = layer.spatial(zero, zero, value, zero)
    expected = torch.empty_like(value)
    for y in range(0, 19, 8):
        for x in range(0, 27, 8):
            avg = value[:, :, max(0, y-2):min(19, y+10), max(0, x-2):min(27, x+10)].mean((-2, -1), keepdim=True)
            expected[:, :, y:y+8, x:x+8] = avg
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-4)


def test_context_is_used_and_required_without_persistent_cache():
    layer = ContextSpatialAttention(16, 1, False, "context").eval()
    with torch.no_grad():
        layer.gamma.fill_(.5)
        layer.context_strength.fill_(2.)
    x = torch.randn(1, 16, 16, 24)
    c = torch.randn(1, 16, 8, 12)
    a, b = layer(x, c), layer(x, c.flip(-1))
    assert (a - b).abs().max() > 1e-6
    with pytest.raises(ValueError, match="half-resolution"):
        layer(x)
    with pytest.raises(ValueError, match="half-resolution"):
        layer(x, c[:, :, :-1])
    torch.testing.assert_close(layer(x, c), a, rtol=0, atol=0)


def test_cpu_autocast_nonzero_path_finite():
    layer = ContextSpatialAttention(16, 1, False, "context")
    with torch.no_grad():
        layer.gamma.fill_(.1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = layer(torch.randn(1, 16, 16, 24), torch.randn(1, 16, 8, 12))
        loss = F.l1_loss(output.float(), torch.zeros_like(output).float())
    loss.backward()
    assert torch.isfinite(output).all()
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters() if p.grad is not None)
