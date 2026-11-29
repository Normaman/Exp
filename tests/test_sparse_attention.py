import copy

import pytest
import torch

from net.model_original import Attention
from net.model_frequency_expert_ablation import AdaIR as Original
from experiments.sparse_attention.model import AdaIR, ARMS, MARKERS, TARGET
from experiments.sparse_attention.operators import SparseChannelAttention

torch.set_num_threads(2)
TINY = dict(dim=8, num_blocks=[3, 1, 1, 1], num_refinement_blocks=2, heads=[1, 1, 2, 4])


def make(arm="tksa"):
    return AdaIR(**TINY, configuration=f"sparse_attention_{arm}")


@pytest.mark.parametrize("arm", ARMS)
def test_official_initialization_exact_and_native_roundtrip(arm):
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
    image = torch.rand(1, 3, 24, 40)
    with torch.no_grad():
        torch.testing.assert_close(model(image), original(image), rtol=0, atol=0)
    model.set_sparse_progress(1)
    restored = make(arm).eval()
    restored.load_state_dict(model.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(restored(image), model(image), rtol=0, atol=0)
    assert model.configuration == "original"
    assert not any("experts." in key or "band_cutoff" in key for key in model.state_dict())


def test_only_four_new_parameters_and_random_stream_unchanged():
    torch.manual_seed(88)
    dense = make("dense")
    after = torch.get_rng_state()
    torch.manual_seed(88)
    sparse = make()
    assert torch.equal(after, torch.get_rng_state())
    dense_parameters = dict(dense.named_parameters())
    for name, value in sparse.named_parameters():
        if name in dense_parameters:
            torch.testing.assert_close(value, dense_parameters[name], atol=0, rtol=0)
    assert sum(p.numel() for n, p in sparse.named_parameters() if sparse.is_adapter_parameter(n)) == 4
    assert sparse.is_adapter_parameter(TARGET + ".mixture_logits")
    assert not sparse.is_adapter_parameter(TARGET + ".qkv.weight")
    assert not sparse.is_adapter_parameter(TARGET + ".sparse_progress")


@pytest.mark.parametrize("progress", [0., .25, .9, 1.])
def test_component_and_convex_weights_normalized(progress):
    layer = SparseChannelAttention(16, 2, False)
    layer.set_sparse_progress(progress)
    logits = torch.randn(2, 2, 8, 8)
    components = layer.component_weights(logits)
    assert components.shape == (4, 2, 2, 8, 8)
    torch.testing.assert_close(components.sum(-1), torch.ones(4, 2, 2, 8))
    weights = layer.attention_weights(logits)
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 2, 8))
    assert weights.min() >= 0
    if progress == 0:
        torch.testing.assert_close(weights, logits.softmax(-1), atol=0, rtol=0)
    elif progress == 1:
        for index, (numerator, denominator) in enumerate(layer.RATIOS):
            assert torch.all((components[index] > 0).sum(-1) == 8 * numerator // denominator)
    else:
        assert (components > 0).all()


def test_full_sparse_matches_manual_convex_tksa_and_shapes():
    torch.manual_seed(25)
    layer = SparseChannelAttention(16, 2, True)
    layer.set_sparse_progress(1)
    logits = torch.randn(2, 2, 8, 8)
    expected = torch.zeros_like(logits)
    for numerator, denominator in layer.RATIOS:
        indices = logits.topk(8 * numerator // denominator, dim=-1).indices
        masked = torch.full_like(logits, -torch.inf).scatter_(-1, indices, logits.gather(-1, indices))
        expected += masked.softmax(-1) / 4
    torch.testing.assert_close(layer.attention_weights(logits), expected, rtol=0, atol=0)
    image = torch.randn(2, 16, 13, 19)
    assert layer(image).shape == image.shape


def test_sparse_receives_nonzero_new_and_inherited_gradients_without_gamma():
    torch.manual_seed(19)
    layer = SparseChannelAttention(16, 2, False)
    layer.set_sparse_progress(1)
    image = torch.randn(2, 16, 13, 19, requires_grad=True)
    layer(image).square().mean().backward()
    assert layer.mixture_logits.grad.norm() > 0
    assert layer.qkv.weight.grad.norm() > 0
    assert torch.isfinite(image.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())
    assert not any("gamma" in name for name, _ in layer.named_parameters())


@pytest.mark.parametrize("progress", [.2, 1.])
def test_cpu_bf16_finite_forward_and_backward(progress):
    layer = SparseChannelAttention(16, 2, False)
    layer.set_sparse_progress(progress)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = layer(torch.randn(2, 16, 13, 19))
        loss = output.float().square().mean()
    loss.backward()
    assert torch.isfinite(output).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())


def test_exact_dense_operator_fp32_and_bf16():
    original = Attention(16, 2, True)
    sparse = SparseChannelAttention(16, 2, True)
    sparse.load_state_dict(original.state_dict(), strict=False)
    image = torch.randn(2, 16, 13, 19)
    torch.testing.assert_close(original(image), sparse(image), rtol=0, atol=0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(original(image), sparse(image), rtol=0, atol=0)


def test_strict_native_keys_arms_versions_and_official_reinitialization():
    original = Original(**TINY, configuration="original").state_dict()
    model = make()
    with pytest.raises(RuntimeError, match="strict=False"):
        model.load_state_dict(original)
    bad = original.copy()
    del bad[TARGET + ".qkv.weight"]
    with pytest.raises(RuntimeError, match="complete official"):
        model.load_state_dict(bad, strict=False)
    bad = original.copy()
    bad["rgb_extra"] = torch.tensor(0.)
    with pytest.raises(RuntimeError, match="complete official"):
        model.load_state_dict(bad, strict=False)
    with pytest.raises(RuntimeError, match="different sparse attention arm"):
        model.load_state_dict(make("dense").state_dict(), strict=False)
    for missing in [MARKERS[1], "output.weight", TARGET + ".sparse_progress"]:
        bad = copy.deepcopy(model.state_dict())
        del bad[missing]
        with pytest.raises(RuntimeError, match="Incomplete native"):
            model.load_state_dict(bad, strict=False)
    bad = copy.deepcopy(model.state_dict())
    bad[MARKERS[1]].fill_(99)
    with pytest.raises(RuntimeError, match="Incompatible"):
        model.load_state_dict(bad)
    model.set_sparse_progress(1)
    with torch.no_grad():
        model.decoder_level1[2].attn.mixture_logits.add_(3)
    model.load_state_dict(original, strict=False)
    assert model.decoder_level1[2].attn._progress == 0
    assert model.decoder_level1[2].attn.mixture_logits.count_nonzero() == 0


@pytest.mark.parametrize("value", [-.1, 1.1, float("nan"), float("inf")])
def test_reject_invalid_progress_and_corrupt_checkpoint(value):
    layer = SparseChannelAttention(16, 2, False)
    with pytest.raises(ValueError, match="within"):
        layer.set_sparse_progress(value)
    bad = layer.state_dict()
    bad["sparse_progress"] = torch.tensor(value)
    with pytest.raises(RuntimeError, match="serialized"):
        layer.load_state_dict(bad)


def test_checkpoint_preserves_partial_progress_and_cpu_migration():
    layer = SparseChannelAttention(16, 2, False)
    layer.set_sparse_progress(.375)
    recovered = SparseChannelAttention(16, 2, False)
    recovered.load_state_dict(layer.state_dict())
    recovered.to("cpu")
    assert recovered._progress == .375
    image = torch.randn(1, 16, 11, 17)
    torch.testing.assert_close(recovered(image), layer(image), rtol=0, atol=0)
    diagnostics = recovered.diagnostics()
    assert diagnostics["sparse_progress"].item() == .375
    torch.testing.assert_close(sum(diagnostics[f"sparse_mixture_{i}"] for i in range(4)), torch.tensor(1.))


def test_single_channel_head_has_no_empty_topk():
    layer = SparseChannelAttention(4, 4, False)
    layer.set_sparse_progress(1)
    image = torch.randn(1, 4, 5, 7)
    assert torch.isfinite(layer(image)).all()
