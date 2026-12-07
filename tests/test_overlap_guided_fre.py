import copy
import json
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from net.model_original import FreRefine
from experiments.overlap_guided_fre.operators import OverlapRecovery, ARMS
from experiments.overlap_guided_fre.model import AdaIR, MARKERS, is_core, is_guide, optimizer_groups
from experiments.overlap_guided_fre.prepare import signature, TeacherFeatures, normalized_feature_loss
from experiments.bottleneck_afem.model import AdaIR as Source


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def tiny():
    opts = dict(dim=8, num_blocks=[3, 2, 1, 1], num_refinement_blocks=1, heads=[1, 1, 2, 4])
    source = Source(**opts).eval()
    with torch.no_grad():
        for i in (1, 2, 3):
            getattr(source, f'fre{i}').para1.fill_(.2)
            getattr(source, f'fre{i}').para2.fill_(.02)
    return source, opts


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('shape', [(2, 16, 9, 13), (1, 16, 1, 1)])
def test_shapes_finite_gradients_and_nonzero_main_payload(arm, shape):
    core = OverlapRecovery(FreRefine(16), 2, arm, chunk=2)
    x, low, high = [torch.randn(shape) for _ in range(3)]
    out = core(x, low, high)
    assert out.shape == x.shape and torch.isfinite(out).all()
    (out - torch.randn_like(out)).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
    assert core.kv.weight.grad.norm() > 0
    assert core.guide_delta.weight.grad.norm() > 0
    assert core.project_out.weight.grad.norm() > 0
    assert out.square().mean() > 0


def test_exact_window_layout_and_aligned_value_mapping():
    core = OverlapRecovery(FreRefine(16), 2, 'guided')
    x = torch.arange(2 * 16 * 16 * 24).reshape(2, 16, 16, 24).float()
    q = core._queries(x)
    v = core._neighbors(x)
    assert torch.equal(q, v[:, :, core.aligned_key])
    assert q.shape == (12, 2, 64, 8)
    # Position bias range is valid for queries0..7 vs keys-2..9.
    assert core.relative_index.min() == 0
    assert core.relative_index.max() == core.relative_bias.shape[0] - 1


def test_padding_mask_does_not_dilute_constant_values():
    core = OverlapRecovery(FreRefine(16), 2, 'spatial')
    class Zero(nn.Module):
        def forward(self, x):
            return x * 0
    core.ffn = Zero()
    with torch.no_grad():
        core.q.weight.zero_()
        core.kv.weight.zero_()
        for c in range(16):
            core.kv.weight[16 + c, c, 0, 0] = 1
        core.kv_dw.weight.zero_()
        core.kv_dw.weight[:, 0, 1, 1] = 1
        nn.init.dirac_(core.project_out.weight)
        core.project_out.bias.zero_()
    for h, w in [(1, 1), (7, 9), (16, 24)]:
        x = torch.arange(16).float()[None, :, None, None].expand(1, 16, h, w).contiguous()
        expected = core.norm(x)
        assert torch.allclose(core(x, x, x), expected, atol=2e-6)


@pytest.mark.parametrize('amp', [False, True])
def test_batch_independence_chunk_equivalence_and_bf16(amp):
    core = OverlapRecovery(FreRefine(16), 2, 'guided', chunk=1)
    x, low, high = [torch.randn(2, 16, 9, 13) for _ in range(3)]
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        together = core(x, low, high)
        separate = torch.cat([core(x[i:i + 1], low[i:i + 1], high[i:i + 1]) for i in range(2)])
        core.chunk = 64
        all_windows = core(x, low, high)
    tolerance = 3e-3 if amp else 2e-6
    assert torch.allclose(together, separate, atol=tolerance, rtol=tolerance)
    assert torch.allclose(together, all_windows, atol=tolerance, rtol=tolerance)
    all_windows.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())


def test_guide_and_spatial_interventions_have_real_effect_after_condition_learning():
    core = OverlapRecovery(FreRefine(16), 2, 'guided')
    with torch.no_grad():
        core.guide_delta.weight.normal_(std=.1)
    x, low, high = [torch.randn(2, 16, 9, 13) for _ in range(3)]
    native = core(x, low, high)
    for mode in ('no_guidance', 'mean_guidance', 'shuffle_guidance', 'uniform_attention',
                 'shuffle_attention', 'identity_attention', 'bypass_core'):
        core.audit_mode = mode
        assert (core(x, low, high) - native).abs().max() > 1e-6, mode
    core.audit_mode = 'native'
    core.collect_diagnostics = True
    core(x, low, high)
    assert all(torch.isfinite(v) for v in core.latest_stats.values())
    assert core.latest_stats['condition_relative_rms'] > 0


def test_perturbing_one_window_does_not_reach_disjoint_distant_window():
    core = OverlapRecovery(FreRefine(16), 2, 'guided')
    x = torch.randn(1, 16, 32, 32)
    original = core(x, x, x)
    changed = x.clone()
    changed[:, :, :2, :2] += 10 * torch.randn_like(changed[:, :, :2, :2])
    altered = core(changed, x, x)
    assert torch.equal(original[:, :, 24:, 24:], altered[:, :, 24:, 24:])


def test_spatial_control_ignores_real_guides_even_after_condition_projection_updates():
    core = OverlapRecovery(FreRefine(16), 2, 'spatial')
    with torch.no_grad():
        core.guide_delta.weight.normal_(std=.1)
    x, low, high = [torch.randn(1, 16, 9, 13) for _ in range(3)]
    assert torch.equal(core(x, low, high), core(x, low * 4, high + 10))


@pytest.mark.parametrize('amp', [False, True])
def test_shared_preparation_is_exact_between_arms_not_claimed_source_equivalent(amp):
    source, opts = tiny()
    spatial = AdaIR(**opts, configuration='overlap_guided_fre_spatial', source_state=source.state_dict()).eval()
    with torch.no_grad():
        # Nontrivial selected fit function, condition projections stay zero.
        for i in (1, 2, 3):
            getattr(spatial, f'fre{i}').frequency_refine.q.weight.add_(.01)
    guided = AdaIR(**opts, configuration='overlap_guided_fre_guided').eval()
    guided.load_common_preparation(spatial.state_dict())
    x = torch.rand(1, 3, 32, 40)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        assert torch.equal(spatial(x), guided(x))
    assert sum(p.numel() for p in spatial.parameters()) == sum(p.numel() for p in guided.parameters())
    with pytest.raises(RuntimeError, match='arm/version'):
        guided.load_state_dict(spatial.state_dict())
    bad = copy.deepcopy(spatial.state_dict())
    bad['fre1.frequency_refine.guide_delta.weight'][0, 0, 0, 0] = 1
    with pytest.raises(RuntimeError, match='zero'):
        guided.load_common_preparation(bad)
    assert signature(dict(arm='spatial', seed=1)) == signature(dict(arm='guided', seed=1))
    assert signature(dict(arm='spatial', seed=1)) != signature(dict(arm='spatial', seed=2))


@pytest.mark.parametrize('arm', ARMS)
def test_retained_tensors_and_active_optimizer_gradients(arm):
    source, opts = tiny()
    state = source.state_dict()
    net = AdaIR(**opts, configuration='overlap_guided_fre_' + arm, source_state=state)
    for name, value in state.items():
        if not is_core(name):
            assert torch.equal(net.state_dict()[name], value), name
    for i in (1, 2, 3):
        fre = getattr(net, f'fre{i}')
        assert hasattr(fre, 'channel_cross_agg') and hasattr(fre, 'band_cutoff')
        assert not hasattr(fre.frequency_refine, 'ChannelGate')
        assert torch.equal(fre.frequency_refine.project_out.weight, getattr(source, f'fre{i}').frequency_refine.proj.weight)
    optimizer_groups(net, 5e-6, 1e-5, 5e-5)
    net(torch.rand(1, 3, 32, 40)).square().mean().backward()
    for name, p in net.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
        else:
            assert p.grad is None, name
        if is_guide(name):
            assert p.requires_grad == (arm == 'guided'), name


def test_shared_fitting_can_only_change_replacement_not_source_or_condition():
    source, opts = tiny()
    net = AdaIR(**opts, configuration='overlap_guided_fre_spatial', source_state=source.state_dict())
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    for name, p in net.named_parameters():
        p.requires_grad_(is_core(name) and '.guide_delta.' not in name)
    capture = TeacherFeatures(source)
    try:
        with torch.no_grad():
            source(torch.rand(1, 3, 32, 40))
        normalized_feature_loss(net, capture.pairs).backward()
        optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.)
        optimizer.step()
        assert any(not torch.equal(before[n], p) for n, p in net.named_parameters() if p.requires_grad)
        for n, p in net.named_parameters():
            if not p.requires_grad:
                assert torch.equal(before[n], p)
        net.load_common_preparation(net.state_dict())
    finally:
        capture.close()


def test_budget_guard_registry_defaults():
    from experiments.overlap_guided_fre.run import parser, recipe
    from experiments.overlap_guided_fre import register_models
    from utils.model_factory import MODEL_MODULES
    args = parser().parse_args([])
    assert args.arms == ['spatial', 'guided'] and args.epochs == 30
    args.batch_size, args.accumulate_grad_batches = 32, 1
    with pytest.raises(ValueError, match='batch8'):
        recipe(args, 'guided')
    register_models()
    assert MODEL_MODULES['cart_ablation_overlap_guided_fre_guided'] == 'experiments.overlap_guided_fre.model'


@pytest.mark.parametrize('arm', ARMS)
def test_synthetic_lightning_reports_interventions_resume_and_source_regions(tmp_path, monkeypatch, arm):
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader
    from experiments.overlap_guided_fre import train as training
    source, opts = tiny()
    state = source.state_dict()
    path = tmp_path / 'source.pt'
    torch.save(dict(state_dict=state), path)
    epochs = 5 if arm == 'guided' else 1
    cfg = dict(arm=arm, seed=1, init_ckpt=str(path), tag='smoke', epochs=epochs,
        backbone_lr=5e-6, retained_lr=1e-5, new_lr=5e-5, source_sha256='smoke',
        patch_size=32, train_root=str(tmp_path), lists_sha256={}, code_sha256={},
        intervention_crops_per_task=1, updates_per_epoch=1)
    prepared = tmp_path / 'prepared.pt'
    shared = AdaIR(**opts, configuration='overlap_guided_fre_spatial', source_state=state)
    torch.save(dict(state_dict={'net.' + k: v for k, v in shared.state_dict().items()},
        preparation_only=True, preparation_signature=signature(cfg)), prepared)
    original_model, original_source = training.AdaIR, training.Source
    monkeypatch.setattr(training, 'AdaIR', lambda **kw: original_model(**opts, **kw))
    monkeypatch.setattr(training, 'Source', lambda: original_source(**opts))
    results = tmp_path / 'results'
    results.mkdir()
    monkeypatch.setattr(training, 'directories', lambda cfg: (results, tmp_path / 'weights'))
    module = training.StudyExperiment(cfg, prepared)
    class Data(pl.LightningDataModule):
        start_epoch = 0
        sampler = SimpleNamespace(last_iterator_epoch=0)
        def train_dataloader(self):
            return DataLoader([(['train', 1, 'key'], torch.rand(3, 32, 32), torch.rand(3, 32, 32))], batch_size=1)
        def val_dataloader(self):
            return DataLoader([([str(t), t, str(t)], torch.rand(3, 32, 32), torch.rand(3, 32, 32))
                               for t in (1, 3, 4, 5, 6)], batch_size=1)
    trainer = pl.Trainer(accelerator='cpu', devices=1, max_epochs=epochs, logger=False,
        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
        num_sanity_val_steps=-1, default_root_dir=tmp_path)
    trainer.fit(module, datamodule=Data())
    history = json.loads((results / 'history.json').read_text())
    assert len(history) == epochs and history[-1]['global_step'] == epochs
    assert 'derain_source_keep_gradient_mae' in history[-1]['mechanism']
    if epochs == 5:
        assert len(history[-1]['interventions']) == 12
        assert (results / 'five_epoch_report.json').exists()
    record = {}
    module.on_save_checkpoint(record)
    module.on_load_checkpoint(record)
    with pytest.raises(RuntimeError):
        module.on_load_checkpoint(dict(record, overlap_guided_fre_recipe_sha256='bad'))
