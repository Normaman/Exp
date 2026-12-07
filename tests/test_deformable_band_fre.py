import copy
import json
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from net.model_original import FreRefine
from experiments.deformable_band_fre.operators import SampledFreRefine, bilinear_values, ARMS, CENTER
from experiments.deformable_band_fre.model import AdaIR, optimizer_groups, is_new
from experiments.bottleneck_afem.model import AdaIR as Source


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads(); torch.set_num_threads(2)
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


def test_bilinear_sampling_against_grid_sample_and_integer_exactness():
    value = torch.randn(2, 4, 3, 7, 9, dtype=torch.double, requires_grad=True)
    y = (torch.rand(2, 4, 2, 9, 9, dtype=torch.double) * 10 - 2).requires_grad_()
    x = (torch.rand_like(y) * 12 - 2).requires_grad_()
    sampled = bilinear_values(value, y, x)
    grid = torch.stack((2 * x / 8 - 1, 2 * y / 6 - 1), -1).reshape(8, 2, 81, 2)
    reference = F.grid_sample(value.reshape(8, 3, 7, 9), grid, padding_mode='border', align_corners=True)
    reference = reference.reshape(2, 4, 3, 2, 9, 9)
    assert torch.allclose(sampled, reference, atol=1e-12)
    grad = torch.autograd.grad(sampled.square().mean(), (value, y, x), retain_graph=True)
    expected = torch.autograd.grad(reference.square().mean(), (value, y, x))
    for a, b in zip(grad, expected):
        assert torch.allclose(a, b, atol=1e-12)
    yy = torch.arange(7)[None, None, :, None, None].expand(2, 4, 7, 9, 1).float()
    xx = torch.arange(9)[None, None, None, :, None].expand_as(yy).float()
    assert torch.equal(bilinear_values(value.float(), yy, xx)[..., 0], value.float())


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('shape', [(2, 16, 7, 9), (1, 16, 1, 1)])
@pytest.mark.parametrize('amp', [False, True])
def test_original_function_at_initialization_shapes_and_gradients(arm, shape, amp):
    old = FreRefine(16)
    core = SampledFreRefine(old, arm, row_chunk=3)
    if arm == 'fixed':
        core.sampling.offset_head.requires_grad_(False)
    current, low, high = [torch.randn(shape) for _ in range(3)]
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        expected = old(low, high)
        actual = core(current, low, high)
    assert torch.equal(actual, expected)
    (actual - torch.randn_like(actual)).square().mean().backward()
    for name, p in core.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert core.sampling.coefficient_head.weight.grad.norm() > 0
    if arm == 'deformable' and shape[-1] > 1:
        assert core.sampling.offset_head.weight.grad.norm() > 0


def opened(arm='deformable'):
    core = SampledFreRefine(FreRefine(16), arm, row_chunk=3)
    with torch.no_grad():
        core.sampling.coefficient_head.weight.normal_(std=.03)
        core.sampling.offset_head.weight.normal_(std=.03)
    return core


def test_no_cross_batch_or_value_group_leakage():
    # Test the value transport independently of the global/channel prior and
    # the condition generator, which legitimately mix feature channels.
    core = opened()
    value = torch.randn(2, 16, 7, 9)
    prior = torch.ones(2, 16, 7, 9)
    coefficient = torch.randn(2, 4, 9, 7, 9) * .03
    offsets = torch.randn(2, 4, 9, 2, 7, 9) * .1
    a = core._aggregate(value, prior, coefficient, offsets)
    b = torch.cat([core._aggregate(value[i:i+1], prior[i:i+1], coefficient[i:i+1], offsets[i:i+1]) for i in range(2)])
    assert torch.equal(a, b)
    changed = value.clone(); changed[:, 4:8] += 10
    c = core._aggregate(changed, prior, coefficient, offsets)
    assert torch.equal(a[:, :4], c[:, :4]) and torch.equal(a[:, 8:], c[:, 8:])


def test_chunked_recomputation_matches_full_values_and_gradients():
    core = opened()
    x, l, h = [torch.randn(2, 16, 7, 9) for _ in range(3)]
    actual = core(x, l, h)
    actual.square().mean().backward()
    gradients = {n:p.grad.clone() for n,p in core.named_parameters()}
    core.zero_grad(set_to_none=True); core.row_chunk = 100
    expected = core(x, l, h)
    expected.square().mean().backward()
    assert torch.allclose(actual, expected, atol=1e-6)
    for n,p in core.named_parameters():
        assert torch.allclose(gradients[n],p.grad,atol=2e-6,rtol=2e-5), n


def test_offsets_and_condition_interventions_change_effective_values():
    core = opened()
    x, l, h = [torch.randn(2, 16, 7, 9) for _ in range(3)]
    native = core(x,l,h)
    for mode in ('zero_offsets','mean_offsets','shuffle_offsets','zero_coefficients',
                 'center_only','no_condition','shuffle_condition'):
        core.audit_mode = mode
        assert (core(x,l,h)-native).abs().max() > 1e-6, mode
    core.audit_mode = 'center_only'
    old = FreRefine(16)
    old.SpatialGate.load_state_dict(core.SpatialGate.state_dict())
    old.ChannelGate.load_state_dict(core.ChannelGate.state_dict())
    old.proj.load_state_dict(core.proj.state_dict())
    assert torch.equal(core(x,l,h),old(l,h))
    core.audit_mode = 'native'; core.collect_diagnostics = True
    core(x,l,h)
    assert all(torch.isfinite(v) for v in core.latest_stats.values())
    assert 0 < core.latest_stats['offset_absmean'] <= 4


def test_fixed_and_zero_offsets_are_same_after_nontrivial_coefficient_learning():
    deform = opened()
    fixed = SampledFreRefine(FreRefine(16),'fixed')
    fixed.load_state_dict(deform.state_dict())
    x,l,h = [torch.randn(1,16,7,9) for _ in range(3)]
    deform.audit_mode = 'zero_offsets'
    assert torch.equal(deform(x,l,h),fixed(x,l,h))


@pytest.mark.parametrize('arm', ARMS)
def test_all_source_tensors_and_output_preserved_and_active_gradient_coverage(arm):
    source,opts = tiny();state=source.state_dict()
    net=AdaIR(**opts,configuration='deformable_band_fre_'+arm,source_state=state)
    for k,v in state.items():
        assert torch.equal(net.state_dict()[k],v), k
    optimizer_groups(net,5e-6,1e-5,5e-5)
    x=torch.rand(1,3,32,40)
    net.eval()
    assert torch.equal(net(x),source(x))
    net.train();net(x).square().mean().backward()
    for n,p in net.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(),n
        else:
            assert p.grad is None,n
    if arm=='deformable':
        for i in (1,2,3):
            assert getattr(net,f'fre{i}').frequency_refine.sampling.offset_head.weight.grad.norm()>0


def test_native_markers_common_new_seed_and_budget_guard():
    source,opts=tiny();state=source.state_dict()
    fixed=AdaIR(**opts,configuration='deformable_band_fre_fixed',source_state=state)
    deform=AdaIR(**opts,configuration='deformable_band_fre_deformable',source_state=state)
    for n,p in fixed.named_parameters():
        if is_new(n):assert torch.equal(p,dict(deform.named_parameters())[n])
    assert sum(p.numel() for p in fixed.parameters())==sum(p.numel() for p in deform.parameters())
    with pytest.raises(RuntimeError,match='arm/version'):deform.load_state_dict(fixed.state_dict())
    from experiments.deformable_band_fre.run import parser,recipe
    args=parser().parse_args([])
    assert args.epochs==10 and args.arms==list(ARMS)
    args.batch_size,args.accumulate_grad_batches=32,1
    with pytest.raises(ValueError,match='batch8'):recipe(args,'deformable')


@pytest.mark.parametrize('arm', ARMS)
def test_synthetic_lightning_initial_gate_reports_interventions_and_native_resume(tmp_path,monkeypatch,arm):
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader
    from experiments.deformable_band_fre import train as training
    source,opts=tiny();state=source.state_dict()
    path=tmp_path/'source.pt';torch.save(dict(state_dict=state),path)
    epochs=5 if arm=='deformable' else 1
    cfg=dict(arm=arm,seed=1,init_ckpt=str(path),tag='smoke',epochs=epochs,
        backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,source_sha256='smoke',
        patch_size=32,train_root=str(tmp_path),lists_sha256={},code_sha256={},initial_atol=1e-6,
        intervention_crops_per_task=1,updates_per_epoch=1)
    original_model,original_source=training.AdaIR,training.Source
    monkeypatch.setattr(training,'AdaIR',lambda **kw:original_model(**opts,**kw))
    monkeypatch.setattr(training,'Source',lambda:original_source(**opts))
    result=tmp_path/'results';result.mkdir()
    monkeypatch.setattr(training,'directories',lambda cfg:(result,tmp_path/'weights'))
    module=training.StudyExperiment(cfg)
    class Data(pl.LightningDataModule):
        start_epoch=0;sampler=SimpleNamespace(last_iterator_epoch=0)
        def train_dataloader(self):
            return DataLoader([(['train',1,'key'],torch.rand(3,32,32),torch.rand(3,32,32))],batch_size=1)
        def val_dataloader(self):
            return DataLoader([([str(t),t,str(t)],torch.rand(3,32,32),torch.rand(3,32,32)) for t in (1,3,4,5,6)],batch_size=1)
    trainer=pl.Trainer(accelerator='cpu',devices=1,max_epochs=epochs,logger=False,
        enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,
        num_sanity_val_steps=-1,default_root_dir=tmp_path)
    trainer.fit(module,datamodule=Data())
    initial=json.loads((result/'initial_scale_audit.json').read_text())
    assert initial['status']=='passed' and initial['max_source_abs_error']<=1e-6
    history=json.loads((result/'history.json').read_text())
    assert len(history)==epochs and history[-1]['global_step']==epochs
    assert 'derain_source_keep_gradient_mae' in history[-1]['mechanism']
    if epochs==5:assert len(history[-1]['interventions'])==14
    saved={};module.on_save_checkpoint(saved);module.on_load_checkpoint(saved)
    with pytest.raises(RuntimeError):
        module.on_load_checkpoint(dict(saved,deformable_band_fre_recipe_sha256='bad'))
