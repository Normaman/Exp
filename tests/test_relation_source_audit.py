import copy
import json
import pytest
import torch

from experiments.relation_source_audit import (
    capture_relations, channel_payload, conditions, intervention, paired_contrasts,
    parser, run, spatial_aggregate,
)
from experiments.bottleneck_afem.model import AdaIR


def tiny():
    torch.set_num_threads(2)
    torch.manual_seed(19)
    net = AdaIR(configuration='bottleneck_afem_rfem_afem',dim=8,
                num_blocks=[3,2,2,1],num_refinement_blocks=1,heads=[1,2,4,8]).eval().requires_grad_(False)
    for scale in ('fre1','fre2','fre3'):
        net.get_submodule(scale).para1.fill_(.4)
    return net


@torch.inference_mode()
def test_channel_recomputation_is_native_and_clean_identity_preserves_output():
    model = tiny()
    image = torch.rand(1,3,32,32)
    expected = model(image)
    weights = copy.deepcopy(model.state_dict())
    with capture_relations(model, ['fre2','fre3']) as cache:
        model(image)
    assert all(set(v)=={'q','k'} for v in cache.values())
    for mode in ('clean_q','clean_k','clean_qk'):
        condition = dict(family='channel', mode=mode, targets=['fre2','fre3'])
        with intervention(model, condition, cache):
            actual = model(image)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, weights[key], rtol=0, atol=0)
    assert all(p.grad is None for p in model.parameters())
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


@torch.inference_mode()
def test_clean_qk_uses_only_current_v_and_shuffle_changes_channel_relations():
    model = tiny()
    image, clean = torch.rand(1,3,32,32), torch.rand(1,3,32,32)
    with capture_relations(model, ['fre3']) as cache:
        model(clean)
    stored = {}
    module = model.fre3.channel_cross_agg
    def capture(module, inputs, output):
        q = module.q_dwconv(module.q(inputs[0]))
        k,v = module.kv_dwconv(module.kv(inputs[1])).chunk(2,1)
        stored.update(q=q,k=k,v=v)
    handle = module.register_forward_hook(capture)
    model(image); handle.remove()
    expected = channel_payload(module, cache['fre3']['q'], cache['fre3']['k'], stored['v'])
    results = {}
    for mode in ('clean_qk','clean_qk_shuffle'):
        with intervention(model, dict(family='channel',mode=mode,targets=['fre3']), cache):
            handle = module.register_forward_hook(lambda m,i,o:results.update({mode:o.clone()}))
            model(image); handle.remove()
    torch.testing.assert_close(results['clean_qk'], expected, rtol=0, atol=0)
    assert not torch.allclose(results['clean_qk'],results['clean_qk_shuffle'],rtol=1e-6,atol=1e-8)


@torch.inference_mode()
def test_spatial_aggregation_preserves_constants_and_excludes_padding():
    torch.manual_seed(2)
    value = torch.full((1,4,3,5),3.)
    descriptor = torch.rand_like(value)
    for uniform in (False,True):
        actual, stats = spatial_aggregate(value,descriptor,window=5,uniform=uniform)
        torch.testing.assert_close(actual,value)
        assert 0 < stats['mean_self_weight'] <= 1
    value = torch.zeros(1,4,3,5)
    actual,_ = spatial_aggregate(value,descriptor)
    assert actual.count_nonzero()==0  # A clean descriptor cannot inject clean values.


def test_hooks_removed_after_exception():
    model = tiny()
    with pytest.raises(RuntimeError, match='deliberate'):
        with capture_relations(model,['fre2']):
            raise RuntimeError('deliberate')
    with pytest.raises(RuntimeError, match='deliberate'):
        with intervention(model,dict(family='spatial',mode='uniform',targets=['fre3']),{}):
            raise RuntimeError('deliberate')
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_conditions_and_dry_run_are_read_only(tmp_path):
    output = tmp_path/'audit'
    run(parser().parse_args(['--output',str(output),'--dry-run']))
    assert not output.exists()
    modes = conditions(['fre2','fre3'],['channel','spatial'])
    assert len(modes)==21
    assert len({m['name'] for m in modes})==len(modes)
    assert any(m['targets']==['fre2','fre3'] for m in modes)


def test_invalid_settings_rejected_before_loading_weights(tmp_path):
    for option,value in (('--window','4'),('--temperature','nan'),('--mix','0'),('--patch-size','31')):
        with pytest.raises(ValueError):
            run(parser().parse_args(['--output',str(tmp_path/'out'),option,value,'--dry-run']))


@torch.inference_mode()
def test_all_probe_conditions_finite_on_actual_afem_carrier():
    net = tiny()
    x,y = torch.rand(1,3,32,48),torch.rand(1,3,32,48)
    with capture_relations(net,['fre2','fre3']) as cache:
        net(y)
    state = copy.deepcopy(net.state_dict())
    for condition in conditions(['fre2','fre3'],['channel','spatial']):
        with intervention(net,condition,cache):
            changed = net(x)
        assert changed.shape == x.shape and torch.isfinite(changed).all()
    for key,value in net.state_dict().items():
        torch.testing.assert_close(value,state[key],rtol=0,atol=0)


def test_paired_comparison_is_clean_vs_same_spatial_operator_not_only_native():
    common = dict(carrier='AFEM_source',sample=1,scene='scene1',task='derain',
                  ssim=.9,psnr=30.,delta_ssim=0.,output_change_rms=.01)
    rows = [dict(**common,intervention='fre3__spatial_'+mode,delta_psnr=delta,
                 delta_texture_gradient_mse=gradient) for mode,delta,gradient in
            [('native',.1,-.01),('clean',.3,-.04),('clean_shuffle',.05,-.005),('uniform',.2,-.02)]]
    contrast = {r['intervention']:r for r in paired_contrasts(rows,0)}
    assert contrast['fre3__spatial_clean_MINUS_native']['scene_mean_delta_psnr'] == pytest.approx(.2)
    assert contrast['fre3__spatial_clean_MINUS_uniform']['scene_mean_delta_psnr'] == pytest.approx(.1)
    assert contrast['fre3__spatial_clean_MINUS_native']['delta_texture_gradient_mse'] == pytest.approx(-.03)


def test_cpu_fake_dataset_full_report_resume_and_changed_recipe_rejection(tmp_path,monkeypatch):
    from experiments.adair_skip_matching import runtime
    from experiments.multiscale_tksa import data
    from experiments.star_encoder import runtime as star_runtime
    import experiments.bottleneck_afem.model as model_module
    net = tiny()
    x,y = torch.rand(3,32,32),torch.rand(3,32,32)
    class FakeDataset:
        sample_ids = [dict(de_type=1,clean_id='noise-a.bmp'),dict(de_type=3,clean_id='rain-24.png')]
        def __getitem__(self,index):
            return (['synthetic',self.sample_ids[index]['de_type']],x.clone(),y.clone())
    monkeypatch.setattr(runtime,'inspect_source',lambda p:(dict(seed=20261013),26,'fake-checkpoint-hash'))
    monkeypatch.setattr(runtime,'load_payload',lambda p:net.state_dict())
    monkeypatch.setattr(runtime,'source_digest',lambda:'fake-source-hash')
    monkeypatch.setattr(star_runtime,'training_data_digest',lambda:'fake-data-hash')
    monkeypatch.setattr(data,'FiveTaskDataset',lambda args:FakeDataset())
    monkeypatch.setattr(model_module,'AdaIR',lambda **kw:copy.deepcopy(net))
    output = tmp_path/'audit'
    argv = ['--output',str(output),'--device','cpu','--max-per-task','1','--patch-size','32',
            '--bootstrap','0','--save-images-per-task','1','--resume']
    run(parser().parse_args(argv))
    complete = json.loads((output/'audit_complete.json').read_text())
    assert complete['samples']==2 and complete['conditions']==21 and complete['no_training']
    records = (output/'records.json').read_bytes()
    assert len(json.loads(records)['records'])==42
    assert (output/'paired_contrasts.csv').is_file()
    assert len(list((output/'images').rglob('*.png')))==46
    run(parser().parse_args(argv))
    assert (output/'records.json').read_bytes()==records
    with pytest.raises(RuntimeError,match='changed'):
        run(parser().parse_args(argv+['--mix','.5']))
