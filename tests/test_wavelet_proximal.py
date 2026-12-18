import copy
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.wavelet_proximal.operators import (
    ARMS, AUDITS, ProximalCore, TiedDictionary, pack_bands, unpack_bands,
    soft_threshold, haar_analysis, haar_synthesis)
from experiments.wavelet_proximal.model import AdaIR, Source, optimizer_groups, MARKERS


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('shape', [(2, 8, 7, 9), (1, 3, 8, 10), (1, 2, 1, 1)])
def test_pack_and_haar_are_exact(shape):
    x = torch.randn(shape, requires_grad=True)
    bands, size = haar_analysis(x)
    y = haar_synthesis(unpack_bands(pack_bands(bands)), size)
    torch.testing.assert_close(y, x)
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


@pytest.mark.parametrize('channels', [3, 8, 16])
def test_dictionary_adjoint_and_conservative_step(channels):
    torch.manual_seed(12)
    layer = TiedDictionary(channels)
    # Nontrivial spatial kernels, not only the initial center transform.
    with torch.no_grad():
        layer.weight.add_(.01 * torch.randn_like(layer.weight))
    z, a = torch.randn(2, 4*channels, 5, 7), torch.randn(2, 4*channels, 5, 7)
    torch.testing.assert_close((layer.analysis(z)*a).sum(), (z*layer.synthesis(a)).sum(), rtol=1e-5, atol=2e-5)
    bound = layer.lipschitz_bound().repeat_interleave(layer.width)[None, :, None, None]
    assert layer.analysis(z).square().sum() <= (bound*z.square()).sum() + 1e-4
    error = z-layer.synthesis(a)
    updated = a + .9/bound*layer.analysis(error)
    assert (z-layer.synthesis(updated)).square().sum() <= error.square().sum()


def test_soft_threshold_is_prox_not_a_gate():
    x = torch.tensor([-3., -1., 0., 1., 3.])
    torch.testing.assert_close(soft_threshold(x, torch.tensor(1.)), torch.tensor([-2., 0., 0., 0., 2.]))


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('amp', [False, True])
def test_core_forward_backward_no_missing_gradients(arm, amp):
    core = ProximalCore(8, arm)
    x = torch.randn(2, 8, 7, 9, requires_grad=True)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        y = core(x)
    assert y.shape == x.shape and y.dtype == x.dtype and torch.isfinite(y).all()
    y.square().mean().backward()
    for name, parameter in core.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    assert core.dictionary.weight.grad.abs().sum() > 0
    assert core.step_logits.grad.abs().sum() > 0
    if arm == 'conditional':
        assert core.log_lambda.grad.abs().sum() > 0
        assert core.condition[-1].weight.grad.abs().sum() > 0
    else:
        assert core.log_lambda.grad.abs().sum() == 0
        assert core.condition[-1].weight.grad.abs().sum() == 0


def test_initial_no_shrink_matches_two_gradient_iterations():
    core = ProximalCore(8, 'no_shrink')
    x = torch.randn(1, 8, 6, 8)
    eta = .99*.9/(1.0001+1e-6)
    # Hadamard dictionary initially orthogonal and only center-supported.
    torch.testing.assert_close(core(x), x*(1-(1-eta)**2), rtol=1e-5, atol=1e-6)


def test_interventions_are_effective_and_reversible():
    torch.manual_seed(3)
    core = ProximalCore(8)
    core.collect_diagnostics = True
    x = torch.randn(1, 8, 9, 11)
    expected = core(x)
    assert core.latest_stats['first_residual_rms'] > core.latest_stats['reconstruction_residual_rms']
    assert core.latest_stats['threshold_mean'] > 0
    for mode in AUDITS:
        if mode in ('native', 'bypass_fre'):
            continue
        core.audit_mode = mode
        y = core(x)
        assert torch.isfinite(y).all()
        if mode == 'identity_restorer':
            assert torch.equal(y, x)
        else:
            assert (y-expected).abs().max() > 1e-7, mode
    core.audit_mode = 'native'
    assert torch.equal(core(x), expected)


OPTS = dict(dim=8, num_blocks=[3, 2, 1, 1], num_refinement_blocks=1, heads=[1, 1, 2, 4])


def source_state():
    torch.manual_seed(22)
    source = Source(**OPTS)
    with torch.no_grad():
        for i in (1, 2, 3):
            getattr(source, f'fre{i}').para1.fill_(.2)
            getattr(source, f'fre{i}').para2.fill_(.02)
    return source, copy.deepcopy(source.state_dict())


def test_source_preservation_arm_markers_and_fitting_path():
    _, state = source_state()
    models = [AdaIR(**OPTS, configuration='wavelet_proximal_'+arm, source_state=state) for arm in ARMS]
    a, b = models
    for key, value in a.state_dict().items():
        if key != MARKERS[1]:
            assert torch.equal(value, b.state_dict()[key]), key
        if not key.startswith(('fre1.', 'fre2.', 'fre3.')) and key not in MARKERS:
            assert torch.equal(value, state[key]), key
    x = torch.rand(1, 3, 32, 40)
    with torch.no_grad():
        assert not torch.equal(a(x), b(x))
    for model in models:
        groups = optimizer_groups(model, 5e-6, 1e-5, 2e-4, fitting=True)
        assert [g['name'] for g in groups] == ['new_recovery']
        assert model.fre1.core.fitting and not model.fre1.para1.requires_grad
        for level in (1, 2, 3):
            fre = getattr(model, f'fre{level}')
            assert not any(hasattr(fre, n) for n in ('frequency_refine', 'channel_cross_l', 'channel_cross_h', 'channel_cross_agg', 'conv1'))
    with torch.no_grad():
        assert torch.equal(a(x), b(x))
    for model in models:
        groups = optimizer_groups(model, 5e-6, 1e-5, 5e-5)
        assert [g['lr'] for g in groups] == [5e-6, 1e-5, 5e-5]
        assert not model.fre1.core.fitting and model.patch_embed.proj.weight.requires_grad
        with pytest.raises(RuntimeError):
            model.load_state_dict((b if model is a else a).state_dict())


def test_model_full_backward_and_checkpoint_roundtrip():
    _, state = source_state()
    model = AdaIR(**OPTS, source_state=state)
    optimizer_groups(model, 5e-6, 1e-5, 5e-5)
    image = torch.rand(1, 3, 32, 40)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        prediction = model(image)
    (prediction.float()-image).abs().mean().backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    other = AdaIR(**OPTS)
    other.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(other(image), model(image), rtol=0, atol=0)


def test_registry_is_opt_in_and_evaluator_imports():
    from experiments.wavelet_proximal import register_models
    from utils.model_factory import MODEL_MODULES
    register_models()
    assert MODEL_MODULES['cart_ablation_wavelet_proximal_conditional'] == 'experiments.wavelet_proximal.model'
    from experiments.wavelet_proximal import train, evaluate, prepare, run
    assert run.parser().parse_args([]).epochs == 30
    assert run.parser().parse_args([]).arms == list(ARMS)


def test_shared_fit_runs_once_and_float_weights_are_identical(tmp_path, monkeypatch):
    from experiments.wavelet_proximal import prepare
    from experiments.band_channel_recovery.prepare import save
    from experiments.coherent_band_recovery.training import identity
    from utils.evaluation_progress import atomic_json, file_digest
    monkeypatch.setattr(prepare, 'directories', lambda cfg:(tmp_path/cfg['arm'], tmp_path/'weights'/cfg['arm']))
    monkeypatch.setattr(prepare, 'AdaIR', lambda **kw:AdaIR(**OPTS, **kw))
    calls = []
    def fake_fit(cfg, directory):
        calls.append(cfg['arm'])
        model = AdaIR(**OPTS, configuration='wavelet_proximal_no_shrink')
        path = directory/'prepared.pt'
        save(path, model, preparation_signature=identity(cfg), selected_fit_update=4)
        atomic_json(directory/'report.json', dict(complete=True,
            preparation_signature=identity(cfg), prepared_sha256=file_digest(path), selected_fit_update=4))
        return path
    monkeypatch.setattr(prepare, '_prepare', fake_fit)
    paths = [prepare.prepare(dict(arm=a, seed=2)) for a in ARMS]
    assert calls == ['no_shrink']
    records = [json.loads((p.parent/'report.json').read_text()) for p in paths]
    assert records[0]['float_tensors_sha256'] == records[1]['float_tensors_sha256']
    assert records[0]['common_sha256'] == records[1]['common_sha256']
    for arm, path in zip(ARMS, paths):
        assert prepare.verified_prepared(dict(arm=arm, seed=2)) == path
    # Source/recipe differences must never reuse this common fit.
    with pytest.raises(RuntimeError):
        prepare.verified_prepared(dict(arm='conditional', seed=3))


def test_native_lightning_resume_preserves_optimizer_and_epoch(tmp_path,monkeypatch):
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader
    from experiments.wavelet_proximal import train as module
    from experiments.coherent_band_recovery.training import identity
    from experiments.band_channel_recovery.prepare import save
    from train_experiment import make_latest_checkpoint
    source,state=source_state()
    source_path=tmp_path/'source.pt'
    torch.save(dict(state_dict=state),source_path)
    cfg=dict(arm='conditional',seed=1,init_ckpt=str(source_path),tag='smoke',epochs=2,
        backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,source_sha256='synthetic',
        patch_size=32,train_root=str(tmp_path),lists_sha256={},code_sha256={},
        intervention_crops_per_task=1,updates_per_epoch=1)
    net=AdaIR(**OPTS,source_state=state)
    prepared=tmp_path/'prepared.pt'
    save(prepared,net,preparation_signature=identity(cfg),selected_fit_update=0)
    monkeypatch.setattr(module,'AdaIR',lambda **kw:AdaIR(**OPTS,**kw))
    monkeypatch.setattr(module,'Source',lambda:Source(**OPTS))
    monkeypatch.setattr(module,'directories',lambda cfg:(tmp_path,tmp_path/'weights'))
    gen=torch.Generator().manual_seed(341)
    training=[(['train',1,'key'],torch.rand(3,32,32,generator=gen),torch.rand(3,32,32,generator=gen))]
    validation=[([str(t),t,str(t)],torch.rand(3,32,32,generator=gen),torch.rand(3,32,32,generator=gen)) for t in (1,3,4,5,6)]
    class Data(pl.LightningDataModule):
        def __init__(self,start):
            super().__init__();self.start_epoch=start;self.sampler=SimpleNamespace(last_iterator_epoch=start)
        def train_dataloader(self):return DataLoader(training,batch_size=1)
        def val_dataloader(self):return DataLoader(validation,batch_size=1)
    def trainer(total):
        return pl.Trainer(accelerator='cpu',devices=1,max_epochs=total,logger=False,
            callbacks=[make_latest_checkpoint(tmp_path/'weights')],enable_progress_bar=False,
            enable_model_summary=False,num_sanity_val_steps=-1 if total==1 else 0,default_root_dir=tmp_path)
    first=module.StudyExperiment(cfg,prepared)
    trainer(1).fit(first,datamodule=Data(0))
    saved=tmp_path/'weights/last.ckpt'
    resumed=module.StudyExperiment(cfg,prepared)
    tr=trainer(2)
    tr.fit(resumed,datamodule=Data(1),ckpt_path=str(saved),weights_only=False)
    out=torch.load(saved,map_location='cpu',weights_only=False)
    assert out['epoch']==1 and out['global_step']==2 and tr.global_step==2
    assert out.get('lr_schedulers',[])==[]
    assert [g['lr'] for g in out['optimizer_states'][0]['param_groups']]==[5e-6,1e-5,5e-5]
    for slot in out['optimizer_states'][0]['state'].values():
        assert int(slot['step'])==2
    assert json.loads((tmp_path/'initial_metrics.json').read_text())['phase_epoch']==0
    assert len(json.loads((tmp_path/'history.json').read_text()))==2
    bad=copy.deepcopy(out)
    bad['wavelet_proximal_recipe_sha256']='changed'
    with pytest.raises(RuntimeError):
        resumed.on_load_checkpoint(bad)


def test_preparation_hash_and_partial_run_guards(tmp_path,monkeypatch):
    from experiments.wavelet_proximal import prepare
    from experiments.coherent_band_recovery.training import identity
    from utils.evaluation_progress import atomic_json,file_digest
    cfg=dict(arm='no_shrink')
    monkeypatch.setattr(prepare,'directories',lambda cfg:(tmp_path,tmp_path/'weights'))
    directory=tmp_path/'preparation'
    directory.mkdir()
    path=directory/'prepared.pt'
    torch.save(dict(dummy=1),path)
    atomic_json(directory/'report.json',dict(complete=False,preparation_signature=identity(cfg),prepared_sha256=file_digest(path)))
    with pytest.raises(RuntimeError):prepare.verified_prepared(cfg)
    with pytest.raises(RuntimeError):prepare.prepare(cfg)
    atomic_json(directory/'report.json',dict(complete=True,preparation_signature=identity(cfg),prepared_sha256=file_digest(path)))
    assert prepare.verified_prepared(cfg)==path
    with pytest.raises(RuntimeError):prepare.verified_prepared(dict(arm='conditional'))


def test_cli_dry_run_both_arms_has_no_training_or_results(tmp_path):
    import subprocess
    import sys
    from experiments.cross_band_kernel.run import LISTS
    from experiments.wavelet_proximal.run import ROOT
    train=tmp_path/'Train'
    for name in ('Denoise','Derain/rainy','Derain/gt','Dehaze/synthetic','Dehaze/original',
                 'Deblur/blur','Deblur/sharp','Enhance/low','Enhance/gt'):
        (train/name).mkdir(parents=True,exist_ok=True)
    lists=tmp_path/'lists'
    for name in LISTS:
        path=lists/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('synthetic-list-for-read-only-cli-test\n')
    source=tmp_path/'source.pt'
    torch.save(dict(synthetic=True),source)
    tag='dry-run-'+tmp_path.name
    result=subprocess.run([sys.executable,'-m','experiments.wavelet_proximal.run',
        '--dry-run','--init-ckpt',str(source),'--train-root',str(train),'--lists-root',str(lists),
        '--tag',tag],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert '30 NEW epochs EACH; 60 total arm-epochs' in result.stdout
    assert '384 updates/epoch' in result.stdout
    assert not (ROOT/'experiment_results/wavelet_proximal'/tag).exists()
