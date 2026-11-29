import copy
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange
import lightning.pytorch as pl
from torch.utils.data import Dataset, DataLoader, Sampler

from net.model_frequency_expert_ablation import AdaIR as Official
from net.model_original import Attention
from experiments.reference_recovery.operators import ReferenceAttention
from experiments.value_source.model import AdaIR, ARMS, TARGET
from experiments.value_source.operators import ValueSourceAttention
from experiments.value_source.run import parser, configuration, train_command
from experiments.value_source.train import ValueSourceExperiment
from experiments.value_source.runtime import register

torch.set_num_threads(2)
TINY = dict(dim=8, num_blocks=[3,1,1,1], num_refinement_blocks=1, heads=[1,1,2,4])


def make(arm):
    return AdaIR(configuration='value_source_'+arm, **TINY)


@pytest.mark.parametrize('arm', ARMS)
def test_exact_official_start_strict_roundtrip_and_wrong_arm_rejection(arm):
    torch.manual_seed(73)
    original = Official(configuration='original', **TINY).eval()
    model = make(arm).eval()
    result = model.load_state_dict(original.state_dict(), strict=False)
    assert all(key.startswith(model.allowed_missing_from_original()) for key in result.missing_keys)
    assert not result.unexpected_keys
    image = torch.rand(1,3,32,48)
    with torch.no_grad():
        torch.testing.assert_close(model(image), original(image), atol=0, rtol=0)
    model.set_reference_progress(1.)
    restored = make(arm).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(model(image), restored(image), atol=0, rtol=0)
    assert model.get_submodule(TARGET).cache is None
    assert not any('geometry' in key for key in model.state_dict())
    with pytest.raises(RuntimeError):
        model.load_state_dict(make('conv' if arm != 'conv' else 'pre').state_dict())
    with pytest.raises(RuntimeError):
        model.load_state_dict({'output.weight':original.output.weight}, strict=False)


def test_only_value_source_changes_and_post_identity_projection_matches_old_forward():
    torch.manual_seed(8)
    pre = ValueSourceAttention(16,1,False,'pre',chunk=13).eval()
    pre.set_progress(1.)
    post = copy.deepcopy(pre)
    post.source = 'post'
    values, weights = {}, {}
    for name, layer in [('pre',pre), ('post',post)]:
        previous = layer.aggregate
        def capture(value, probability, name=name, previous=previous):
            values[name] = value.detach().clone()
            weights[name] = probability.detach().clone()
            return previous(value, probability)
        layer.aggregate = capture
    x = torch.randn(2,16,7,9)
    observation = torch.rand(2,3,7,9)
    with torch.no_grad():
        a, b = pre(x, observation), post(x, observation)
        q, k, v = pre.qkv_dwconv(pre.qkv(x)).chunk(3,1)
        q, k = [F.normalize(t.flatten(2)[:,None], dim=-1) for t in (q,k)]
        expected = (((q @ k.transpose(-2,-1))*pre.temperature).softmax(-1) @ v.flatten(2)[:,None])[:,0].reshape_as(v)
        scale = expected.square().mean((1,2,3),keepdim=True).sqrt() / v.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(1e-6)
        torch.testing.assert_close(values['pre'], v*scale, atol=0, rtol=0)
        torch.testing.assert_close(values['pre'].square().mean((1,2,3)),
                                   values['post'].square().mean((1,2,3)),atol=1e-7,rtol=1e-6)
        torch.testing.assert_close(values['post'], expected, atol=0, rtol=0)
        torch.testing.assert_close(weights['pre'], weights['post'], atol=0, rtol=0)
        assert float((a-b).abs().max()) > 1e-5
        old = ReferenceAttention(16,1,False,'compatible',chunk=13).eval()
        old.load_state_dict({k:v for k,v in pre.state_dict().items() if not k.startswith('value_projection.')})
        torch.testing.assert_close(b, old(x,observation), atol=0, rtol=0)


@pytest.mark.parametrize('source', ('pre','post'))
def test_self_only_reference_and_bypass_preserve_native_attention(source):
    layer = ValueSourceAttention(16,1,False,source).eval()
    layer.set_progress(1.)
    def scores(x,tone,value):
        result = x.new_full((x.shape[0],25,*x.shape[-2:]), -10000.)
        result[:,0] = 0
        return result
    layer.scores = scores
    x, observation = torch.rand(1,16,5,7), torch.rand(1,3,5,7)
    with torch.no_grad():
        expected = Attention.forward(layer,x)
        torch.testing.assert_close(layer(x,observation), expected, atol=0, rtol=0)
        layer.audit_mode = 'bypass'
        torch.testing.assert_close(layer(x,observation), expected, atol=0, rtol=0)


@pytest.mark.parametrize('source', ARMS)
def test_active_parameters_receive_finite_gradients_and_capacity_control(source):
    layer = ValueSourceAttention(16,1,False,source,chunk=17)
    layer.set_progress(1.)
    result = layer(torch.randn(2,16,7,9), torch.rand(2,3,7,9))
    result.square().mean().backward()
    for name, parameter in layer.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    if source == 'conv':
        assert not hasattr(layer,'routing')
        assert not hasattr(layer,'self_bias')
    models = [make(arm) for arm in ARMS]
    counts = [sum(p.numel() for n,p in model.named_parameters() if model.is_adapter_parameter(n)) for model in models]
    assert counts[0] == counts[2]
    assert abs(counts[1]-counts[0])/counts[0] < .02


def experiment(tmp_path, monkeypatch, arm='pre'):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    official = tmp_path/'official.ckpt'
    torch.save(Official(configuration='original', **TINY).state_dict(), official)
    monkeypatch.setattr(context, 'FrequencyAdaIR', lambda **kwargs:Official(**kwargs, **TINY))
    monkeypatch.setattr(shared, 'build_model', lambda variant,**kwargs:make(variant.rsplit('_',1)[-1]))
    register()
    cfg = configuration(parser().parse_args(['--official',str(official)]), arm, 'code', 'data', 'official')
    cfg['report_directory'] = str(tmp_path/'reports')
    cli = shared.build_parser()
    cli.add_argument('--study-config',type=Path)
    args = cli.parse_args(train_command(cfg,tmp_path/'config.json')[4:])
    mapping = dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',
                   cart_backbone_learning_rate='cart_backbone_lr')
    kwargs = {}
    for name, parameter in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name == 'self':continue
        key = mapping.get(name,name)
        if hasattr(args,key):kwargs[name] = getattr(args,key)
        elif parameter.default is inspect.Parameter.empty:raise AssertionError(name)
    return ValueSourceExperiment(**kwargs,study_configuration=cfg,updates_per_epoch=384,
        warmup_updates=0,lr_start_factor=1.,lr_min_factor=1.,study_fingerprint=cfg['study_fingerprint'],
        source_sha256='code',training_data_sha256='data',official_sha256='official',training_precision='bf16-mixed')


@pytest.mark.parametrize('arm', ARMS)
def test_l1_only_trainability_constant_rates_and_schedule_resume(tmp_path,monkeypatch,arm):
    model = experiment(tmp_path,monkeypatch,arm)
    model.log = lambda *a,**kw:None
    model.log_dict = lambda *a,**kw:None
    model._optimizer_successful_steps = model._optimizer_attempted_steps = 383
    model.net.set_reference_progress(383/384)
    batch = ((['a','b'],torch.tensor([3,2])),torch.rand(2,3,32,32),torch.rand(2,3,32,32))
    with patch('torch.autograd.grad', side_effect=AssertionError('L1 needs no auxiliary gradient passes')):
        loss = model.training_step(batch,0)
    torch.testing.assert_close(loss,F.l1_loss(model.net(batch[1]),batch[2]),atol=0,rtol=0)
    loss.backward()
    assert not any(p.requires_grad for n,p in model.net.named_parameters() if n.startswith('encoder_'))
    assert all(p.requires_grad for n,p in model.net.named_parameters() if n.startswith('latent.'))
    assert all(p.grad is not None for n,p in model.net.named_parameters() if model.net.is_adapter_parameter(n))
    configured = model.configure_optimizers()
    optimizer = configured['optimizer']
    assert {g['name']:g['lr'] for g in optimizer.param_groups} == dict(frequency_shared=5e-6,new_modules=5e-5,main_backbone=2e-6)
    optimizer.step()
    configured['lr_scheduler']['scheduler'].step()
    assert model.net.get_submodule(TARGET)._progress == 1.
    model._optimizer_attempted_steps = 384
    cp = dict(hyper_parameters=copy.deepcopy(dict(model.hparams)),state_dict=model.state_dict(),global_step=384)
    model.on_save_checkpoint(cp)
    model.on_load_checkpoint(cp)
    bad = copy.deepcopy(cp)
    bad['state_dict']['net.'+TARGET+'.mix_progress'].zero_()
    with pytest.raises(RuntimeError,match='migration'):
        model.on_load_checkpoint(bad)


def test_native_lightning_resume_retains_adam_best_metadata_and_epoch_stream(tmp_path,monkeypatch):
    from train_experiment import make_latest_checkpoint
    from lightning.pytorch.callbacks import ModelCheckpoint
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
    from experiments.reference_recovery_fast.run import equal_tree
    class Images(Dataset):
        def __init__(self):
            generator = torch.Generator().manual_seed(31)
            self.x = torch.rand(8,3,32,32,generator=generator)
            self.y = torch.rand(8,3,32,32,generator=generator)
            self.ids = [3,2,4,6,0,3,1,5]
            self.sample_ids = [dict(de_type=t,clean_id=str(i)) for i,t in enumerate(self.ids)]
        def __len__(self):return 8
        def __getitem__(self,i):return (str(i),self.ids[i]),self.x[i],self.y[i]
    class EpochSampler(Sampler):
        def __init__(self):self.epochs=[]
        def set_epoch(self,epoch):self.epochs.append(epoch)
        def __iter__(self):return iter(range(8))
        def __len__(self):return 8
    torch.manual_seed(47)
    base = experiment(tmp_path,monkeypatch)
    uninterrupted, first, resumed = [copy.deepcopy(base) for _ in range(3)]
    def trainer(epochs,directory,resume=False):
        best = ModelCheckpoint(dirpath=directory,filename='best-balanced-{epoch:03d}-{val_score:.4f}',
            monitor='val_score',mode='max',save_top_k=1,auto_insert_metric_name=False,save_on_train_epoch_end=False)
        callbacks = ([BalancedCheckpointResume(best)] if resume else []) + [best,make_latest_checkpoint(directory)]
        return pl.Trainer(accelerator='cpu',devices=1,precision='32-true',max_epochs=epochs,
            accumulate_grad_batches=4,logger=False,enable_progress_bar=False,enable_model_summary=False,
            num_sanity_val_steps=0,callbacks=callbacks)
    def loader():
        sampler = EpochSampler()
        return DataLoader(Images(),batch_size=2,sampler=sampler),sampler
    validation = DataLoader(Images(),batch_size=1)
    data,_ = loader()
    trainer(2,tmp_path/'continuous').fit(uninterrupted,train_dataloaders=data,val_dataloaders=validation)
    data,_ = loader()
    trainer(1,tmp_path/'split').fit(first,train_dataloaders=data,val_dataloaders=validation)
    data,sampler = loader()
    trainer(2,tmp_path/'split',True).fit(resumed,train_dataloaders=data,val_dataloaders=validation,
        ckpt_path=tmp_path/'split/last.ckpt',weights_only=False)
    assert sampler.epochs and set(sampler.epochs) == {1}
    assert resumed._optimizer_successful_steps == uninterrupted._optimizer_successful_steps == 2
    for a,b in zip(resumed.net.parameters(),uninterrupted.net.parameters()):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    assert equal_tree(resumed.trainer.optimizers[0].state_dict(),uninterrupted.trainer.optimizers[0].state_dict())
    assert len(list((tmp_path/'split').glob('best-balanced-*.ckpt'))) == 1


def test_evaluation_requires_trained_checkpoint_before_expensive_data_scans(tmp_path,monkeypatch):
    import experiments.value_source.run as run
    monkeypatch.setattr(run,'ROOT',tmp_path)
    monkeypatch.setattr('sys.argv',['run','--phase','evaluate'])
    monkeypatch.setattr(run,'training_data_digest',lambda:pytest.fail('Must reject missing checkpoint first'))
    with pytest.raises(RuntimeError,match='Train that arm first'):
        run.main()


def test_queue_order_and_evaluation_scope_names_do_not_adopt_different_task_results(tmp_path,monkeypatch):
    import experiments.value_source.run as run
    args = parser().parse_args(['--dry-run'])
    assert args.arms == ['pre','conv','post'] and args.epochs == 40
    assert args.gopro_samples == 0
    cfg = configuration(args,'pre','code','data','official')
    monkeypatch.setattr(run,'best_checkpoint',lambda cfg:tmp_path/'best.ckpt')
    full = run.evaluation_commands(args,cfg,tmp_path)
    assert len(full) == 2
    assert full[0][full[0].index('--result-name')+1] == 'pre-standard-full'
    assert full[1][full[1].index('--result-name')+1] == 'pre-gopro-full'
    args.tasks = ['enhance','denoise','derain']
    focused = run.evaluation_commands(args,cfg,tmp_path)
    assert len(focused) == 1
    assert focused[0][focused[0].index('--result-name')+1] == 'pre-standard-enhance-denoise-derain'
    assert not list(tmp_path.iterdir())


def test_fixed_validation_interventions_restore_native_mode_and_save_unselected_diagnostics(tmp_path,monkeypatch):
    model = experiment(tmp_path,monkeypatch)
    model.log = lambda *a,**kw:None
    model.log_dict = lambda *a,**kw:None
    model.net.set_reference_progress(1.)
    dataset = SimpleNamespace(sample_ids=[dict(de_type=i,clean_id=str(i)) for i in range(7)])
    model._trainer = SimpleNamespace(current_epoch=4,sanity_checking=False,
                                    val_dataloaders=SimpleNamespace(dataset=dataset))
    model.eval()
    with torch.no_grad():
        model.on_validation_epoch_start()
        for i in range(7):
            batch = (([str(i)],torch.tensor([i])),torch.rand(1,3,32,32),torch.rand(1,3,32,32))
            model.validation_step(batch,i)
        model.on_validation_epoch_end()
    assert model.net.get_submodule(TARGET).audit_mode == 'native'
    assert len(model._intervention_rows) == 12
    import json
    record = json.loads((tmp_path/'reports/reference-interventions-005.json').read_text())
    assert len(record['summary']) == 12
    assert {r['task'] for r in record['summary']} == {'denoise_15','denoise_25','denoise_50','derain'}
