import copy
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from net.model_frequency_expert_ablation import AdaIR as Official
from experiments.multiscale_encoder.model import AdaIR, ARMS
from experiments.multiscale_encoder.operators import ScaleFusion
from experiments.multiscale_encoder.run import parser, configuration, train_command
from experiments.multiscale_encoder.train import MultiscaleExperiment
from experiments.multiscale_encoder.runtime import register

torch.set_num_threads(2)
TINY = dict(dim=8, num_blocks=[1,1,1,1], num_refinement_blocks=1, heads=[1,1,2,4])


def make(arm):
    return AdaIR(configuration='multiscale_encoder_'+arm, **TINY)


@pytest.mark.parametrize('arm', ARMS)
def test_official_exact_initialization_and_native_roundtrip(arm):
    official = Official(configuration='original', **TINY).eval()
    model = make(arm).eval()
    result = model.load_state_dict(official.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert all(n.startswith(model.allowed_missing_from_original()) for n in result.missing_keys)
    image = torch.rand(1,3,32,48)
    with torch.no_grad():
        torch.testing.assert_close(model(image), official(image), atol=0, rtol=0)
    if arm != 'original':
        for layer in model.encoder_fusion:
            layer.output.weight.data.normal_(std=.01)
    restored = make(arm).eval()
    restored.load_state_dict(model.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(restored(image), model(image), atol=0, rtol=0)
    with pytest.raises(RuntimeError):
        model.load_state_dict(make('conv' if arm!='conv' else 'conditioned').state_dict())
    with pytest.raises(RuntimeError):
        model.load_state_dict({'output.weight': official.output.weight}, strict=False)


def test_uniform_conditioned_aggregation_is_neighbour_average_and_preserves_constants():
    layer = ScaleFusion(8,4,8,'conditioned')
    with torch.no_grad():
        layer.value.weight.copy_(torch.eye(8)[:,:,None,None])
        layer.output.weight.copy_(torch.eye(8)[:,:,None,None])
        for parameter in layer.local.parameters(): parameter.zero_()
    image = torch.randn(1,8,5,7)
    context, coarse = torch.randn(1,4,5,7), torch.randn(1,8,2,3)
    expected = F.avg_pool2d(F.pad(image,(1,1,1,1),mode='replicate'),3,1)
    torch.testing.assert_close(layer(image,context,coarse),expected,atol=2e-7,rtol=2e-6)
    torch.testing.assert_close(layer(torch.ones_like(image),context,coarse),torch.ones_like(image))


@pytest.mark.parametrize('arm', ('conv','conditioned'))
@pytest.mark.parametrize('bf16', (False,True))
def test_zero_initial_projection_then_upstream_learning_and_odd_shapes(arm,bf16):
    layer = ScaleFusion(16,4,8,arm)
    optimizer = torch.optim.AdamW(layer.parameters(),lr=1e-3)
    detail = torch.randn(2,16,7,11)
    context, coarse = torch.randn(2,4,7,11), torch.randn(2,8,3,5)
    target = torch.randn_like(detail)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):
            out = layer(detail,context,coarse)
        if step==0: torch.testing.assert_close(out,detail,atol=0,rtol=0)
        F.l1_loss(out.float(),target).backward()
        for name,p in layer.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            if step: assert p.grad.abs().sum()>0, name
        optimizer.step()
    assert (layer(detail,context,coarse)-detail).square().mean()>0


def test_real_inputs_conditions_and_coarse_context_influence_downstream_and_skips():
    model = make('conditioned').eval()
    for layer in model.encoder_fusion:
        layer.output.weight.data.normal_(std=.05)
    image = torch.rand(1,3,32,48)
    with torch.no_grad():
        native = model(image)
        for layer in model.encoder_fusion:
            for mode in ('bypass','shuffle','same_scale'):
                layer.audit_mode = mode
                assert (native-model(image)).square().mean()>0, mode
            layer.audit_mode = 'native'
    model(image).square().mean().backward()
    for name,p in model.named_parameters():
        if model.is_adapter_parameter(name):
            assert p.grad is not None and p.grad.abs().sum()>0, name
    assert model.encoder_level1[0].attn.qkv.weight.grad.abs().sum()>0


def test_context_weights_identical_and_capacity_near_with_all_active_parameters():
    torch.manual_seed(74);conv = make('conv')
    torch.manual_seed(74);conditioned = make('conditioned')
    for name,p in conv.context_encoder.state_dict().items():
        torch.testing.assert_close(p,conditioned.context_encoder.state_dict()[name],atol=0,rtol=0)
    for c,width in ((96,24),(192,48)):
        a,b = [ScaleFusion(c,width,width*2,arm) for arm in ('conv','conditioned')]
        counts = [sum(p.numel() for p in m.parameters()) for m in (a,b)]
        assert abs(counts[0]-counts[1])/max(counts)<.01


def experiment(tmp_path,monkeypatch,arm):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    official=tmp_path/'official.ckpt'
    torch.save(Official(configuration='original',**TINY).state_dict(),official)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda variant,**kw:make(variant.rsplit('_',1)[-1]))
    register()
    cfg=configuration(parser().parse_args(['--official',str(official)]),arm,'code','data','official')
    cfg['report_directory']=str(tmp_path/'reports')
    cli=shared.build_parser();cli.add_argument('--study-config',type=Path)
    args=cli.parse_args(train_command(cfg,tmp_path/'configuration.json')[4:])
    assert args.cart_backbone_scope=='all'
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kwargs={}
    for name,p in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(args,key):kwargs[name]=getattr(args,key)
        elif p.default is inspect.Parameter.empty:raise AssertionError(name)
    model=MultiscaleExperiment(**kwargs,study_configuration=cfg,updates_per_epoch=384,warmup_updates=0,
        lr_start_factor=1.,lr_min_factor=1.,study_fingerprint=cfg['study_fingerprint'],
        source_sha256='code',training_data_sha256='data',official_sha256='official',training_precision='bf16-mixed')
    model.log=lambda *a,**kw:None;model.log_dict=lambda *a,**kw:None
    return model


@pytest.mark.parametrize('arm', ARMS)
def test_optimizer_encoder_unfreezing_l1_validation_audits_and_resume(tmp_path,monkeypatch,arm):
    model = experiment(tmp_path,monkeypatch,arm)
    optimizer = model.configure_optimizers()['optimizer']
    rates = dict(frequency_shared=5e-6,main_backbone=2e-6)
    if arm!='original': rates['new_modules']=5e-5
    assert {g['name']:g['lr'] for g in optimizer.param_groups}==rates
    assert all(p.requires_grad for n,p in model.net.named_parameters() if n.startswith(('encoder_','latent.','decoder_')))
    batch=((['a'],torch.tensor([3])),torch.rand(1,3,32,32),torch.rand(1,3,32,32))
    loss=model.training_step(batch,0)
    torch.testing.assert_close(loss,F.l1_loss(model.net(batch[1]),batch[2]),atol=0,rtol=0)
    loss.backward();model.on_before_optimizer_step(optimizer);optimizer.step();model._optimizer_attempted_steps=1
    checkpoint=dict(hyper_parameters=copy.deepcopy(dict(model.hparams)),state_dict=model.state_dict(),global_step=1)
    model.on_save_checkpoint(checkpoint);model.on_load_checkpoint(checkpoint)
    assert model._optimizer_successful_steps==1
    model._trainer=SimpleNamespace(sanity_checking=False,current_epoch=4,
        val_dataloaders=SimpleNamespace(dataset=SimpleNamespace(sample_ids=[dict(de_type=i,clean_id=str(i)) for i in range(7)])))
    with torch.no_grad():
        model.on_validation_epoch_start()
        for i in range(7):
            model.validation_step((([str(i)],torch.tensor([i])),torch.rand(1,3,32,32),torch.rand(1,3,32,32)),i)
        model.on_validation_epoch_end()
    assert len(model._interventions)==(0 if arm=='original' else 24)
    assert all(layer.audit_mode=='native' for layer in getattr(model.net,'encoder_fusion',[]))


def test_missing_evaluation_checkpoint_fails_before_data_scan(tmp_path,monkeypatch):
    import experiments.multiscale_encoder.run as run
    monkeypatch.setattr(run,'ROOT',tmp_path)
    monkeypatch.setattr(run.test_helpers,'ROOT',tmp_path)
    monkeypatch.setattr('sys.argv',['run','--phase','evaluate'])
    monkeypatch.setattr(run,'training_data_digest',lambda:pytest.fail('Must reject missing weights before scanning data'))
    with pytest.raises(RuntimeError,match='Train that arm first'):run.main()


@pytest.mark.parametrize('arm', ARMS)
def test_resume_selects_newer_best_preserves_files_and_checks_optimizer_groups(tmp_path,arm):
    from test_value_source_resume import snapshot
    from experiments.multiscale_encoder.run import checkpoint_status
    cfg,old,_=snapshot(0,tmp_path)
    _,new,best=snapshot(1,tmp_path)
    cfg['arm']=arm
    for cp in (old,new):
        cp['hyper_parameters'].update(multiscale_encoder_version=1,study_configuration=cfg)
        if arm=='original':
            cp['optimizer_states'][0]['param_groups']=[g for g in cp['optimizer_states'][0]['param_groups'] if g['name']!='new_modules']
    torch.save(old,tmp_path/'last.ckpt');torch.save(new,best)
    before={p:p.read_bytes() for p in (tmp_path/'last.ckpt',best)}
    assert checkpoint_status(cfg,tmp_path)==(best,False)
    assert all(p.read_bytes()==content for p,content in before.items())
    new['optimizer_states'][0]['param_groups'][-1]['lr']=.1
    torch.save(new,best)
    with pytest.raises(RuntimeError,match='rates'):checkpoint_status(cfg,tmp_path)


def test_evaluator_rejects_wrong_implementation_before_inference(tmp_path,monkeypatch):
    import experiments.multiscale_encoder.evaluate as evaluate
    path=tmp_path/'wrong.ckpt'
    torch.save(dict(hyper_parameters=dict(multiscale_encoder_version=1,study_configuration=dict(source_sha256='changed'))),path)
    monkeypatch.setattr('sys.argv',['evaluate','--ckpt',str(path)])
    monkeypatch.setattr('evaluate_experiment.main',lambda:pytest.fail('Must reject changed source before inference'))
    with pytest.raises(RuntimeError,match='implementation'):evaluate.main()
