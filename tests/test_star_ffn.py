import copy
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from net.model_frequency_expert_ablation import AdaIR as Official
from net.model_original import FeedForward
from experiments.star_ffn.operators import StarFeedForward
from experiments.star_ffn.model import AdaIR,ARMS,TARGET
from experiments.star_ffn.run import parser,configuration,train_command
from experiments.star_ffn.train import StarExperiment
from experiments.star_ffn.runtime import register

torch.set_num_threads(2)
TINY=dict(dim=8,num_blocks=[3,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4])


def make(arm):return AdaIR(configuration='star_ffn_'+arm,**TINY)


@pytest.mark.parametrize('arm',ARMS)
def test_exact_official_start_native_roundtrip_and_strict_loading(arm):
    original=Official(configuration='original',**TINY).eval();model=make(arm).eval()
    result=model.load_state_dict(original.state_dict(),strict=False)
    assert all(k.startswith(model.allowed_missing_from_original()) for k in result.missing_keys)
    assert not result.unexpected_keys
    image=torch.rand(1,3,32,48)
    with torch.no_grad():torch.testing.assert_close(model(image),original(image),atol=0,rtol=0)
    layer=model.get_submodule(TARGET)
    parameter=layer.response_delta if arm=='dffn' else layer.spatial_delta
    parameter.data.normal_(std=.03)
    native=make(arm).eval();native.load_state_dict(model.state_dict(),strict=True)
    with torch.no_grad():torch.testing.assert_close(model(image),native(image),atol=0,rtol=0)
    with pytest.raises(RuntimeError):model.load_state_dict(make('spatial' if arm=='dffn' else 'dffn').state_dict())
    with pytest.raises(RuntimeError):model.load_state_dict({'output.weight':original.output.weight},strict=False)


def test_matches_pinned_official_starir_dffn_including_nonidentity_response():
    path=Path(__file__).resolve().parents[1]/'third_party/starir_reference/official_all_in_one_model.py'
    spec=importlib.util.spec_from_file_location('pinned_starir_reference',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    torch.manual_seed(82)
    adapted=StarFeedForward(8,2.66,False,'dffn')
    adapted.response_delta.data.normal_(std=.1)
    reference=module.DFFN(8,2.66,False)
    state={k:v for k,v in adapted.state_dict().items() if k!='response_delta'}
    state['fft']=1+adapted.response_delta.detach();reference.load_state_dict(state,strict=True)
    x=torch.randn(2,8,16,24)
    a,b=adapted(x),reference(x)
    torch.testing.assert_close(a,b,atol=2e-7,rtol=2e-5)
    a.square().mean().backward();b.square().mean().backward()
    for name,p in adapted.named_parameters():
        other=dict(reference.named_parameters())['fft' if name=='response_delta' else name]
        torch.testing.assert_close(p.grad,other.grad,atol=2e-7,rtol=2e-4)


@pytest.mark.parametrize('mode',ARMS)
@pytest.mark.parametrize('bf16',[False,True])
def test_identity_preserves_native_dtype_and_new_parameters_learn_immediately(mode,bf16):
    layer=StarFeedForward(8,2.66,False,mode)
    original=FeedForward(8,2.66,False)
    original.load_state_dict({k:v for k,v in layer.state_dict().items() if k not in ('response_delta','spatial_delta')})
    image=torch.randn(2,8,13,19)
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):
        actual,expected=layer(image),original(image)
    assert actual.dtype==expected.dtype
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    actual.float().square().mean().backward()
    for name,p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    new=layer.response_delta if mode=='dffn' else layer.spatial_delta
    assert new.grad.abs().sum()>0
    optimizer=torch.optim.AdamW(layer.parameters(),lr=1e-3)
    optimizer.step()
    with torch.no_grad():
        native=layer(image);layer.audit_mode='bypass';bypass=layer(image)
    assert (native-bypass).square().mean().sqrt()>0


def test_tiny_and_nondisivible_windows_are_finite_and_shape_preserving():
    layer=StarFeedForward(4,2.,False,'dffn');layer.response_delta.data.normal_(std=.05)
    for h,w in ((1,1),(1,3),(7,11),(16,24)):
        x=torch.randn(1,4,h,w,requires_grad=True)
        out=layer(x);assert out.shape==x.shape and torch.isfinite(out).all()
        out.square().mean().backward();assert torch.isfinite(x.grad).all()


def test_spatial_control_capacity_is_near_without_dummy_parameters():
    a=StarFeedForward(96,2.66,False,'dffn');b=StarFeedForward(96,2.66,False,'spatial')
    counts=[sum(p.numel() for p in m.parameters()) for m in (a,b)]
    assert a.response_delta.numel()==3840 and b.spatial_delta.numel()==4704
    assert abs(counts[0]-counts[1])/counts[0]<.011


def experiment(tmp_path,monkeypatch,arm='dffn'):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    official=tmp_path/'official.ckpt';torch.save(Official(configuration='original',**TINY).state_dict(),official)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda variant,**kw:make(variant.rsplit('_',1)[-1]))
    register();cfg=configuration(parser().parse_args(['--official',str(official)]),arm,'code','data','official')
    cfg['report_directory']=str(tmp_path/'reports')
    cli=shared.build_parser();cli.add_argument('--study-config',type=Path)
    args=cli.parse_args(train_command(cfg,tmp_path/'configuration.json')[4:])
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kwargs={}
    for name,p in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(args,key):kwargs[name]=getattr(args,key)
        elif p.default is inspect.Parameter.empty:raise AssertionError(name)
    model=StarExperiment(**kwargs,study_configuration=cfg,updates_per_epoch=384,warmup_updates=0,
        lr_start_factor=1.,lr_min_factor=1.,study_fingerprint=cfg['study_fingerprint'],
        source_sha256='code',training_data_sha256='data',official_sha256='official',training_precision='bf16-mixed')
    model.log=lambda *a,**kw:None;model.log_dict=lambda *a,**kw:None
    return model


@pytest.mark.parametrize('arm',ARMS)
def test_real_l1_backward_optimizer_groups_freezing_and_resume_validation(tmp_path,monkeypatch,arm):
    model=experiment(tmp_path,monkeypatch,arm)
    batch=((['a','b'],torch.tensor([3,2])),torch.rand(2,3,32,32),torch.rand(2,3,32,32))
    loss=model.training_step(batch,0)
    torch.testing.assert_close(loss,F.l1_loss(model.net(batch[1]),batch[2]),atol=0,rtol=0)
    loss.backward()
    assert all(p.grad is not None for n,p in model.net.named_parameters() if model.net.is_adapter_parameter(n))
    assert not any(p.requires_grad for n,p in model.net.named_parameters() if n.startswith('encoder_'))
    assert all(p.requires_grad for n,p in model.net.named_parameters() if n.startswith('latent.'))
    opt=model.configure_optimizers()['optimizer']
    assert {g['name']:g['lr'] for g in opt.param_groups}==dict(frequency_shared=5e-6,new_modules=5e-5,main_backbone=2e-6)
    opt.step();model._optimizer_attempted_steps=1
    checkpoint=dict(hyper_parameters=copy.deepcopy(dict(model.hparams)),state_dict=model.state_dict(),global_step=1)
    model.on_save_checkpoint(checkpoint);model.on_load_checkpoint(checkpoint)
    assert model._optimizer_successful_steps==1
    model._trainer=SimpleNamespace(sanity_checking=False,current_epoch=4,
        val_dataloaders=SimpleNamespace(dataset=SimpleNamespace(sample_ids=[dict(de_type=i,clean_id=str(i)) for i in range(7)])))
    with torch.no_grad():
        model.on_validation_epoch_start()
        for i in range(7):model.validation_step((([str(i)],torch.tensor([i])),torch.rand(1,3,32,32),torch.rand(1,3,32,32)),i)
        model.on_validation_epoch_end()
    assert len(model._interventions)==4 and model.net.get_submodule(TARGET).audit_mode=='native'
    assert (tmp_path/'reports/filter-bypass-005.json').is_file()


def test_missing_eval_weights_fail_before_data_scan(tmp_path,monkeypatch):
    import experiments.star_ffn.run as run
    monkeypatch.setattr(run,'ROOT',tmp_path)
    monkeypatch.setattr(run.test_helpers,'ROOT',tmp_path)
    monkeypatch.setattr('sys.argv',['run','--phase','evaluate'])
    monkeypatch.setattr(run,'training_data_digest',lambda:pytest.fail('Should reject missing checkpoints first'))
    with pytest.raises(RuntimeError,match='Train that arm first'):run.main()


def test_resume_uses_newer_complete_best_and_keeps_old_checkpoints_untouched(tmp_path):
    from test_value_source_resume import snapshot
    from experiments.star_ffn.run import checkpoint_status
    cfg,old,_=snapshot(0,tmp_path)
    _,new,best=snapshot(1,tmp_path)
    cfg['arm']='dffn'
    for cp in (old,new):cp['hyper_parameters'].update(star_ffn_version=1,study_configuration=cfg)
    torch.save(old,tmp_path/'last.ckpt');torch.save(new,best)
    before={p:p.read_bytes() for p in (tmp_path/'last.ckpt',best)}
    chosen,complete=checkpoint_status(cfg,tmp_path)
    assert chosen==best and not complete
    assert all(p.read_bytes()==data for p,data in before.items())
    new['optimizer_states'][0]['state']={}
    torch.save(new,best)
    with pytest.raises(RuntimeError,match='moments'):checkpoint_status(cfg,tmp_path)
