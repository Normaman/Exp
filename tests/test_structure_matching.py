import copy
import inspect
from pathlib import Path

import pytest
import torch

from net.model_frequency_expert_ablation import AdaIR as Official
from experiments.structure_matching.model import AdaIR,ARMS,PREFIX,MARKERS
from experiments.structure_matching.operators import (LocalCorrection,clean_relations,local_log_prob,
                                                       relation_loss,valid_neighbours)
from experiments.structure_matching.train import StructureExperiment,region_errors
from experiments.structure_matching.run import parser,configuration,train_command
from experiments.structure_matching.runtime import register

torch.set_num_threads(2)
TINY=dict(dim=8,num_blocks=[1,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4])


def make(arm):return AdaIR(configuration='structure_matching_'+arm,**TINY)


@pytest.mark.parametrize('arm',ARMS)
def test_official_start_exact_native_roundtrip_and_no_relation_cache(arm):
    original=Official(configuration='original',**TINY).eval()
    model=make(arm).eval()
    missing=model.load_state_dict(original.state_dict(),strict=False).missing_keys
    assert all(k.startswith(PREFIX) or k in MARKERS for k in missing)
    x=torch.randn(1,3,32,48)
    with torch.no_grad():
        expected=original(x);actual,relations=model(x,return_relations=True)
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    if arm in ('match','supervised'):
        assert relations.shape==(1,25,16,24)
        assert model.fre3.frequency_refine.local.log_prob is None
    native=make(arm);native.load_state_dict(model.state_dict(),strict=True)
    with pytest.raises(RuntimeError):model.load_state_dict({'output.weight':original.output.weight},strict=False)
    with pytest.raises(RuntimeError):model.load_state_dict(make('conv' if arm!='conv' else 'match').state_dict())


def test_matched_supervised_have_identical_initial_parameters():
    torch.manual_seed(17);a=make('match')
    torch.manual_seed(17);b=make('supervised')
    for (name,p),(other,q) in zip(a.named_parameters(),b.named_parameters()):
        assert name==other;torch.testing.assert_close(p,q,rtol=0,atol=0)
    conv=make('conv')
    n=sum(p.numel() for k,p in a.named_parameters() if k.startswith(PREFIX))
    m=sum(p.numel() for k,p in conv.named_parameters() if k.startswith(PREFIX))
    assert abs(m-n)==144


def test_zero_gate_learns_then_values_receive_gradients():
    layer=LocalCorrection(16,'match')
    inputs=[torch.randn(2,16,7,9,requires_grad=True) for _ in range(3)]
    layer(*inputs).square().mean().backward()
    assert layer.gamma.grad.abs()>0
    assert layer.value.weight.grad.abs().sum()==0
    layer.zero_grad(set_to_none=True)
    layer.gamma.data.fill_(.1)
    layer(*inputs).square().mean().backward()
    for name,p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    assert layer.value.weight.grad.abs().sum()>0
    assert layer.q.weight.grad.abs().sum()>0


def test_teacher_is_detached_normalized_and_excludes_padding_and_self():
    clean=torch.rand(2,3,14,18,requires_grad=True)
    teacher=clean_relations(clean,(7,9))
    assert not teacher.requires_grad
    torch.testing.assert_close(teacher.sum(1),torch.ones(2,7,9))
    assert teacher[:,12].count_nonzero()==0
    assert teacher.masked_select(~valid_neighbours(teacher).expand_as(teacher)).count_nonzero()==0
    log=local_log_prob(torch.randn(2,16,7,9),torch.randn(2,16,7,9)).detach().requires_grad_()
    loss=relation_loss(log,clean,torch.tensor([3,4]));loss.backward()
    assert clean.grad is None
    assert log.grad[0].abs().sum()>0 and log.grad[1].abs().sum()==0
    empty=relation_loss(log,clean,torch.tensor([4,6]))
    assert torch.isfinite(empty) and empty.item()==0


def test_clean_background_damage_metric():
    clean=torch.zeros(1,3,16,16);clean[:,:,:,8:]=1
    values=region_errors(clean*.5,clean,clean)
    error,valid=values['near_clean_structure_mse']
    assert valid.all() and error.item()>0


def experiment(tmp_path,monkeypatch,arm='supervised'):
    import train_experiment as shared
    import experiments.context_spatial.train as parent
    original=Official(configuration='original',**TINY)
    official=tmp_path/'official.ckpt';torch.save(original.state_dict(),official)
    monkeypatch.setattr(parent,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda variant,**kw:make(variant.rsplit('_',1)[-1]))
    register()
    cfg=configuration(parser().parse_args(['--official',str(official)]),arm,'code','data','official')
    cfg['report_directory']=str(tmp_path/'reports')
    p=shared.build_parser();p.add_argument('--study-config',type=Path)
    args=p.parse_args(train_command(cfg,tmp_path/'configuration.json')[4:])
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',
                 cart_backbone_learning_rate='cart_backbone_lr')
    kw={}
    for name,param in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(args,key):kw[name]=getattr(args,key)
        elif param.default is inspect.Parameter.empty:raise AssertionError(name)
    model=StructureExperiment(**kw,study_configuration=cfg,updates_per_epoch=384,warmup_updates=0,
        lr_start_factor=1.,lr_min_factor=1.,study_fingerprint=cfg['study_fingerprint'],
        source_sha256='code',training_data_sha256='data',official_sha256='official',training_precision='bf16-mixed')
    model.log=lambda *a,**k:None;model.log_dict=lambda *a,**k:None
    return model


def test_training_loss_optimizer_groups_resume_and_validation_score(tmp_path,monkeypatch):
    from types import SimpleNamespace
    model=experiment(tmp_path,monkeypatch)
    model._optimizer_successful_steps=768
    batch=((['a','b'],torch.tensor([3,2])),torch.rand(2,3,32,32),torch.rand(2,3,32,32))
    loss=model.training_step(batch,0);loss.backward()
    assert torch.isfinite(loss)
    assert model.net.fre3.frequency_refine.local.q.weight.grad.abs().sum()>0
    assert not model.net.patch_embed.proj.weight.requires_grad
    assert model.net.latent[0].attn.qkv.weight.requires_grad
    opt=model.configure_optimizers()['optimizer']
    assert len({id(p) for g in opt.param_groups for p in g['params']})==sum(len(g['params']) for g in opt.param_groups)
    assert [g['lr'] for g in opt.param_groups]==[5e-6,5e-5,2e-6]
    cp={'hyper_parameters':dict(model.hparams),'global_step':768}
    model._optimizer_attempted_steps=768;model.on_save_checkpoint(cp);model.on_load_checkpoint(cp)
    bad=copy.deepcopy(cp);bad['hyper_parameters']['study_configuration']['relation_weight']=.5
    with pytest.raises(RuntimeError,match='configuration'):model.on_load_checkpoint(bad)
    model._trainer=SimpleNamespace(sanity_checking=True)
    model.on_validation_epoch_start()
    with torch.no_grad():model.validation_step(batch,0)
    assert all(torch.isfinite(torch.tensor(v)) for v,_ in model._region_stats.values())
    for task,stat in model._validation_stats.items():
        stat.update(count=1,psnr=30.+(-.01 if task==3 else .1),base_psnr=30.,ssim=.9,base_ssim=.9)
    metrics={};model.log_dict=lambda values,**kw:metrics.update(values)
    model.on_validation_epoch_end()
    assert metrics['val_score']==pytest.approx(.078)
    assert metrics['val_score']>-1  # Negative rain no longer triggers a hard penalty.
