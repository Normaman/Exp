import copy
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from net.model_frequency_expert_ablation import AdaIR as Official
from experiments.reference_recovery.model import AdaIR,ARMS,TARGET
from experiments.reference_recovery.operators import (ReferenceAttention,OFFSETS,candidate_indices,
                                                     mirror_teacher,capped_weight)
from experiments.reference_recovery.train import ReferenceExperiment,intervention
from experiments.reference_recovery.run import parser,configuration,train_command
from experiments.reference_recovery.runtime import register

torch.set_num_threads(2)
TINY=dict(dim=8,num_blocks=[3,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4])


def make(arm):return AdaIR(configuration='reference_recovery_'+arm,**TINY)


@pytest.mark.parametrize('arm',ARMS)
def test_official_initialization_and_native_state_roundtrip(arm):
    original=Official(configuration='original',**TINY).eval();model=make(arm).eval()
    model.load_state_dict(original.state_dict(),strict=False)
    x=torch.rand(1,3,32,48)
    with torch.no_grad():torch.testing.assert_close(model(x),original(x),atol=0,rtol=0)
    model.set_reference_progress(1.,.25)
    native=make(arm).eval();native.load_state_dict(model.state_dict(),strict=True)
    with torch.no_grad():torch.testing.assert_close(model(x),native(x),atol=0,rtol=0)
    if arm!='control':assert native.get_submodule(TARGET)._progress==1.
    with pytest.raises(RuntimeError):model.load_state_dict({'output.weight':model.output.weight},strict=False)


def test_reference_modes_change_actual_restoration_and_restore_state():
    torch.manual_seed(42);model=make('compatible').eval();model.set_reference_progress(1.)
    x=torch.rand(1,3,32,48);initial=copy.deepcopy(model.state_dict())
    with torch.no_grad():
        native=model(x)
        for mode in ('bypass','uniform','shuffle'):
            with intervention(model,mode):changed=model(x)
            assert (changed-native).square().mean().sqrt()>1e-6,mode
        again=model(x)
    torch.testing.assert_close(again,native,atol=0,rtol=0)
    for name,value in model.state_dict().items():torch.testing.assert_close(value,initial[name],atol=0,rtol=0)


def test_chunk_checkpoint_outputs_and_gradients_match():
    torch.manual_seed(23)
    small=ReferenceAttention(16,1,False,'compatible',chunk=13);small.set_progress(1.)
    large=copy.deepcopy(small);large.chunk=10000
    x=torch.randn(2,16,7,11);obs=torch.rand(2,3,7,11)
    a,b=small(x,obs),large(x,obs)
    torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
    a.square().mean().backward();b.square().mean().backward()
    for (name,p),(_,q) in zip(small.named_parameters(),large.named_parameters()):
        assert torch.isfinite(p.grad).all(),name
        torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=2e-4)


def test_contribution_teacher_moves_mass_toward_lower_actual_loss():
    attention=torch.full((1,3,1,1),1/3,requires_grad=True)
    gradient=torch.tensor([0.,1.,-1.]).view_as(attention)
    target,valid=mirror_teacher(attention,gradient)
    assert valid.all() and not target.requires_grad
    assert target[0,2]>target[0,0]>target[0,1]
    assert ((target-attention.detach())*gradient).sum()<0
    _,valid=mirror_teacher(attention,torch.zeros_like(gradient))
    assert not valid.any()


def test_auxiliary_gradient_is_bounded_even_with_huge_loss_gradient():
    p=torch.nn.Parameter(torch.tensor([1.,2.]))
    rec=p.square().mean();aux=10000*p.square().mean()
    weight,r,a=capped_weight(rec,aux,[p],nominal=.1,cap=.1)
    assert float(weight*a)<=float(r)*.100001
    assert p.grad is None
    (rec+weight*aux).backward()
    torch.testing.assert_close(p.grad,torch.tensor([1.1,2.2]))


def test_compatibility_and_contribution_have_same_architecture_and_initialization():
    torch.manual_seed(2);a=make('compatible')
    torch.manual_seed(2);b=make('contribution')
    for (name,p),(other,q) in zip(a.named_parameters(),b.named_parameters()):
        assert name==other;torch.testing.assert_close(p,q,atol=0,rtol=0)
    assert len(OFFSETS)==len(set(OFFSETS))==25
    indices,valid=candidate_indices(5,7,0,35,torch.device('cpu'))
    assert valid[:,0].all()
    assert torch.equal(indices[:,0],torch.arange(35))


def experiment(tmp_path,monkeypatch):
    import train_experiment as shared
    import experiments.context_spatial.train as parent
    official=tmp_path/'official.ckpt'
    torch.save(Official(configuration='original',**TINY).state_dict(),official)
    monkeypatch.setattr(parent,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda variant,**kw:make(variant.rsplit('_',1)[-1]))
    register();cfg=configuration(parser().parse_args(['--official',str(official)]),'contribution','code','data','official')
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
    model=ReferenceExperiment(**kw,study_configuration=cfg,updates_per_epoch=384,warmup_updates=0,
        lr_start_factor=1.,lr_min_factor=1.,study_fingerprint=cfg['study_fingerprint'],source_sha256='code',
        training_data_sha256='data',official_sha256='official',training_precision='bf16-mixed')
    return model


def test_real_loss_backward_capping_and_native_resume_counters(tmp_path,monkeypatch):
    model=experiment(tmp_path,monkeypatch)
    model._optimizer_successful_steps=384;model._optimizer_attempted_steps=384
    model.net.set_reference_progress(1.)
    model.log=lambda *a,**k:None;logged={};model.log_dict=lambda values,**kw:logged.update(values)
    batch=((['a','b'],torch.tensor([3,2])),torch.rand(2,3,32,32),torch.rand(2,3,32,32))
    loss=model.training_step(batch,0)
    assert torch.isfinite(loss)
    assert float(logged['train_aux_to_reconstruction'])<=.100001
    loss.backward()
    assert model.net.get_submodule(TARGET).routing[0].weight.grad.abs().sum()>0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    checkpoint=dict(hyper_parameters=copy.deepcopy(dict(model.hparams)),state_dict=model.state_dict(),global_step=384)
    model.on_save_checkpoint(checkpoint);model.on_load_checkpoint(checkpoint)
    bad=copy.deepcopy(checkpoint);bad['state_dict']['net.'+TARGET+'.mix_progress'].fill_(0.)
    with pytest.raises(RuntimeError,match='schedule'):model.on_load_checkpoint(bad)
    model._trainer=SimpleNamespace(sanity_checking=False,current_epoch=4)
    model.on_validation_epoch_start()
    one=((['a'],torch.tensor([3])),batch[1][:1],batch[2][:1])
    with torch.no_grad():model.validation_step(one,0)
    assert model._validation_stats[3]['count']==1
    assert len(model._intervention_rows)==3


def test_auxiliary_score_recomputation_has_no_upstream_feature_gradients():
    layer=ReferenceAttention(16,1,False,'contribution');layer.set_progress(1.);layer.capture=True
    x=torch.randn(1,16,5,7,requires_grad=True);obs=torch.rand(1,3,5,7,requires_grad=True)
    layer(x,obs);cache=layer.cache
    scores=layer.scores(cache['x'],cache['tone'],cache['value'])
    assert torch.autograd.grad(scores.square().mean(),[x,obs],allow_unused=True)==(None,None)
