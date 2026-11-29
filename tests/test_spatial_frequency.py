import copy
import inspect
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn
import torch.nn.functional as F
from experiments.soft_tksa.model import AdaIR as Donor
from experiments.qurec_main.operators import QueryLocalGlobal
from experiments.spatial_frequency.operators import PairAttention,JointQKFusion,DualStreamFusion
from experiments.spatial_frequency.model import AdaIR,ARMS,SCALES
from experiments.spatial_frequency.runtime import register
from experiments.spatial_frequency.run import parser,command,checkpoint_status,evaluation_commands
from experiments.spatial_frequency.train import FusionExperiment,guard_best
from experiments.multiscale_tksa.data import TASK_IDS

torch.set_num_threads(2)
TINY=dict(dim=8,num_blocks=[3,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4])


def test_pair_attention_matches_qurec_aggregation_when_all_sources_identical():
    torch.manual_seed(11)
    reference=QueryLocalGlobal(8,2,'calibrated');actual=PairAttention(8,2)
    reference.local_gate_alpha.data.fill_(.2);reference.global_gate_alpha.data.fill_(-.1)
    actual.load_state_dict(reference.state_dict())
    x=torch.randn(2,8,4,6)
    a,b=actual(x,x,x),reference(x)
    torch.testing.assert_close(a,b,atol=3e-7,rtol=3e-5)
    a.square().mean().backward();b.square().mean().backward()
    for name,p in actual.named_parameters():
        torch.testing.assert_close(p.grad,dict(reference.named_parameters())[name].grad,atol=2e-6,rtol=3e-4)


def test_inference_geometry_cache_can_be_reused_by_training_checkpoint():
    module=PairAttention(8,2).eval();x=torch.randn(1,8,4,6)
    with torch.inference_mode():module(x,x,x)
    module.train();module(x,x,x).square().mean().backward()
    assert module.cpb_fc1.weight.grad is not None and torch.isfinite(module.cpb_fc1.weight.grad).all()


@pytest.mark.parametrize('arm',ARMS)
def test_exact_donor_migration_pure_replacement_and_recursive_checkpoint_load(arm):
    donor=Donor(configuration='soft_tksa_soft',**TINY).eval()
    model=AdaIR(configuration='spatial_frequency_'+arm,**TINY).eval()
    result=model.load_state_dict(donor.state_dict(),strict=False)
    assert not result.unexpected_keys and all(k.startswith(model.allowed_missing_from_original()) for k in result.missing_keys)
    x=torch.rand(1,3,32,48)
    with torch.no_grad():torch.testing.assert_close(model(x),donor(x),atol=0,rtol=0)
    model.set_fusion_progress(.6)
    outer=nn.Module();outer.net=model
    fresh=nn.Module();fresh.net=AdaIR(configuration='spatial_frequency_'+arm,**TINY).eval()
    fresh.load_state_dict(outer.state_dict())
    if arm!='control':assert fresh.net.fre1.progress==pytest.approx(.6)
    with torch.no_grad():torch.testing.assert_close(fresh.net(x),model(x),atol=0,rtol=0)
    model.set_fusion_progress(1.)
    handles=[]
    if arm!='control':
        for scale in SCALES:
            handles.append(getattr(model,scale).legacy.channel_cross_agg.register_forward_hook(
                lambda *a:pytest.fail('Pure fusion must not execute old aggregation')))
    with torch.no_grad():assert torch.isfinite(model(x)).all()
    for h in handles:h.remove()
    bad=dict(donor.state_dict());bad.pop('output.weight')
    with pytest.raises(RuntimeError,match='Complete'):model.load_state_dict(bad,strict=False)


def test_joint_condition_changes_qk_but_not_v_and_spatial_control_is_matched():
    torch.manual_seed(10);joint=JointQKFusion(8,2)
    control=JointQKFusion(8,2,spatial_control=True);control.load_state_dict(joint.state_dict())
    assert sum(p.numel() for p in joint.parameters())==sum(p.numel() for p in control.parameters())
    nn.init.normal_(joint.aggregate.proj.weight,std=.1)
    control.load_state_dict(joint.state_dict())
    spatial,low,high,frequency=[torch.randn(1,8,5,7) for _ in range(4)]
    seen=[]
    hook=joint.aggregate.register_forward_pre_hook(lambda m,args:seen.append(tuple(t.detach().clone() for t in args)))
    a=joint(spatial,low,high,frequency)
    b=joint(spatial,low,high,frequency,'shuffle_condition');hook.remove()
    torch.testing.assert_close(seen[0][2],seen[1][2],atol=0,rtol=0)
    assert not torch.equal(seen[0][0],seen[1][0]) and (a-b).abs().sum()>0
    torch.testing.assert_close(control(spatial,low,high,frequency),control(spatial,low*10,high*-2,frequency),atol=0,rtol=0)


def test_dual_exchange_uses_pre_exchange_states_and_disabling_changes_output():
    module=DualStreamFusion(8,2);nn.init.normal_(module.fuse.weight,std=.1)
    s,l,h,f=[torch.randn(1,8,5,7) for _ in range(4)]
    seen={}
    ha=module.frequency_to_spatial.register_forward_pre_hook(lambda m,args:seen.update(sf=tuple(t.detach().clone() for t in args)))
    hb=module.spatial_to_frequency.register_forward_pre_hook(lambda m,args:seen.update(fs=tuple(t.detach().clone() for t in args)))
    a=module(s,l,h,f);ha.remove();hb.remove()
    torch.testing.assert_close(seen['sf'][1],f,atol=0,rtol=0)
    torch.testing.assert_close(seen['sf'][2],f,atol=0,rtol=0)
    torch.testing.assert_close(seen['fs'][0],f,atol=0,rtol=0)
    torch.testing.assert_close(seen['sf'][0],seen['fs'][1],atol=0,rtol=0)
    assert (a-module(s,l,h,f,'no_exchange')).abs().sum()>0


@pytest.mark.parametrize('kind',('joint','dual'))
@pytest.mark.parametrize('bf16',(False,True))
def test_zero_head_then_condition_and_memory_gradients_are_finite(kind,bf16):
    module=JointQKFusion(8,2) if kind=='joint' else DualStreamFusion(8,2)
    optimizer=torch.optim.AdamW(module.parameters(),lr=1e-3)
    values=[torch.randn(2,8,4,6) for _ in range(4)]
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):out=module(*values)
        if step==0:assert torch.count_nonzero(out)==0
        F.l1_loss(out.float(),values[0]).backward()
        if step==3:
            for name,p in module.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0,name
        optimizer.step()


def toy(tmp_path,monkeypatch,arm):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    from net.model_frequency_expert_ablation import AdaIR as Official
    reference=tmp_path/'official.ckpt';source=tmp_path/'donor.ckpt'
    torch.save(Official(configuration='original',**TINY).state_dict(),reference)
    torch.save(Donor(configuration='soft_tksa_soft',**TINY).state_dict(),source)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda variant,**kw:AdaIR(configuration='spatial_frequency_'+arm,**TINY))
    cfg=dict(arm=arm,epochs=40,run_name='toy',source_epoch=40,source_checkpoint=str(source),official_checkpoint=str(reference),
        precision='bf16-mixed',lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,migration_updates=1536,audit_per_task=1,
        five_task_profile='uniform_five',study_fingerprint='toy',source_sha256='toy',training_data_sha256='toy',official_sha256='toy',
        report_directory=str(tmp_path/'reports'))
    register();p=shared.build_parser();p.add_argument('--study-config',type=Path);p.add_argument('--five-task-profile')
    args=p.parse_args(command(cfg,tmp_path/'cfg.json')[4:])
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kw={}
    for name,p in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(args,key):kw[name]=getattr(args,key)
        elif p.default is inspect.Parameter.empty:raise AssertionError(name)
    module=FusionExperiment(**kw,study_configuration=cfg)
    module.log=lambda *a,**kw:None;module.log_dict=lambda *a,**kw:None
    return module


@pytest.mark.parametrize('arm',ARMS)
def test_training_optimizer_validation_interventions_and_native_resume(tmp_path,monkeypatch,arm):
    module=toy(tmp_path,monkeypatch,arm);optimizer=module.configure_optimizers()['optimizer']
    assert {g['name']:g['lr'] for g in optimizer.param_groups}==dict(frequency_shared=5e-6,new_modules=5e-5,main_backbone=2e-6)
    assert all(not p.requires_grad for n,p in module.net.named_parameters() if '.legacy.channel_cross_agg.' in n)
    module._optimizer_attempted_steps=1535;module._optimizer_successful_steps=1535;module.net.set_fusion_progress(1535/1536)
    x=torch.rand(1,3,32,32)
    loss=module.training_step(((['a'],torch.tensor([1])),x,torch.rand_like(x)),0)
    loss.backward();module.on_before_optimizer_step(optimizer);optimizer.step();module._optimizer_attempted_steps+=1
    assert module.net.fully_fused
    cp=dict(hyper_parameters=copy.deepcopy(dict(module.hparams)),state_dict=module.state_dict(),global_step=1536)
    module.on_save_checkpoint(cp);module.on_load_checkpoint(cp)
    module._trainer=SimpleNamespace(sanity_checking=False,current_epoch=4,
        val_dataloaders=SimpleNamespace(dataset=SimpleNamespace(sample_ids=[dict(de_type=t,clean_id=str(t)) for t in TASK_IDS])))
    with torch.no_grad():
        module.on_validation_epoch_start()
        for i,t in enumerate(TASK_IDS):module.validation_step((([str(t)],torch.tensor([t])),x,torch.rand_like(x)),i)
        module.on_validation_epoch_end()
    assert len(module._interventions)==(0 if arm=='control' else 25 if arm=='dual' else 20)
    import json
    row=json.loads((tmp_path/'reports/validation-005.json').read_text())
    assert row['denoise_sigma']==25 and len(row['metrics'])==5 and row['eligible']


def test_native_resume_selects_early_mixture_then_newer_pure_best(tmp_path):
    from test_value_source_resume import snapshot
    cfg,early,_=snapshot(0,tmp_path);_,pure,best=snapshot(3,tmp_path)
    cfg.update(arm='joint',migration_updates=1536,validation_cases=370)
    for cp,progress in ((early,.25),(pure,1.)):
        cp['hyper_parameters'].update(spatial_frequency_version=1,study_configuration=cfg)
        cp['state_dict']['net._fusion_progress']=torch.tensor(progress)
        p=cp['loops']['fit_loop']['epoch_loop.val_loop.batch_progress']['current'];p.update({k:370 for k in p})
    early['callbacks']['best'].update(best_model_path='',best_k_models={},best_model_score=None)
    torch.save(early,tmp_path/'last.ckpt');assert checkpoint_status(cfg,tmp_path)[0]==tmp_path/'last.ckpt'
    torch.save(pure,best);assert checkpoint_status(cfg,tmp_path)[0]==best
    pure['state_dict']['net._fusion_progress'].fill_(.75);torch.save(pure,best)
    with pytest.raises(RuntimeError,match='progress|migration'):checkpoint_status(cfg,tmp_path)


def test_best_and_eval_require_pure_fusion_and_eval_preserves_sigma25_png_fullgopro(tmp_path,monkeypatch):
    calls=[];cb=SimpleNamespace(on_validation_end=lambda *a:calls.append(1));guard_best(cb)
    module=SimpleNamespace(net=SimpleNamespace(fully_fused=False));cb.on_validation_end(None,module);assert not calls
    module.net.fully_fused=True;cb.on_validation_end(None,module);assert calls==[1]
    from experiments.multiscale_tksa.run import test_helpers
    monkeypatch.setattr(test_helpers,'ROOT',tmp_path)
    directory=tmp_path/'experiment_checkpoints/toy';directory.mkdir(parents=True)
    (directory/'best-balanced-003-0.1000.ckpt').touch()
    argv=evaluation_commands(parser().parse_args([]),dict(arm='joint',run_name='toy'),tmp_path/'out')
    assert len(argv)==2
    for cmd in argv:
        assert cmd[3]=='experiments.spatial_frequency.evaluate' and cmd[cmd.index('--denoise-sigmas')+1]=='25'
        assert '--save-images' in cmd and '--resume-evaluation' in cmd
    assert 'gopro-full' in argv[1][argv[1].index('--result-name')+1]
