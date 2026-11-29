import ast
import copy
import inspect
import numbers
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from experiments.cross_scale_encoder.model import AdaIR as Carrier
from net.model_frequency_expert_ablation import AdaIR as Official
from experiments.qurec_main.operators import QueryLocalGlobal,position_geometry
from experiments.qurec_main.model import AdaIR,ARMS,TARGET
from experiments.qurec_main.prototypes import auxiliary_losses
from experiments.qurec_main.losses import bounded_router_auxiliary
from experiments.qurec_main.run import parser,configuration,train_command
from experiments.qurec_main.train import QuReCExperiment,guard_best_checkpoint
from experiments.qurec_main.runtime import register

torch.set_num_threads(2)
TINY=dict(dim=8,num_blocks=[3,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
BANK=F.normalize(torch.randn(5,512,generator=torch.Generator().manual_seed(5)),dim=-1)


def make(arm):return AdaIR(configuration='qurec_main_'+arm,prototype_bank=BANK,**TINY)


def original_reference():
    path=Path(__file__).resolve().parents[1]/'third_party/qurec_reference/official_model.py'
    tree=ast.parse(path.read_text());names={'get_relative_position_cpb','get_seqlen_scale','_format_seq_length_scale','DQRM_LGRCM'}
    selected=[node for node in tree.body if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in names]
    class QK:
        @staticmethod
        def apply(q,k,bias,height,width,kernel):
            rows=[]
            for y in range(height):
                for x in range(width):
                    candidates=[]
                    for dy in range(-kernel//2+1,kernel//2+1):
                        for dx in range(-kernel//2+1,kernel//2+1):
                            cy,cx=y+dy,x+dx;offset=(dy+kernel//2)*kernel+dx+kernel//2
                            if 0<=cy<height and 0<=cx<width:
                                candidates.append((q[:,:,y*width+x]*k[:,:,cy*width+cx]).sum(-1)+bias[:,offset])
                            else:candidates.append(q[:,:,y*width+x].sum(-1)*0+float('-inf'))
                    rows.append(torch.stack(candidates,-1))
            return torch.stack(rows,2)
    class AV:
        @staticmethod
        def apply(weights,value,height,width,kernel):
            rows=[]
            for y in range(height):
                for x in range(width):
                    terms=[]
                    for dy in (-1,0,1):
                        for dx in (-1,0,1):
                            cy,cx=y+dy,x+dx
                            if 0<=cy<height and 0<=cx<width:
                                terms.append(weights[:,:,y*width+x,(dy+1)*3+dx+1,None]*value[:,:,cy*width+cx])
                    rows.append(torch.stack(terms).sum(0))
            return torch.stack(rows,2)
    namespace=dict(torch=torch,nn=nn,F=F,numbers=numbers,sw_qkrpb_cuda=QK,sw_av_cuda=AV)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),namespace)
    return namespace


def test_factorized_position_geometry_matches_pinned_original():
    ref=original_reference()
    for height,width,ph,pw in ((4,6,2,3),(1,3,1,1),(9,11,4,5)):
        actual=position_geometry(height,width,ph,pw,'cpu')
        index,coords=ref['get_relative_position_cpb']((height,width),(ph,pw),(height,width),device=torch.device('cpu'))
        torch.testing.assert_close(actual[0].flatten(),index.flatten(),atol=0,rtol=0)
        torch.testing.assert_close(actual[1],coords,atol=0,rtol=0)


def test_guided_attention_matches_original_formulas_outputs_and_gradients():
    ref=original_reference();torch.manual_seed(17)
    actual=QueryLocalGlobal(8,2,'guided',BANK)
    actual.local_gate_alpha.data.fill_(.2);actual.global_gate_alpha.data.fill_(-.1)
    reference=ref['DQRM_LGRCM'](8,None,num_heads=2,sr_ratio=2,is_extrapolation=True)
    reference.load_state_dict({k:v for k,v in actual.state_dict().items() if k!='degradation_prototypes'},strict=True)
    image=torch.randn(1,8,4,6)
    index,coords=ref['get_relative_position_cpb']((4,6),(2,3),(4,6),device=torch.device('cpu'))
    scale=torch.log(ref['get_seqlen_scale']((4,6),3,torch.device('cpu'))+6)
    a=actual(image)
    b=reference(image.flatten(2).transpose(1,2),4,6,index,coords,scale,text_prototypes=BANK).transpose(1,2).reshape_as(image)
    torch.testing.assert_close(a,b,atol=3e-7,rtol=3e-5)
    a.square().mean().backward();b.square().mean().backward()
    for name,p in actual.named_parameters():
        torch.testing.assert_close(p.grad,dict(reference.named_parameters())[name].grad,atol=2e-6,rtol=3e-4)


@pytest.mark.parametrize('mode',('lg','calibrated','guided'))
@pytest.mark.parametrize('bf16',(False,True))
def test_local_global_boundary_gradients_and_bf16(mode,bf16):
    core=QueryLocalGlobal(8,2,mode,BANK if mode=='guided' else None)
    optimizer=torch.optim.AdamW(core.parameters(),lr=1e-3)
    image=torch.randn(2,8,6,10)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):output=core(image)
        output.float().square().mean().backward()
        for name,p in core.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(),name
            if step:assert p.grad.abs().sum()>0,name
        optimizer.step()
    for h,w in ((1,1),(1,3),(7,11)):
        for audit in ('native','local_only','global_only'):
            core.audit_mode=audit
            out=core(torch.randn(1,8,h,w))
            assert torch.isfinite(out).all() and out.shape==(1,8,h,w)
    core.audit_mode='native';core.capture=True;core(torch.randn(1,8,6,10))
    assert float(core.cache['local_mass']+core.cache['global_mass'])==pytest.approx(1.,abs=2e-6)


@pytest.mark.parametrize('arm',ARMS)
def test_carrier_transfer_native_roundtrip_and_pure_path_excludes_legacy(arm):
    source=Carrier(configuration='cross_scale_encoder_cross',**TINY).eval()
    model=make(arm).eval();result=model.load_state_dict(source.state_dict(),strict=False)
    assert not result.unexpected_keys
    assert all(k.startswith(model.allowed_missing_from_original()) for k in result.missing_keys)
    image=torch.rand(1,3,32,48)
    with torch.no_grad():torch.testing.assert_close(model(image),source(image),atol=0,rtol=0)
    model.set_replacement_progress(1.)
    if arm!='control':
        layer=model.get_submodule(TARGET)
        torch.testing.assert_close(layer.replacement.q.weight,source.get_submodule(TARGET).qkv.weight[:16,:,0,0])
        assert torch.count_nonzero(layer.replacement.proj.weight)==0
        assert torch.count_nonzero(layer.replacement.proj.bias)==0
        handle=layer.legacy.register_forward_hook(lambda *a:pytest.fail('Pure replacement must not execute legacy attention'))
    with torch.no_grad():expected=model(image)
    if arm!='control':handle.remove()
    native=make(arm).eval();native.load_state_dict(model.state_dict())
    assert native.replacement_complete
    with torch.no_grad():torch.testing.assert_close(native(image),expected,atol=0,rtol=0)
    with pytest.raises(RuntimeError):model.load_state_dict(make('lg' if arm!='lg' else 'guided').state_dict())
    with pytest.raises(RuntimeError):model.load_state_dict(Official(configuration='original',**TINY).state_dict(),strict=False)


def test_auxiliary_budget_only_updates_router_and_preserves_encoder_l1_gradient():
    class Toy(nn.Module):
        def __init__(self):
            super().__init__();self.router_proj=nn.Linear(3,5);self.restore=nn.Linear(5,1)
            self.routing_logit_scale=nn.Parameter(torch.tensor(0.))
    core=Toy();feature=nn.Parameter(torch.randn(2,3))
    logits=core.router_proj(feature)*core.routing_logit_scale.exp()
    reconstruction=core.restore(logits.softmax(-1)).square().mean()
    auxiliary=100*F.cross_entropy(logits,torch.tensor([0,1]))
    expected=torch.autograd.grad(reconstruction,feature,retain_graph=True)[0]
    loss,stats=bounded_router_auxiliary(reconstruction,auxiliary,core,.1)
    torch.testing.assert_close(loss,reconstruction+auxiliary)
    loss.backward();torch.testing.assert_close(feature.grad,expected,atol=0,rtol=0)
    assert stats['auxiliary_gradient_applied_norm']<=stats['reconstruction_gradient_norm']*.100001


def test_task_labels_merge_noise_sigmas_and_weak_losses_have_gradients():
    logits=torch.randn(7,4,5,requires_grad=True)
    probabilities=logits.softmax(-1)
    matching,balance,accuracy=auxiliary_losses(probabilities,torch.arange(7))
    assert 0<=accuracy<=1 and matching>0
    (matching+.01*balance).backward();assert torch.isfinite(logits.grad).all()


def experiment(tmp_path,monkeypatch,arm):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    official=tmp_path/'official.ckpt';initial=tmp_path/'carrier.ckpt'
    torch.save(Official(configuration='original',**TINY).state_dict(),official)
    torch.save(Carrier(configuration='cross_scale_encoder_cross',**TINY).state_dict(),initial)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda variant,**kw:make(variant.rsplit('_',1)[-1]))
    register();args=parser().parse_args(['--official',str(official),'--init-ckpt',str(initial)])
    args.initial_info=dict(sha256='initial',epoch=18,run_name='carrier',source_sha256='carrier-code')
    cfg=configuration(args,arm,'code','data','official');cfg['report_directory']=str(tmp_path/'reports')
    cli=shared.build_parser();cli.add_argument('--study-config',type=Path)
    parsed=cli.parse_args(train_command(cfg,tmp_path/'configuration.json')[4:])
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kwargs={}
    for name,p in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(parsed,key):kwargs[name]=getattr(parsed,key)
        elif p.default is inspect.Parameter.empty:raise AssertionError(name)
    module=QuReCExperiment(**kwargs,study_configuration=cfg,updates_per_epoch=384,warmup_updates=0,
        lr_start_factor=1.,lr_min_factor=1.,study_fingerprint=cfg['study_fingerprint'],source_sha256='code',
        training_data_sha256='data',official_sha256='official',training_precision='bf16-mixed')
    module.log=lambda *a,**kw:None;module.log_dict=lambda *a,**kw:None
    return module


@pytest.mark.parametrize('arm',ARMS)
def test_training_groups_gradient_budget_stage_restore_and_validation(tmp_path,monkeypatch,arm):
    model=experiment(tmp_path,monkeypatch,arm)
    optimizer=model.configure_optimizers()['optimizer']
    expected=dict(frequency_shared=5e-6,main_backbone=2e-6)
    if arm!='control':expected['new_modules']=5e-5
    assert {g['name']:g['lr'] for g in optimizer.param_groups}==expected
    assert all(not p.requires_grad for n,p in model.net.named_parameters() if '.legacy.' in n)
    model._optimizer_successful_steps=1536;model._optimizer_attempted_steps=1536;model.net.set_replacement_progress(1.)
    batch=((['a'],torch.tensor([3])),torch.rand(1,3,32,32),torch.rand(1,3,32,32))
    loss=model.training_step(batch,0);assert torch.isfinite(loss)
    loss.backward();model.on_before_optimizer_step(optimizer);optimizer.step();model._optimizer_attempted_steps+=1
    cp=dict(hyper_parameters=copy.deepcopy(dict(model.hparams)),state_dict=model.state_dict(),global_step=1537)
    model.on_save_checkpoint(cp);model.on_load_checkpoint(cp)
    assert model._optimizer_successful_steps==1537
    model._trainer=SimpleNamespace(sanity_checking=False,current_epoch=4,
        val_dataloaders=SimpleNamespace(dataset=SimpleNamespace(sample_ids=[dict(de_type=i,clean_id=str(i)) for i in range(7)])))
    with torch.no_grad():
        model.on_validation_epoch_start()
        for i in range(7):model.validation_step((([str(i)],torch.tensor([i])),torch.rand(1,3,32,32),torch.rand(1,3,32,32)),i)
        model.on_validation_epoch_end()
    assert len(model._interventions)==(28 if arm=='guided' else 16 if arm=='calibrated' else 12 if arm=='lg' else 0)


def test_best_callback_ignores_migration_without_quality_gates():
    calls=[];callback=SimpleNamespace(on_validation_end=lambda *a:calls.append(1))
    guard_best_checkpoint(callback)
    module=SimpleNamespace(net=SimpleNamespace(replacement_complete=False))
    callback.on_validation_end(None,module);assert not calls
    module.net.replacement_complete=True;callback.on_validation_end(None,module);assert calls==[1]


def test_resume_accepts_migration_last_and_newer_pure_best(tmp_path):
    from test_value_source_resume import snapshot
    from experiments.qurec_main.run import checkpoint_status
    cfg,early,_=snapshot(0,tmp_path);_,pure,best=snapshot(3,tmp_path)
    cfg.update(arm='guided',replacement_updates=1536)
    for cp,alpha in ((early,.25),(pure,1.)):
        cp['hyper_parameters'].update(qurec_main_version=1,study_configuration=cfg)
        cp['state_dict']['net.'+TARGET+'.replacement_progress']=torch.tensor(alpha)
    early['callbacks']['best'].update(best_model_path='',best_k_models={},best_model_score=None)
    torch.save(early,tmp_path/'last.ckpt')
    assert checkpoint_status(cfg,tmp_path)[0]==tmp_path/'last.ckpt'
    torch.save(pure,best)
    assert checkpoint_status(cfg,tmp_path)[0]==best
    pure['state_dict']['net.'+TARGET+'.replacement_progress'].fill_(.75)
    torch.save(pure,best)
    with pytest.raises(RuntimeError,match='progress|migration'):checkpoint_status(cfg,tmp_path)


def test_evaluation_rejects_migration_or_missing_weights(tmp_path,monkeypatch):
    from experiments.qurec_main import evaluate,run
    path=tmp_path/'migration.ckpt'
    torch.save(dict(hyper_parameters=dict(qurec_main_version=1,study_configuration=dict(arm='guided')),
                    state_dict={'net.'+TARGET+'.replacement_progress':torch.tensor(.5)}),path)
    monkeypatch.setattr('sys.argv',['evaluate','--ckpt',str(path)])
    with pytest.raises(RuntimeError,match='fully replaced'):evaluate.main()
    monkeypatch.setattr(run,'ROOT',tmp_path);monkeypatch.setattr(run.test_helpers,'ROOT',tmp_path)
    monkeypatch.setattr('sys.argv',['run','--phase','evaluate'])
    monkeypatch.setattr(run,'training_data_digest',lambda:pytest.fail('Reject missing weights before scanning data'))
    with pytest.raises(RuntimeError,match='Train that arm first'):run.main()


@pytest.mark.parametrize('arm',('guided','calibrated','lg'))
def test_zero_head_learns_before_gate_memory_and_pure_path_is_trainable(arm):
    source=Carrier(configuration='cross_scale_encoder_cross',**TINY)
    model=make(arm);model.load_state_dict(source.state_dict(),strict=False)
    model.set_replacement_progress(1.)
    core=model.get_submodule(TARGET).replacement
    optimizer=torch.optim.AdamW(core.parameters(),lr=1e-3)
    image=torch.rand(1,3,32,32);target=torch.rand_like(image)
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        F.l1_loss(model(image),target).backward()
        if step==0:
            assert core.proj.weight.grad.abs().sum()>0
            assert core.q.weight.grad.abs().sum()==0
        if step==2:
            for name,p in core.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0,name
        optimizer.step()
