import copy
import inspect
import json
from pathlib import Path
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from experiments import loss_comparison as suite
from experiments.loss_comparison_losses import (ARMS,structure_error,restoration_loss,
    output_gradient_statistics)
from utils.evaluation_progress import file_digest,protocol_digest

torch.set_num_threads(2)
TINY=dict(dim=8,num_blocks=[4,6,1,1],num_refinement_blocks=1,heads=[1,2,2,4])


def test_structure_matches_independent_multiscale_signed_gradient_formula():
    p=torch.rand(2,3,24,32,requires_grad=True);target=torch.rand_like(p)
    expected=[]
    for scale in (1,2,4):
        a,b=(p,target) if scale==1 else (F.avg_pool2d(p,scale),F.avg_pool2d(target,scale))
        dx=((a[...,1:]-a[...,:-1])-(b[...,1:]-b[...,:-1])).abs().flatten(1).mean(1)
        dy=((a[...,1:,:]-a[...,:-1,:])-(b[...,1:,:]-b[...,:-1,:])).abs().flatten(1).mean(1)
        expected.append((dx+dy)/2)
    torch.testing.assert_close(structure_error(p,target),torch.stack(expected).mean(0))


def test_structure_is_not_duplicate_pixel_l1_and_retains_signed_edges():
    target=torch.full((1,3,16,16),.2)
    p=(target+.1).requires_grad_(True)
    assert structure_error(p,target).item()==0
    assert (p-target).abs().mean()>0
    zero=structure_error(p,p.detach()).mean();zero.backward()
    assert torch.isfinite(p.grad).all() and p.grad.abs().sum()==0
    t=torch.rand(1,3,16,16)
    assert structure_error(1-t,t)>0 # equal edge magnitudes, reversed gradient signs


@pytest.mark.parametrize('arm',ARMS)
def test_all_task_labels_do_not_change_loss_or_gradients(arm):
    p=torch.rand(5,3,16,16,requires_grad=True);target=torch.rand_like(p)
    a,_=restoration_loss(p,target,[1,3,4,5,6],arm,.1,.5)
    b,_=restoration_loss(p,target,[6]*5,arm,.1,.5)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    ga=torch.autograd.grad(a,p,retain_graph=True)[0];gb=torch.autograd.grad(b,p)[0]
    torch.testing.assert_close(ga,gb,atol=0,rtol=0)


def test_structure_fp32_and_output_only_calibration():
    p=torch.rand(2,3,16,16,dtype=torch.bfloat16);t=torch.rand_like(p)
    with torch.autocast('cpu',dtype=torch.bfloat16):loss=structure_error(p,t)
    assert loss.dtype==torch.float32 and torch.isfinite(loss).all()
    result=output_gradient_statistics(p,t)
    assert all(result[arm]['gradient_ratio']>0 for arm in ARMS[1:])


def test_four_jobs_same_source_and_budget_correct_subprocesses_and_context_restored():
    old=tuple((module,key,getattr(module,key)) for module,key in (
        (suite.queue,'ARMS'),(suite.queue,'parser'),(suite.train,'VARIANTS'),
        (suite.calibration,'load_calibration'),(suite.train,'FrequencyLossExperiment'),(suite.uniform,'MODULE')))
    with suite.comparison_entrypoints():
        args=suite.queue.parser().parse_args([])
        assert args.epochs==15 and args.arms==list(ARMS) and args.frequency_scope=='all'
        jobs=suite.queue.configurations(args)
        assert [cfg['arm'] for cfg in jobs]==list(ARMS)
        for cfg in jobs:
            assert cfg['source_epoch']==65 and cfg['epochs']==15 and cfg['backbone_scope']=='all'
            assert cfg['source_sha256']==suite.source_digest()
            assert cfg['study_fingerprint']==protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'})
            assert json.loads(json.dumps(cfg))==cfg
            argv=suite.queue.command(cfg,Path('/tmp/comparison.json'))
            assert argv[3]==suite.MODULE and argv[argv.index('--epochs')+1]=='15'
            assert argv[argv.index('--init-backbone')+1]==cfg['source_checkpoint']
        common=[{k:v for k,v in cfg.items() if k not in ('arm','loss','run_name','report_directory','study_fingerprint')} for cfg in jobs]
        assert all(cfg==common[0] for cfg in common)
        assert suite.recipe(jobs[0])['auxiliary_arms']==['fft','focal','structure']
    for module,key,value in old:assert getattr(module,key) is value


def test_calibration_balanced_training_only_shared_fixed_weights_and_integrity(tmp_path,monkeypatch):
    class Model(nn.Module):
        def __init__(self,**kwargs):super().__init__();self.anchor=nn.Parameter(torch.tensor(.97))
        def forward(self,x):return x*self.anchor+.02
    source=tmp_path/'source.ckpt';torch.save(Model().state_dict(),source)
    seen=[]
    class Sampler:
        def set_epoch(self,epoch):self.epoch=epoch
        def __iter__(self):return iter((i,i,self.epoch) for i in range(10))
    class Dataset:
        is_training=True
        sample_ids=[dict(de_type=t) for t in (1,3,4,5,6)*2]
        sampler=Sampler()
        def __init__(self,args):assert args.dataset_split=='train'
        def __getitem__(self,key):
            seen.append(key);x=torch.rand(3,16,16)
            return [str(key[0]),self.sample_ids[key[0]]['de_type']],x,x+.01
    monkeypatch.setattr(suite.calibration,'AdaIR',Model)
    monkeypatch.setattr(suite.calibration,'FiveTaskDataset',Dataset)
    cfg=dict(source_checkpoint=str(source),source_checkpoint_sha256=file_digest(source),source_sha256='code',
        training_data_sha256='data',source_epoch=65,seed=20261013,calibration_per_task=2,
        frequency_loss_scope='all',frequency_gradient_ratio=.1,maximum_frequency_weight=10.,
        calibration_path=str(tmp_path/'calibration.json'))
    with suite.comparison_entrypoints():
        result=suite.calibrate(cfg,'cpu')
        assert len(result['records'])==10 and all(k[2]==65 for k in seen)
        assert set(result['weights'])=={'fft','focal','structure'}
        assert all(sum(r['task']==task for r in result['records'])==2 for task in (1,3,4,5,6))
        seen.clear();assert suite.calibrate(cfg,'cpu')==result and not seen
        tampered=copy.deepcopy(result);tampered['weights']['structure']*=2
        Path(cfg['calibration_path']).write_text(json.dumps(tampered))
        with pytest.raises(RuntimeError,match='content changed'):suite.load_calibration(cfg)
    assert file_digest(source)==cfg['source_checkpoint_sha256']


def experiment(tmp_path,monkeypatch,arm):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    from experiments.star_encoder_transfer.model import AdaIR
    from net.model_frequency_expert_ablation import AdaIR as Official
    from experiments.frequency_loss.runtime import register
    reference=tmp_path/'official.ckpt';torch.save(Official(configuration='original',**TINY).state_dict(),reference)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda *a,**kw:AdaIR(configuration='star_encoder_transfer_l2_joint',**TINY))
    monkeypatch.setattr(suite.train,'load_calibration',lambda cfg:dict(weights=dict(fft=.1,focal=1.,structure=.2),integrity='calibration'))
    cfg=dict(arm=arm,epochs=15,run_name='toy',source_epoch=65,source_checkpoint=str(reference),official_checkpoint=str(reference),
        precision='bf16-mixed',lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,audit_per_task=1,
        five_task_profile='uniform_five',study_fingerprint='toy',source_sha256='toy',training_data_sha256='toy',
        official_sha256='toy',full_validation_every=5,report_directory=str(tmp_path/'reports'),
        frequency_warmup_updates=384,frequency_loss_scope='all',loss='final_L1_plus_'+arm)
    register();p=shared.build_parser();p.add_argument('--study-config',type=Path);p.add_argument('--five-task-profile')
    with suite.comparison_entrypoints():argv=suite.queue.command(cfg,tmp_path/'cfg.json')
    args=p.parse_args(argv[4:]);args.init_backbone=None
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kwargs={}
    for name,param in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(args,key):kwargs[name]=getattr(args,key)
        elif param.default is inspect.Parameter.empty:raise AssertionError(name)
    module=suite.LossComparisonExperiment(**kwargs,study_configuration=cfg)
    module.log=lambda *a,**kw:None;module.log_dict=lambda *a,**kw:None
    return module


@pytest.mark.parametrize('arm',ARMS)
def test_tiny_cpu_backward_and_native_checkpoint_restore(tmp_path,monkeypatch,arm):
    module=experiment(tmp_path,monkeypatch,arm)
    assert all(p.requires_grad for n,p in module.net.named_parameters() if not module.net.is_permanently_frozen_parameter(n))
    with torch.autocast('cpu',dtype=torch.bfloat16):
        loss=module.training_step((['ids',torch.tensor([1,3])],torch.rand(2,3,32,32),torch.rand(2,3,32,32)),0)
    loss.backward();assert module.net.patch_embed.proj.weight.grad.abs().sum()>0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.net.parameters() if p.requires_grad)
    optimizer=module.configure_optimizers()['optimizer']
    module.on_before_optimizer_step(optimizer);optimizer.step();module._optimizer_attempted_steps=1
    cp=dict(hyper_parameters=copy.deepcopy(dict(module.hparams)),state_dict=module.state_dict(),global_step=1)
    module.on_save_checkpoint(cp);module.on_load_checkpoint(cp)
    assert module.hparams.loss_comparison_version==1 and module._optimizer_successful_steps==1


def test_real_lightning_tiny_structure_run_resume_and_best_selection(tmp_path,monkeypatch):
    import test_star_encoder as previous
    monkeypatch.setattr(previous,'experiment',lambda path,patch,unused:experiment(path,patch,'structure'))
    previous.test_lightning_sparse_full_validation_selection_and_native_resume(tmp_path,monkeypatch)


@pytest.mark.parametrize('flag,target',[('--study-config','train'),('--ckpt','evaluate')])
def test_child_entrypoints_keep_own_identity_and_structure_arm(monkeypatch,flag,target):
    import sys
    module=getattr(suite,target)
    calls=[]
    def main():
        calls.append(True)
        assert module.source_digest()==suite.source_digest()
        assert suite.queue.VARIANTS['structure']=='cart_ablation_star_encoder_transfer_l2_joint'
        assert suite.calibration.recipe is suite.recipe
        if target=='train':assert module.FrequencyLossExperiment is suite.LossComparisonExperiment
        else:assert 'structure' in module.ARMS
    monkeypatch.setattr(module,'main',main)
    monkeypatch.setattr(sys,'argv',['suite',flag,'/tmp/path'])
    suite.main();assert calls


def test_evaluation_queue_routes_all_children_to_same_adapter(tmp_path,monkeypatch,capsys):
    cfg=dict(report_directory=str(tmp_path/'structure'),arm='structure')
    (tmp_path/'structure').mkdir();(tmp_path/'structure/configuration.json').write_text(json.dumps(cfg))
    with suite.comparison_entrypoints():
        with monkeypatch.context() as patch:
            args=suite.queue.parser().parse_args(['--phase','evaluate','--arms','structure','--dry-run'])
            patch.setattr(suite.queue,'configurations',lambda unused:[cfg])
            patch.setattr(suite.queue.base,'evaluation_commands',lambda *unused:[
                ['python','-u','-m','experiments.frequency_loss.evaluate','--ckpt','/tmp/native','--save-images']])
            suite.uniform.evaluation_queue(args)
    output=capsys.readouterr().out
    assert '-m experiments.loss_comparison ' in output and '--save-images' in output
