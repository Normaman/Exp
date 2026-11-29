import copy
import json
from pathlib import Path
import pytest
import torch
from torch.nn import functional as F
from experiments.adaptive_kernel.operators import AdaptiveKernelOperator,apply_local_kernels
from experiments.adaptive_kernel.model import AdaIR,PREFIX,ARMS
from experiments.star_encoder_transfer.model import AdaIR as Source
from experiments.adaptive_kernel.train import optimizer_groups
from experiments.adaptive_kernel.run import parser,training_command
from experiments.adaptive_kernel.runtime import native_checkpoint,migration_fingerprint

KW=dict(dim=8,num_blocks=[3,2,2,1],num_refinement_blocks=1,heads=[1,2,4,8])


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(9);torch.set_num_threads(2)


def source():
    net=Source(configuration='star_encoder_transfer_l2_joint',**KW).eval()
    with torch.no_grad():
        for i in (1,2,3):
            getattr(net,f'fre{i}').para1.fill_(.5)
            getattr(net,f'fre{i}').para2.fill_(.25)
    return net


@pytest.mark.parametrize('arm',ARMS)
def test_identity_initial_kernel_and_blind_operator(arm):
    net=AdaptiveKernelOperator(4,arm)
    value=torch.randn(2,4,11,13)
    torch.testing.assert_close(net(value),value,atol=2e-6,rtol=2e-6)
    masks=net.group_masks
    torch.testing.assert_close(masks.sum(0),torch.ones_like(masks[0]),atol=0,rtol=0)
    assert masks[0,0,0]==1 and masks[1].sum()>0


def test_chunked_application_equals_full_unfold_and_backward():
    value=torch.randn(2,3,9,11,requires_grad=True)
    kernels=torch.randn(2,9,11,7,7,requires_grad=True)
    reference=(F.unfold(F.pad(value,(3,)*4,mode='replicate'),7).reshape(2,3,49,99)*
               kernels.reshape(2,99,49).transpose(1,2)[:,None]).sum(2).reshape(2,3,9,11)
    output=apply_local_kernels(value,kernels,row_chunk=4,recompute=True)
    torch.testing.assert_close(output,reference,atol=1e-5,rtol=1e-5)
    grads=torch.autograd.grad(output.square().mean(),(value,kernels),retain_graph=True)
    expected=torch.autograd.grad(reference.square().mean(),(value,kernels))
    for a,b in zip(grads,expected):torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
    with pytest.raises(ValueError):apply_local_kernels(value,kernels[:,:8])


def test_equal_group_gains_are_spatial_scalar_and_not_hard_clipping():
    dynamic=AdaptiveKernelOperator(4,'dynamic');spectral=AdaptiveKernelOperator(4,'spectral')
    with torch.no_grad():
        dynamic.kernel_generator.weight.normal_(0,.03)
        dynamic.kernel_generator.bias.normal_(0,.03)
        dynamic.gain_generator.weight[0].normal_(0,.1)
        dynamic.gain_generator.weight[1].copy_(dynamic.gain_generator.weight[0])
        dynamic.gain_generator.bias.fill_(.3)
    spectral.load_state_dict(dynamic.state_dict());x=torch.randn(2,4,8,9)
    torch.testing.assert_close(spectral.kernel_field(x),dynamic.kernel_field(x),atol=1e-6,rtol=2e-6)
    assert dynamic.kernel_field(x).min()<0  # signed restoration kernels, not a lowpass constraint


def test_frequency_selection_and_position_alignment_actually_change_output():
    net=AdaptiveKernelOperator(4,'spectral')
    with torch.no_grad():net.gain_generator.weight.normal_(0,.6)
    x=torch.randn(1,4,13,17);native=net(x)
    for mode in ('flat_groups','shuffle_gains','kernel_identity'):
        net.audit_mode=mode
        assert (native-net(x)).abs().max()>1e-3
    net.audit_mode='native'
    torch.testing.assert_close(native,net(x),atol=0,rtol=0)
    net(x).square().mean().backward()
    for module in (net.kernel_generator,net.gain_generator):
        assert module.weight.grad.abs().sum()>0 and torch.isfinite(module.weight.grad).all()


@pytest.mark.parametrize('arm',ARMS)
def test_network_replaces_only_fre3_and_native_roundtrip(arm):
    original=source();state={k:v.clone() for k,v in original.state_dict().items()}
    net=AdaIR(configuration=PREFIX+arm,source_state=state,**KW).eval()
    assert not hasattr(net.fre3,'fft') and not hasattr(net.fre3,'frequency_refine')
    assert not hasattr(net.fre3,'channel_cross_l') and not hasattr(net.fre3,'conv1')
    for name,value in state.items():
        torch.testing.assert_close(original.state_dict()[name],value,atol=0,rtol=0)
        if not name.startswith('fre3.'):
            torch.testing.assert_close(net.state_dict()[name],value,atol=0,rtol=0)
    for part in ('channel_cross_agg','para1','para2'):
        a=getattr(net.fre3,part);b=getattr(original.fre3,part)
        if isinstance(a,torch.nn.Parameter):torch.testing.assert_close(a,b,atol=0,rtol=0)
        else:
            for key,value in b.state_dict().items():torch.testing.assert_close(a.state_dict()[key],value,atol=0,rtol=0)
    x=torch.rand(1,3,32,32)
    with torch.no_grad():prediction=net(x)
    assert prediction.shape==x.shape and torch.isfinite(prediction).all()
    native=AdaIR(configuration=PREFIX+arm,**KW).eval();native.load_state_dict(net.state_dict())
    with torch.no_grad():torch.testing.assert_close(native(x),prediction,atol=0,rtol=0)
    with pytest.raises(RuntimeError,match='Native'):native.load_state_dict(state,strict=False)


def test_common_migration_gives_identical_models_and_rejects_learned_gains():
    dynamic=AdaIR(configuration=PREFIX+'dynamic',source_state=source().state_dict(),**KW).eval()
    spectral=AdaIR(configuration=PREFIX+'spectral',**KW).eval()
    with torch.no_grad():dynamic.fre3.operator.kernel_generator.weight.normal_(0,.01)
    spectral.load_migration(dynamic.state_dict())
    x=torch.rand(1,3,32,32)
    with torch.no_grad():torch.testing.assert_close(dynamic(x),spectral(x),atol=4e-6,rtol=3e-5)
    assert sum(p.numel() for p in dynamic.parameters())==sum(p.numel() for p in spectral.parameters())
    bad=copy.deepcopy(dynamic.state_dict());bad['fre3.operator.gain_generator.bias'][0]=.1
    with pytest.raises(RuntimeError,match='neutral'):spectral.load_migration(bad)
    with pytest.raises(RuntimeError):spectral.load_state_dict(dynamic.state_dict())


def test_all_active_unfrozen_finite_backward_and_disjoint_groups():
    net=AdaIR(configuration=PREFIX+'spectral',source_state=source().state_dict(),**KW).train()
    x=torch.rand(2,3,32,32);target=torch.rand_like(x)
    F.l1_loss(net(x),target).backward()
    assert net.fre3.operator.kernel_generator.weight.grad.abs().sum()>0
    assert net.fre3.operator.gain_generator.weight.grad.abs().sum()>0
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    assert all(p.requires_grad for n,p in net.named_parameters() if not net.is_permanently_frozen_parameter(n))
    groups=optimizer_groups(net,dict(lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5))
    ids=[id(p) for g in groups for p in g['params']]
    assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in net.parameters() if p.requires_grad}
    assert {g['name']:g['lr'] for g in groups}==dict(main_backbone=2e-6,frequency_shared=5e-6,new_modules=5e-5)


def test_cli_has_no_original_continuation_and_native_resume_rejects_partial(tmp_path):
    args=parser().parse_args([])
    assert args.arms==['spectral','dynamic'] and args.epochs==40
    command=training_command('/tmp/config.json','/tmp/last.ckpt')
    assert command[-2:]==['--resume','/tmp/last.ckpt'] and '--init-backbone' not in command
    cfg=dict(samples_per_epoch=3072,batch_size=2,accumulate_grad_batches=4,epochs=40)
    cp=dict(hyper_parameters=dict(adaptive_kernel_version=1,study_configuration=cfg),
        epoch=0,global_step=384,successful_updates=383,validated_epoch=1)
    path=tmp_path/'last.ckpt';torch.save(cp,path)
    with pytest.raises(RuntimeError,match='complete'):native_checkpoint(path,cfg)
    cp['successful_updates']=384;torch.save(cp,path)
    assert native_checkpoint(path,cfg)[1]==1


def test_migration_signature_is_shared_across_arms():
    keys=('version','seed','source_checkpoint_sha256','source_sha256','training_data_sha256',
          'source_epoch','kernel_size','frequency_groups','row_chunk','target','patch_size',
          'prepare_max_steps','prepare_check_every','prepare_per_task','prepare_lr','init_tolerance')
    cfg={k:1 for k in keys}
    assert migration_fingerprint(dict(cfg,arm='dynamic'))==migration_fingerprint(dict(cfg,arm='spectral'))


def test_tiny_cpu_lightning_save_and_exact_resume(tmp_path,monkeypatch):
    import lightning.pytorch as pl
    from torch.utils.data import Dataset,DataLoader,SequentialSampler
    from experiments.adaptive_kernel import train
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
    from train_experiment import make_latest_checkpoint
    class Data(Dataset):
        sample_ids=[dict(de_type=t) for t in (1,3,4,5,6)]
        def __len__(self):return 5
        def __getitem__(self,index):
            x=torch.full((3,32,32),.1+.1*index)
            return (str(index),self.sample_ids[index]['de_type']),x,x*.9
    class Sampler(SequentialSampler):
        def set_epoch(self,epoch):self.epoch=epoch
        def __iter__(self):return iter(range(4))
        def __len__(self):return 4
    original=source();ref=tmp_path/'source.ckpt';torch.save(original.state_dict(),ref)
    monkeypatch.setattr(train,'AdaIR',lambda configuration:AdaIR(configuration=configuration,**KW))
    monkeypatch.setattr(train,'Official',lambda configuration:Source(configuration='star_encoder_transfer_l2_joint',**KW))
    def full(*args):
        metrics={t:dict(psnr=30.,ssim=.9,count=1) for t in ('denoise_25','derain','dehaze','deblur','enhance')}
        return dict(score=1.,metrics=dict(current=metrics),delta_vs_source={t:0. for t in metrics})
    monkeypatch.setattr(train,'full_validation',full)
    cfg=dict(arm='spectral',model_variant='cart_ablation_'+PREFIX+'spectral',epochs=3,
        lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,source_epoch=0,
        report_directory=str(tmp_path),audit_per_task=0,full_validation_every=2,official_checkpoint=str(ref),
        samples_per_epoch=4,batch_size=2,accumulate_grad_batches=1)
    data=Data();training=DataLoader(data,batch_size=2,sampler=Sampler(data));validation=DataLoader(data,batch_size=1)
    def callbacks(resume=False):
        best=train.FullImageBest(dirpath=tmp_path,filename='best-balanced-{epoch:03d}-{val_score:.4f}',
            monitor='val_score',mode='max',save_top_k=1,save_on_train_epoch_end=False,auto_insert_metric_name=False)
        return ([BalancedCheckpointResume(best)] if resume else [])+[best,make_latest_checkpoint(tmp_path)]
    module=train.Experiment(cfg)
    trainer=pl.Trainer(accelerator='cpu',max_epochs=2,logger=False,callbacks=callbacks(),
        enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=-1)
    trainer.fit(module,training,validation)
    cp,epoch=native_checkpoint(tmp_path/'last.ckpt',cfg)
    assert epoch==2 and cp['successful_updates']==4
    assert len(list(tmp_path.glob('best-balanced-*.ckpt')))==1
    resumed=train.Experiment(cfg)
    trainer=pl.Trainer(accelerator='cpu',max_epochs=3,logger=False,callbacks=callbacks(True),
        enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=0)
    trainer.fit(resumed,training,validation,ckpt_path=tmp_path/'last.ckpt')
    cp,epoch=native_checkpoint(tmp_path/'last.ckpt',cfg)
    assert epoch==3 and cp['successful_updates']==6


def test_common_bounded_migration_is_reused_and_preserves_nonreplaced_weights(tmp_path,monkeypatch):
    from experiments.adaptive_kernel import prepare
    from utils.evaluation_progress import file_digest
    old=source();path=tmp_path/'source.ckpt';torch.save(old.state_dict(),path)
    digest=file_digest(path)
    cfg=dict(seed=20261013,source_checkpoint=str(path),source_checkpoint_sha256=digest,
        migration_directory=str(tmp_path/'migration'),prepare_per_task=1,init_tolerance=.15,
        prepare_max_steps=1,prepare_check_every=1,prepare_lr=1e-4,source_epoch=0,
        samples_per_epoch=3072,batch_size=2)
    class Data:
        sample_ids=[dict(de_type=t) for t in (1,3,4,5,6)]
        def __init__(self,args):self.sampler=self
        def set_epoch(self,epoch):pass
        def __iter__(self):return iter((i%5,i,0) for i in range(3072))
        def __getitem__(self,key):
            index=key[0] if isinstance(key,tuple) else key
            x=torch.full((3,32,32),.2+.1*index)
            return (str(index),self.sample_ids[index]['de_type']),x,x*.8
    monkeypatch.setattr(prepare,'Source',lambda configuration:Source(configuration=configuration,**KW))
    monkeypatch.setattr(prepare,'AdaIR',lambda configuration,source_state=None:AdaIR(
        configuration=configuration,source_state=source_state,**KW))
    monkeypatch.setattr(prepare,'data_args',lambda *args:None)
    monkeypatch.setattr(prepare,'FiveTaskDataset',Data)
    monkeypatch.setattr(prepare,'select_indices',lambda *args:list(range(5)))
    monkeypatch.setattr(prepare,'migration_fingerprint',lambda cfg:'synthetic-common-migration')
    # Controlled gate values test orchestration, NOT claimed model quality.
    counter=[0]
    def metric(*args):
        index=counter[0];counter[0]+=1
        return (30. if index<5 else 29. if index<10 else 29.9),.9
    monkeypatch.setattr(prepare,'tensor_metrics',metric)
    # The reusable-check helper imports its own signature; match it explicitly.
    from experiments.adaptive_kernel import runtime
    monkeypatch.setattr(runtime,'migration_fingerprint',lambda cfg:'synthetic-common-migration')
    prepared=prepare.run(cfg,device='cpu')
    state=torch.load(prepared,map_location='cpu',weights_only=False)['state_dict']
    outcome=json.loads((tmp_path/'migration/report.json').read_text())
    assert outcome['passed'] and outcome['fitting_updates_executed']==1
    assert outcome['common_initial_output_max_difference']<1e-4
    assert file_digest(path)==digest
    for name,value in old.state_dict().items():
        if not name.startswith('fre3.'):
            torch.testing.assert_close(state['net.'+name],value,atol=0,rtol=0)
    for name,value in state.items():
        if name.startswith('net.fre3.operator.gain_generator.'):assert value.abs().max()==0
    assert prepare.run(cfg,device='cpu')==prepared


def test_prepare_rejects_damaged_initialization_when_fitting_disabled(tmp_path,monkeypatch):
    from experiments.adaptive_kernel import prepare
    from utils.evaluation_progress import file_digest
    old=source();path=tmp_path/'source.ckpt';torch.save(old.state_dict(),path)
    cfg=dict(seed=1,source_checkpoint=str(path),source_checkpoint_sha256=file_digest(path),
        migration_directory=str(tmp_path/'migration'),prepare_per_task=1,init_tolerance=.15,prepare_max_steps=0)
    class Data:
        def __init__(self,args):pass
        def __getitem__(self,index):
            x=torch.ones(3,32,32)*.2
            return (str(index),(1,3,4,5,6)[index]),x,x
    monkeypatch.setattr(prepare,'Source',lambda configuration:Source(configuration=configuration,**KW))
    monkeypatch.setattr(prepare,'AdaIR',lambda configuration,source_state=None:AdaIR(
        configuration=configuration,source_state=source_state,**KW))
    monkeypatch.setattr(prepare,'data_args',lambda *args:None)
    monkeypatch.setattr(prepare,'FiveTaskDataset',Data)
    monkeypatch.setattr(prepare,'select_indices',lambda *args:list(range(5)))
    monkeypatch.setattr(prepare,'migration_fingerprint',lambda cfg:'synthetic-failure')
    counter=[0]
    def metric(*args):
        counter[0]+=1
        return (30. if counter[0]<=5 else 29.),.9
    monkeypatch.setattr(prepare,'tensor_metrics',metric)
    with pytest.raises(RuntimeError,match='formal training NOT started'):prepare.run(cfg,device='cpu')
    assert not (tmp_path/'migration/prepared.ckpt').exists()
    assert not json.loads((tmp_path/'migration/report.json').read_text())['passed']
