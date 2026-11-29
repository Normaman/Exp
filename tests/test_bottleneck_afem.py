import json
import pytest
import torch
from torch.nn import functional as F
from experiments.bottleneck_afem.operators import (haar_analysis,haar_synthesis,
    ReceptiveFieldExpansion,IdentityAdaptiveFrequency)
from experiments.adaptive_kernel.operators import apply_local_kernels
from experiments.bottleneck_afem.model import AdaIR,PREFIX,ARMS
from experiments.star_encoder_transfer.model import AdaIR as Source
from experiments.bottleneck_afem.train import optimizer_groups
from experiments.bottleneck_afem.run import parser,training_command
from experiments.bottleneck_afem.runtime import native_checkpoint

KW=dict(dim=8,num_blocks=[3,2,2,1],num_refinement_blocks=1,heads=[1,2,4,8])


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(31);torch.set_num_threads(2)


def source():
    net=Source(configuration='star_encoder_transfer_l2_joint',**KW).eval()
    with torch.no_grad():
        for i in (1,2,3):
            getattr(net,f'fre{i}').para1.fill_(.5)
            getattr(net,f'fre{i}').para2.fill_(.25)
    return net


@pytest.mark.parametrize('shape',[(2,3,24,24),(1,3,5,7),(1,3,1,1)])
def test_haar_roundtrip_and_rfem_identity(shape):
    rfem=ReceptiveFieldExpansion(shape[1]);x=torch.randn(shape)
    bands,size=haar_analysis(x,rfem.haar_filters)
    torch.testing.assert_close(haar_synthesis(bands,rfem.haar_filters,size),x,atol=5e-7,rtol=1e-6)
    torch.testing.assert_close(rfem(x),x,atol=0,rtol=0)


def test_rfem_wavelet_paths_receive_first_step_gradients_without_gamma():
    net=ReceptiveFieldExpansion(4);x=torch.randn(2,4,15,17,requires_grad=True)
    net(x).square().mean().backward()
    assert net.base.weight.grad.abs().sum()>0
    for level in net.levels:
        assert level.weight.grad.abs().sum()>0 and torch.isfinite(level.weight.grad).all()


def test_afem_exact_identity_but_both_generators_have_gradients():
    net=IdentityAdaptiveFrequency(4);x=torch.randn(2,4,11,13)
    assert net.correction_kernels(x).abs().max()==0
    torch.testing.assert_close(net(x),x,atol=0,rtol=0)
    net(x).square().mean().backward()
    for module in (net.kernel_generator,net.gain_generator):
        assert module.weight.grad.abs().sum()>0 and torch.isfinite(module.weight.grad).all()


def test_identity_centered_formula_equals_full_kernel_frequency_modulation():
    net=IdentityAdaptiveFrequency(4)
    with torch.no_grad():
        net.kernel_generator.weight.normal_(0,.03)
        net.gain_generator.weight.normal_(0,.1)
    x=torch.randn(2,4,9,11)
    condition=net.norm(x)
    raw=net.kernel_generator(condition).permute(0,2,3,1).reshape(2,9,11,7,7)+net.identity_kernel
    gains=2*net.gain_generator(condition).sigmoid().permute(0,2,3,1)
    response=torch.einsum('bhwn,nij->bhwij',gains,net.group_masks)
    full=torch.fft.irfft2(torch.fft.rfft2(raw,norm='ortho')*response,s=(7,7),norm='ortho')
    expected=apply_local_kernels(x,full)
    torch.testing.assert_close(net(x),expected,atol=3e-6,rtol=2e-5)


@pytest.mark.parametrize('arm',ARMS)
def test_full_source_parity_all_original_modules_retained_and_native_roundtrip(arm):
    original=source();unchanged={k:v.clone() for k,v in original.state_dict().items()}
    net=AdaIR(configuration=PREFIX+arm,source_state=unchanged,**KW).eval()
    assert len(net.latent)==len(original.latent)
    for name,value in unchanged.items():
        torch.testing.assert_close(net.state_dict()[name],value,atol=0,rtol=0)
        torch.testing.assert_close(original.state_dict()[name],value,atol=0,rtol=0)
    for i in (1,2,3):
        assert hasattr(getattr(net,f'fre{i}'),'fft') and hasattr(getattr(net,f'fre{i}'),'frequency_refine')
        assert not hasattr(getattr(net,f'fre{i}'),'operator')
    sequence=[]
    handles=[]
    for name in ('latent','bottleneck_enhancer','fre1'):
        # _stage executes latent children individually, so hook the final block.
        module=net.latent[-1] if name=='latent' else getattr(net,name)
        handles.append(module.register_forward_hook(lambda m,args,out,name=name:sequence.append(name)))
    x=torch.rand(1,3,32,32)
    with torch.no_grad():actual=net(x);expected=original(x)
    for handle in handles:handle.remove()
    assert sequence==['latent','bottleneck_enhancer','fre1']
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=1e-5)
    native=AdaIR(configuration=PREFIX+arm,**KW).eval();native.load_state_dict(net.state_dict())
    with torch.no_grad():torch.testing.assert_close(native(x),actual,atol=0,rtol=0)
    with pytest.raises(RuntimeError,match='Native'):native.load_state_dict(unchanged,strict=False)


def test_new_module_bypass_and_frequency_interventions_have_real_effect():
    original=source();net=AdaIR(configuration=PREFIX+'rfem_afem',source_state=original.state_dict(),**KW).eval()
    with torch.no_grad():
        net.bottleneck_enhancer.rfem.levels[0].weight.normal_(0,.01)
        net.bottleneck_enhancer.afem.gain_generator.weight.normal_(0,.5)
        x=torch.rand(1,3,32,32);native=net(x)
        for mode in ('bypass_all','bypass_rfem','bypass_afem','flat_groups','shuffle_gains'):
            net.set_bottleneck_audit_mode(mode)
            assert (native-net(x)).abs().max()>1e-6
        net.set_bottleneck_audit_mode('bypass_all')
        torch.testing.assert_close(net(x),original(x),atol=0,rtol=0)
        net.set_bottleneck_audit_mode('native')
        torch.testing.assert_close(net(x),native,atol=0,rtol=0)


def test_all_active_unfrozen_finite_backward_and_disjoint_optimizer_groups():
    net=AdaIR(configuration=PREFIX+'rfem_afem',source_state=source().state_dict(),**KW).train()
    x=torch.rand(2,3,32,32);target=torch.rand_like(x)
    F.l1_loss(net(x),target).backward()
    new=net.bottleneck_enhancer
    for layer in (new.rfem.base,*new.rfem.levels,new.afem.kernel_generator,new.afem.gain_generator):
        assert layer.weight.grad.abs().sum()>0
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    assert all(p.requires_grad for n,p in net.named_parameters() if not net.is_permanently_frozen_parameter(n))
    groups=optimizer_groups(net,dict(lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5))
    ids=[id(p) for g in groups for p in g['params']]
    assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in net.parameters() if p.requires_grad}
    assert {g['name']:g['lr'] for g in groups}==dict(main_backbone=2e-6,frequency_shared=5e-6,new_modules=5e-5)


def test_cli_and_partial_resume_guard(tmp_path):
    args=parser().parse_args([])
    assert args.arms==['rfem_afem','afem'] and args.epochs==40
    assert not hasattr(args,'prepare_max_steps')
    assert training_command('/tmp/cfg.json','/tmp/last.ckpt')[-2:]==['--resume','/tmp/last.ckpt']
    cfg=dict(samples_per_epoch=3072,batch_size=2,accumulate_grad_batches=4,epochs=40)
    cp=dict(hyper_parameters=dict(bottleneck_afem_version=1,study_configuration=cfg),
            epoch=0,global_step=384,successful_updates=383,validated_epoch=1)
    path=tmp_path/'last.ckpt';torch.save(cp,path)
    with pytest.raises(RuntimeError,match='complete'):native_checkpoint(path,cfg)
    cp['successful_updates']=384;torch.save(cp,path)
    assert native_checkpoint(path,cfg)[1]==1


def test_initialization_audit_never_fits_and_is_cached(tmp_path,monkeypatch):
    from experiments.bottleneck_afem import initialize
    from utils.evaluation_progress import file_digest
    original=source();source_path=tmp_path/'source.ckpt';torch.save(original.state_dict(),source_path)
    digest=file_digest(source_path)
    cfg=dict(seed=31,arm='rfem_afem',source_checkpoint=str(source_path),source_checkpoint_sha256=digest,
        report_directory=str(tmp_path/'run'),study_fingerprint='synthetic-initialization',
        init_audit_per_task=1,init_max_output_error=1e-5,init_task_tolerance=1e-4)
    class Data:
        def __init__(self,args):pass
        def __getitem__(self,index):
            x=torch.full((3,32,32),.2+.1*index)
            return (str(index),(1,3,4,5,6)[index]),x,x*.8
    monkeypatch.setattr(initialize,'Source',lambda configuration:Source(configuration=configuration,**KW))
    monkeypatch.setattr(initialize,'AdaIR',lambda configuration,source_state:AdaIR(
        configuration=configuration,source_state=source_state,**KW))
    monkeypatch.setattr(initialize,'data_args',lambda *args:None)
    monkeypatch.setattr(initialize,'FiveTaskDataset',Data)
    monkeypatch.setattr(initialize,'select_indices',lambda *args:list(range(5)))
    def forbidden(*args,**kwargs):raise AssertionError('Initialization must not optimize or fit')
    monkeypatch.setattr(torch.optim,'AdamW',forbidden)
    path=initialize.run(cfg,device='cpu')
    report=json.loads(path.read_text())
    assert report['passed'] and report['max_output_error']<1e-5
    assert report['parameters']['trainable']>0
    assert file_digest(source_path)==digest
    monkeypatch.setattr(initialize,'Source',forbidden)
    assert initialize.run(cfg,device='cpu')==path


def test_tiny_lightning_resume_and_five_epoch_interventions(tmp_path,monkeypatch):
    import lightning.pytorch as pl
    from torch.utils.data import Dataset,DataLoader,SequentialSampler
    from experiments.bottleneck_afem import train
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
    monkeypatch.setattr(train,'AdaIR',lambda configuration,source_state=None:AdaIR(
        configuration=configuration,source_state=source_state,**KW))
    monkeypatch.setattr(train,'Official',lambda configuration:Source(configuration='star_encoder_transfer_l2_joint',**KW))
    def full(*args):
        metrics={t:dict(psnr=30.,ssim=.9,count=1) for t in ('denoise_25','derain','dehaze','deblur','enhance')}
        return dict(score=1.,metrics=dict(current=metrics),delta_vs_source={t:0. for t in metrics})
    monkeypatch.setattr(train,'full_validation',full)
    cfg=dict(arm='rfem_afem',model_variant='cart_ablation_'+PREFIX+'rfem_afem',epochs=6,
        lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,source_epoch=0,
        report_directory=str(tmp_path),audit_per_task=1,full_validation_every=2,official_checkpoint=str(ref),
        samples_per_epoch=4,batch_size=2,accumulate_grad_batches=1)
    data=Data();training=DataLoader(data,batch_size=2,sampler=Sampler(data));validation=DataLoader(data,batch_size=1)
    def callbacks(resume=False):
        best=train.FullImageBest(dirpath=tmp_path,filename='best-balanced-{epoch:03d}-{val_score:.4f}',
            monitor='val_score',mode='max',save_top_k=1,save_on_train_epoch_end=False,auto_insert_metric_name=False)
        return ([BalancedCheckpointResume(best)] if resume else [])+[best,make_latest_checkpoint(tmp_path)]
    module=train.Experiment(cfg,source_state=original.state_dict())
    trainer=pl.Trainer(accelerator='cpu',max_epochs=5,logger=False,callbacks=callbacks(),
        enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=-1)
    trainer.fit(module,training,validation)
    cp,epoch=native_checkpoint(tmp_path/'last.ckpt',cfg)
    assert epoch==5 and cp['successful_updates']==10
    assert len(list(tmp_path.glob('best-balanced-*.ckpt')))==1
    modes={r['mode'] for r in json.loads((tmp_path/'interventions-005.json').read_text())['records']}
    assert modes=={'bypass_all','bypass_rfem','bypass_afem','flat_groups','shuffle_gains','module_statistics'}
    resumed=train.Experiment(cfg)
    trainer=pl.Trainer(accelerator='cpu',max_epochs=6,logger=False,callbacks=callbacks(True),
        enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=0)
    trainer.fit(resumed,training,validation,ckpt_path=tmp_path/'last.ckpt')
    cp,epoch=native_checkpoint(tmp_path/'last.ckpt',cfg)
    assert epoch==6 and cp['successful_updates']==12
