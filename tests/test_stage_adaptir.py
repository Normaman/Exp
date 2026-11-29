import json
import pytest
import torch
from torch.nn import functional as F
from experiments.stage_adaptir.operators import ConditionedKernel,LocalAttention
from experiments.stage_adaptir.model import AdaIR,PREFIX,ARMS,STAGES
from experiments.stage_adaptir.runtime import native_checkpoint
from experiments.stage_adaptir.run import parser,training_command
from experiments.adaptive_kernel.train import optimizer_groups
from experiments.star_encoder_transfer.model import AdaIR as Source
from experiments.adaptive_kernel.operators import apply_local_kernels

KW=dict(dim=8,num_blocks=[3,2,2,1],num_refinement_blocks=1,heads=[1,2,4,8])


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(41);torch.set_num_threads(2)


def source():
    net=Source(configuration='star_encoder_transfer_l2_joint',**KW).eval()
    with torch.no_grad():
        for i in (1,2,3):
            getattr(net,f'fre{i}').para1.fill_(.5)
            getattr(net,f'fre{i}').para2.fill_(.25)
    return net


@pytest.mark.parametrize('arm',ARMS)
def test_kernel_identity_and_first_step_gradients(arm):
    net=ConditionedKernel(8,arm)
    x=torch.randn(2,8,7,9);guide=torch.randn_like(x)
    torch.testing.assert_close(net(x,x,guide),x,atol=0,rtol=0)
    net(x,x,guide).square().mean().backward()
    for head in (net.kernel_generator,net.gain_generator):
        assert head.weight.grad.abs().sum()>0 and torch.isfinite(head.weight.grad).all()
    assert not any(isinstance(m,torch.nn.LayerNorm) for m in net.condition.modules())


def test_signed_linear_gains_and_full_kernel_equivalence():
    net=ConditionedKernel(8,'spectral')
    with torch.no_grad():
        net.kernel_generator.weight.normal_(0,.03)
        net.gain_generator.weight.normal_(0,.1)
        net.gain_generator.bias.copy_(torch.tensor([-2.,3.]))
    x=torch.randn(2,8,7,9);guide=torch.randn_like(x)
    condition=net.condition(torch.cat((x,guide),1))
    residual=net.kernel_generator(condition).permute(0,2,3,1).reshape(2,7,9,7,7)
    gains=1+net.gain_generator(condition).permute(0,2,3,1)
    assert gains.min()<0 and gains.max()>2
    response=torch.einsum('bhwn,nij->bhwij',gains,net.group_masks)
    kernels=torch.fft.irfft2(torch.fft.rfft2(net.identity_kernel+residual,norm='ortho')*
                             response,s=(7,7),norm='ortho')
    expected=apply_local_kernels(x,kernels)
    torch.testing.assert_close(net(x,x,guide),expected,atol=5e-6,rtol=3e-5)
    torch.testing.assert_close(net.group_masks.sum(0),torch.ones(7,4),atol=0,rtol=0)


def test_shared_preparation_exact_arm_parity_and_nontrivial_interventions():
    original=source()
    dynamic=AdaIR(configuration=PREFIX+'dynamic',source_state=original.state_dict(),**KW).eval()
    spectral=AdaIR(configuration=PREFIX+'spectral',**KW).eval()
    with torch.no_grad():
        for module in dynamic.modules():
            if isinstance(module,ConditionedKernel):module.kernel_generator.weight.normal_(0,.02)
    spectral.load_migration(dynamic.state_dict())
    x=torch.rand(1,3,32,32)
    with torch.no_grad():torch.testing.assert_close(dynamic(x),spectral(x),atol=0,rtol=0)
    with torch.no_grad():
        for module in spectral.modules():
            if isinstance(module,ConditionedKernel):module.gain_generator.weight.normal_(0,.05)
        native=spectral(x)
        for mode in ('flat_groups','shuffle_condition','zero_condition','kernel_identity'):
            spectral.set_kernel_mode(mode)
            assert (native-spectral(x)).abs().max()>1e-7
        spectral.set_kernel_mode('native')
        torch.testing.assert_close(spectral(x),native,atol=0,rtol=0)
        dynamic.set_kernel_mode('native');expected=dynamic(x)
        dynamic.set_kernel_mode('flat_groups')
        torch.testing.assert_close(dynamic(x),expected,atol=0,rtol=0)
    invalid={k:v.clone() for k,v in dynamic.state_dict().items()}
    key=next(k for k in invalid if '.gain_generator.weight' in k)
    invalid[key].fill_(.1)
    with pytest.raises(RuntimeError,match='neutral'):dynamic.load_migration(invalid)


def test_all_fre_and_decoder_mixers_replaced_but_pretrained_survivors_preserved():
    original=source();state={k:v.clone() for k,v in original.state_dict().items()}
    net=AdaIR(configuration=PREFIX+'spectral',source_state=state,**KW).eval()
    for name,value in state.items():
        torch.testing.assert_close(original.state_dict()[name],value,atol=0,rtol=0)
        if name.startswith(('patch_embed.','encoder_level','latent.','refinement.','output.')):
            torch.testing.assert_close(net.state_dict()[name],value,atol=0,rtol=0)
    for i in (1,2,3):
        fre=getattr(net,f'fre{i}');old=getattr(original,f'fre{i}')
        assert not hasattr(fre.guide,'frequency_refine') and not hasattr(fre.guide,'channel_cross_agg')
        for prefix in ('band_cutoff','conv1','channel_cross_l','channel_cross_h'):
            for k,v in getattr(old,prefix).state_dict().items():
                torch.testing.assert_close(getattr(fre.guide,prefix).state_dict()[k],v,atol=0,rtol=0)
    replaced=0
    for stage in STAGES:
        for i,block in enumerate(getattr(net,stage)):
            old=getattr(original,stage)[i]
            assert block.keep_tksa==(stage=='decoder_level1' and i==2)
            if not block.keep_tksa:
                assert isinstance(block.attn,LocalAttention);replaced+=1
            for k,v in old.ffn.state_dict().items():torch.testing.assert_close(block.ffn.state_dict()[k],v,atol=0,rtol=0)
    assert replaced==6 and net.parameter_summary()['replaced_fre']==3
    torch.testing.assert_close(net.decoder_level1[2].attn.qkv.weight,original.decoder_level1[2].attn.qkv.weight,atol=0,rtol=0)
    with torch.no_grad():
        x=torch.rand(1,3,32,32);prediction,stages=net(x,return_stages=True)
        assert prediction.shape==x.shape and torch.isfinite(prediction).all()
        assert set(stages)=={'fre1','fre2','fre3',*STAGES}
        # Being identity-kernel initialized does NOT imply source function parity.
        assert (prediction-original(x)).abs().max()>1e-6
        restored=AdaIR(configuration=PREFIX+'spectral',**KW).eval()
        restored.load_state_dict(net.state_dict())
        torch.testing.assert_close(restored(x),prediction,atol=0,rtol=0)
    with pytest.raises(RuntimeError,match='Native'):restored.load_state_dict(state,strict=False)


def test_finite_backward_all_active_unfrozen_and_disjoint_optimizer_groups():
    net=AdaIR(configuration=PREFIX+'spectral',source_state=source().state_dict(),**KW).train()
    prediction=net(torch.rand(2,3,32,32))
    F.l1_loss(prediction,torch.rand_like(prediction)).backward()
    assert all(p.requires_grad for p in net.parameters())
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    for module in net.modules():
        if isinstance(module,ConditionedKernel):
            assert module.kernel_generator.weight.grad.abs().sum()>0
            assert module.gain_generator.weight.grad.abs().sum()>0
    groups=optimizer_groups(net,dict(lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5))
    ids=[id(p) for g in groups for p in g['params']]
    assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in net.parameters()}
    assert {g['name']:g['lr'] for g in groups}==dict(main_backbone=2e-6,frequency_shared=5e-6,new_modules=5e-5)


def test_partial_checkpoint_rejected_and_cli_contract(tmp_path):
    args=parser().parse_args([])
    assert args.arms==['spectral','dynamic'] and args.epochs==40 and args.prepare_max_steps==2048
    assert training_command('/tmp/a','/tmp/b')[-2:]==['--resume','/tmp/b']
    cfg=dict(epochs=40,samples_per_epoch=3072,batch_size=2,accumulate_grad_batches=4)
    cp=dict(hyper_parameters=dict(stage_adaptir_version=1,study_configuration=cfg),
            epoch=0,global_step=384,successful_updates=383,validated_epoch=1)
    path=tmp_path/'last.ckpt';torch.save(cp,path)
    with pytest.raises(RuntimeError,match='complete'):native_checkpoint(path,cfg)
    cp['successful_updates']=384;torch.save(cp,path)
    assert native_checkpoint(path,cfg)[1]==1


def test_default_topology_replaces_fifteen_not_one():
    from experiments.stage_adaptir.runtime import register
    from utils.model_factory import build_model
    register()
    net=build_model('cart_ablation_'+PREFIX+'spectral')
    summary=net.parameter_summary()
    assert summary['replaced_mdta']==15 and summary['replaced_fre']==3
    assert summary['retained_refinement_blocks']==4
    assert len(net.decoder_context)==3
    for context in net.decoder_context:assert context.rfem.depth==1


def test_evaluation_commands_are_full_five_task_best_and_last(tmp_path,monkeypatch):
    from experiments.stage_adaptir import run
    monkeypatch.setattr(run,'ROOT',tmp_path)
    cfg=dict(epochs=40,samples_per_epoch=3072,batch_size=2,accumulate_grad_batches=4,
             arm='spectral',run_name='synthetic',report_directory=str(tmp_path/'report/spectral'))
    folder=tmp_path/'experiment_checkpoints/synthetic';folder.mkdir(parents=True)
    cp=dict(hyper_parameters=dict(stage_adaptir_version=1,study_configuration=cfg),
            epoch=9,global_step=3840,successful_updates=3840,validated_epoch=10)
    torch.save(cp,folder/'best-balanced-009-0.1.ckpt')
    cp.update(epoch=15,global_step=6144,successful_updates=6144,validated_epoch=16)
    torch.save(cp,folder/'last.ckpt')
    args=parser().parse_args([])
    commands=run.evaluation_commands(args,cfg)
    assert len(commands)==2
    assert 'spectral-best-epoch010-full-test' in commands[0]
    assert 'spectral-last-epoch016-full-test' in commands[1]
    for command in commands:
        assert command[3]=='experiments.stage_adaptir.evaluate'
        assert command[command.index('--max-images')+1]=='0'
        assert command[command.index('--denoise-sigmas')+1]=='25'
        assert '--save-images' in command and '--resume-evaluation' in command
        start=command.index('--tasks')+1
        assert command[start:start+5]==['enhance','denoise','derain','dehaze','deblur']


def test_prepare_gate_failure_has_no_formal_training_and_preserves_source(tmp_path,monkeypatch):
    from experiments.stage_adaptir import prepare
    from utils.evaluation_progress import file_digest
    original=source();path=tmp_path/'source.ckpt';torch.save(original.state_dict(),path)
    digest=file_digest(path)
    cfg=dict(version=1,seed=41,source_checkpoint=str(path),source_checkpoint_sha256=digest,
        source_sha256='synthetic',training_data_sha256='synthetic',source_epoch=0,
        kernel_size=7,frequency_groups=2,row_chunk=16,rfem_depth_per_decoder_stage=1,
        patch_size=32,prepare_max_steps=0,prepare_check_every=128,prepare_per_task=1,
        prepare_lr=1e-4,prepare_feature_weight=.1,init_tolerance=.15,
        migration_directory=str(tmp_path/'migration'),samples_per_epoch=4,batch_size=2)
    class Data:
        def __init__(self,args):pass
        def __getitem__(self,index):
            x=torch.full((3,32,32),.2+.1*index)
            return (str(index),(1,3,4,5,6)[index]),x,x*.9
    monkeypatch.setattr(prepare,'Source',lambda configuration:Source(configuration=configuration,**KW))
    monkeypatch.setattr(prepare,'AdaIR',lambda configuration,source_state=None:AdaIR(
        configuration=configuration,source_state=source_state,**KW))
    monkeypatch.setattr(prepare,'data_args',lambda *args:None)
    monkeypatch.setattr(prepare,'FiveTaskDataset',Data)
    monkeypatch.setattr(prepare,'select_indices',lambda *args:list(range(5)))
    scores=iter([100.]*5+[0.]*10)
    monkeypatch.setattr(prepare,'tensor_metrics',lambda *args:(next(scores),.9))
    with pytest.raises(RuntimeError,match='formal training NOT started'):prepare.run(cfg,device='cpu')
    report=json.loads((tmp_path/'migration/report.json').read_text())
    assert not report['passed'] and report['fitting_updates_executed']==0
    assert not (tmp_path/'migration/prepared.ckpt').exists()
    assert file_digest(path)==digest


def test_tiny_lightning_native_resume_and_interventions(tmp_path,monkeypatch):
    import lightning.pytorch as pl
    from torch.utils.data import Dataset,DataLoader,SequentialSampler
    from experiments.stage_adaptir import train
    import experiments.adaptive_kernel.train as shared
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
    monkeypatch.setattr(shared,'Official',lambda configuration:Source(configuration='star_encoder_transfer_l2_joint',**KW))
    def full(*args):
        metrics={t:dict(psnr=30.,ssim=.9,count=1) for t in ('denoise_25','derain','dehaze','deblur','enhance')}
        return dict(score=1.,metrics=dict(current=metrics),delta_vs_source={t:0. for t in metrics})
    monkeypatch.setattr(shared,'full_validation',full)
    cfg=dict(arm='dynamic',model_variant='cart_ablation_'+PREFIX+'dynamic',epochs=6,gradient_clip=1.,
        lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,source_epoch=0,
        report_directory=str(tmp_path),audit_per_task=1,full_validation_every=2,official_checkpoint=str(ref),
        samples_per_epoch=4,batch_size=2,accumulate_grad_batches=1)
    data=Data();training=DataLoader(data,batch_size=2,sampler=Sampler(data));validation=DataLoader(data,batch_size=1)
    def callbacks(resume=False):
        best=train.FullImageBest(dirpath=tmp_path,filename='best-balanced-{epoch:03d}-{val_score:.4f}',
            monitor='val_score',mode='max',save_top_k=1,save_on_train_epoch_end=False,auto_insert_metric_name=False)
        return ([BalancedCheckpointResume(best)] if resume else [])+[best,make_latest_checkpoint(tmp_path)]
    module=train.Experiment(cfg)
    initial=AdaIR(configuration=PREFIX+'dynamic',source_state=original.state_dict(),**KW)
    module.net.load_migration(initial.state_dict())
    trainer=pl.Trainer(accelerator='cpu',max_epochs=5,logger=False,callbacks=callbacks(),
        enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=-1)
    trainer.fit(module,training,validation)
    cp,epoch=native_checkpoint(tmp_path/'last.ckpt',cfg)
    assert epoch==5 and cp['successful_updates']==10
    assert len(list(tmp_path.glob('best-balanced-*.ckpt')))==1
    modes={r['mode'] for r in json.loads((tmp_path/'interventions-005.json').read_text())['records']}
    assert modes=={'flat_groups','shuffle_condition','zero_condition','kernel_identity'}
    resumed=train.Experiment(cfg)
    trainer=pl.Trainer(accelerator='cpu',max_epochs=6,logger=False,callbacks=callbacks(True),
        enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=0)
    trainer.fit(resumed,training,validation,ckpt_path=tmp_path/'last.ckpt')
    cp,epoch=native_checkpoint(tmp_path/'last.ckpt',cfg)
    assert epoch==6 and cp['successful_updates']==12
