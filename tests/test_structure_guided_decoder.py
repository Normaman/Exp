import json
import pytest
import torch
from net.model_original import Attention,TransformerBlock
from experiments.sparse_attention.operators import SparseChannelAttention
from experiments.star_encoder_transfer.model import AdaIR as Source
from experiments.structure_guided_decoder.model import AdaIR,PREFIX
from experiments.structure_guided_decoder.operators import ConditionedAttention,ConditionedBlock,structure_descriptor
from experiments.structure_guided_decoder.train import optimizer_groups
from experiments.structure_guided_decoder.run import parser,training_command
from experiments.structure_guided_decoder.runtime import native_checkpoint

KW = dict(dim=8,num_blocks=[3,2,2,1],num_refinement_blocks=1,heads=[1,2,4,8])


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(7);torch.set_num_threads(2)


def source():
    model=Source(configuration='star_encoder_transfer_l2_joint',**KW).eval()
    with torch.no_grad():
        for i in (1,2,3):
            getattr(model,f'fre{i}').para1.fill_(.5)
            getattr(model,f'fre{i}').para2.fill_(.25)
    return model


@pytest.mark.parametrize('sparse',[False,True])
def test_split_source_preserves_trained_dense_and_sparse_attention(sparse):
    old=(SparseChannelAttention if sparse else Attention)(16,2,False).eval()
    if sparse:old.set_sparse_progress(1.)
    new=ConditionedAttention(old).eval();x=torch.randn(2,16,8,8)
    torch.testing.assert_close(new(x,x),old(x),atol=2e-6,rtol=2e-5)
    other=torch.randn_like(x)
    assert (new(x,other)-new(x,x)).abs().max()>1e-4


def test_zero_innovation_preserves_block_but_has_gradient():
    old=TransformerBlock(16,2,2.66,False,'WithBias')
    new=ConditionedBlock(old);x=torch.randn(1,16,8,8,requires_grad=True)
    output,state=new(x,torch.randn_like(x))
    torch.testing.assert_close(output,old(x),atol=2e-6,rtol=2e-5)
    output.square().mean().backward()
    assert new.state_update.out.weight.grad.abs().sum()>0
    assert new.attn.core.qkv.weight.grad.abs().sum()>0


@pytest.mark.parametrize('arm',['frequency','decoder','joint'])
def test_arms_shape_blind_forward_and_native_roundtrip(arm):
    old=source();unchanged={k:v.clone() for k,v in old.state_dict().items()}
    model=AdaIR(configuration=PREFIX+arm,source_state=old.state_dict(),**KW).eval()
    x=torch.rand(1,3,32,32)
    with torch.no_grad():prediction,states=model(x,return_states=True)
    assert prediction.shape==x.shape and torch.isfinite(prediction).all()
    assert len(states)==(3 if arm=='frequency' else 4)
    assert model.parameter_summary()['replaced_fre']==(0 if arm=='decoder' else 3)
    assert model.parameter_summary()['replaced_decoder_blocks']==(0 if arm=='frequency' else 7)
    for key in ('encoder_level1','encoder_level2','encoder_level3','latent','refinement'):
        for name,value in getattr(old,key).state_dict().items():
            torch.testing.assert_close(getattr(model,key).state_dict()[name],value,rtol=0,atol=0)
    for key in unchanged:torch.testing.assert_close(old.state_dict()[key],unchanged[key],rtol=0,atol=0)
    native=AdaIR(configuration=PREFIX+arm,**KW).eval();native.load_state_dict(model.state_dict())
    with torch.no_grad():torch.testing.assert_close(native(x),prediction,rtol=0,atol=0)
    with pytest.raises(RuntimeError,match='source_state'):native.load_state_dict(old.state_dict(),strict=False)
    if arm=='decoder':
        with torch.no_grad():torch.testing.assert_close(prediction,old(x),atol=5e-6,rtol=5e-5)
    else:
        for i in (1,2,3):
            fre=getattr(model,f'fre{i}')
            assert not hasattr(fre,'frequency_refine') and not hasattr(fre,'channel_cross_agg')
            torch.testing.assert_close(fre.band_cutoff[2].weight,getattr(old,f'fre{i}').band_cutoff[2].weight)


def test_matching_loss_backward_and_parameter_partition():
    model=AdaIR(configuration=PREFIX+'joint',source_state=source().state_dict(),**KW).train()
    x=torch.rand(1,3,32,32);target=torch.rand_like(x,requires_grad=True)
    prediction,states=model(x,return_states=True)
    auxiliary=model.matching_loss(states,target)
    loss=(prediction-target.detach()).abs().mean()+.01*auxiliary
    loss.backward()
    assert target.grad is None and torch.isfinite(loss)
    assert model.fre3.aggregation.payload.weight.grad.abs().sum()>0
    assert model.decoder_level1[1].state_update.out.weight.grad.abs().sum()>0
    assert model.state_heads['decoder1'].weight.grad.abs().sum()>0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    cfg=dict(lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5)
    groups=optimizer_groups(model,cfg)
    ids=[id(p) for g in groups for p in g['params']]
    assert len(ids)==len(set(ids))
    assert set(ids)=={id(p) for p in model.parameters() if p.requires_grad}
    assert {g['name']:g['lr'] for g in groups}==dict(main_backbone=2e-6,frequency_shared=5e-6,new_modules=5e-5)


def test_matching_state_controls_predictions_after_learning():
    model=AdaIR(configuration=PREFIX+'joint',source_state=source().state_dict(),**KW).eval()
    with torch.no_grad():
        for name,p in model.named_parameters():
            if '.state_update.out.weight' in name:p.normal_(0,.05)
        image=torch.rand(1,3,32,32);native=model(image)
        model.set_structure_audit_mode('structure_off');off=model(image)
        assert (native-off).abs().max()>1e-5
        model.set_structure_audit_mode('native')
        torch.testing.assert_close(model(image),native,rtol=0,atol=0)


def test_descriptor_is_finite_bounded_detached_and_flat_safe():
    target=torch.ones(1,3,32,32,requires_grad=True)
    value=structure_descriptor(target,(4,4))
    assert value.shape==(1,2,4,4) and not value.requires_grad
    assert value.abs().max()==0
    noisy=structure_descriptor(torch.rand_like(target),(16,16))
    assert torch.isfinite(noisy).all() and noisy.abs().max()<=1


def test_no_original_training_arm_or_silent_resume_initialization():
    args=parser().parse_args([])
    assert args.arms==['joint'] and args.epochs==40
    assert args.structure_weight==.01
    assert 'control' not in next(a for a in parser()._actions if a.dest=='arms').choices
    command=training_command('/tmp/test-config.json','/tmp/last.ckpt')
    assert command[-2:]==['--resume','/tmp/last.ckpt']
    assert '--init-backbone' not in command


def test_native_resume_rejects_incomplete_updates(tmp_path):
    cfg=dict(samples_per_epoch=3072,batch_size=2,accumulate_grad_batches=4)
    cp=dict(hyper_parameters=dict(structure_decoder_version=1,study_configuration=cfg),epoch=0,
            global_step=384,successful_updates=383)
    path=tmp_path/'last.ckpt';torch.save(cp,path)
    with pytest.raises(RuntimeError,match='complete finite-update'):native_checkpoint(path,cfg)
    cp['successful_updates']=384;torch.save(cp,path)
    assert native_checkpoint(path,cfg)[1]==1


def test_tiny_lightning_best_last_and_exact_native_resume(tmp_path,monkeypatch):
    """Synthetic CPU integration only: no project images/source updates."""
    import lightning.pytorch as pl
    from torch.utils.data import Dataset,DataLoader,SequentialSampler
    from experiments.structure_guided_decoder import train
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
    from train_experiment import make_latest_checkpoint
    tasks=(1,3,4,5,6)
    class Data(Dataset):
        sample_ids=[dict(de_type=t) for t in tasks]
        def __len__(self):return 5
        def __getitem__(self,index):
            image=torch.full((3,32,32),.1+.1*index)
            return (str(index),tasks[index]),image,image*.9
    class Sampler(SequentialSampler):
        def set_epoch(self,epoch):self.epoch=epoch
        def __iter__(self):return iter(range(4))
        def __len__(self):return 4
    reference=source();path=tmp_path/'reference.ckpt';torch.save(reference.state_dict(),path)
    monkeypatch.setattr(train,'AdaIR',lambda configuration:AdaIR(configuration=configuration,**KW))
    monkeypatch.setattr(train,'Official',lambda configuration:Source(configuration='star_encoder_transfer_l2_joint',**KW))
    def full(net,official,cfg):
        metrics={name:dict(psnr=30.,ssim=.9,count=1) for name in
                 ('denoise_25','derain','dehaze','deblur','enhance')}
        return dict(score=1.,metrics=dict(current=metrics),delta_vs_source={k:0. for k in metrics})
    monkeypatch.setattr(train,'full_validation',full)
    cfg=dict(arm='joint',model_variant='cart_ablation_'+PREFIX+'joint',epochs=3,
        lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,source_epoch=0,structure_weight=.01,
        structure_warmup_updates=2,report_directory=str(tmp_path),audit_per_task=0,
        full_validation_every=2,official_checkpoint=str(path),samples_per_epoch=4,
        batch_size=2,accumulate_grad_batches=1)
    data=Data();training=DataLoader(data,batch_size=2,sampler=Sampler(data))
    validation=DataLoader(data,batch_size=1)
    def callbacks(resume=False):
        best=train.FullImageBest(dirpath=tmp_path,filename='best-balanced-{epoch:03d}-{val_score:.4f}',
            monitor='val_score',mode='max',save_top_k=1,save_on_train_epoch_end=False,auto_insert_metric_name=False)
        return ([BalancedCheckpointResume(best)] if resume else [])+[best,make_latest_checkpoint(tmp_path)]
    module=train.Experiment(cfg)
    trainer=pl.Trainer(accelerator='cpu',max_epochs=2,logger=False,callbacks=callbacks(),
        enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=-1)
    trainer.fit(module,training,validation)
    checkpoint,epoch=native_checkpoint(tmp_path/'last.ckpt',cfg)
    assert epoch==2 and checkpoint['validated_epoch']==2
    assert len(list(tmp_path.glob('best-balanced-*.ckpt')))==1
    assert checkpoint['successful_updates']==4
    resumed=train.Experiment(cfg)
    trainer=pl.Trainer(accelerator='cpu',max_epochs=3,logger=False,callbacks=callbacks(True),
        enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=0)
    trainer.fit(resumed,training,validation,ckpt_path=tmp_path/'last.ckpt')
    checkpoint,epoch=native_checkpoint(tmp_path/'last.ckpt',cfg)
    assert epoch==3 and checkpoint['validated_epoch']==3 and checkpoint['successful_updates']==6


def test_bounded_migration_uses_only_new_fre_and_preserves_source(tmp_path,monkeypatch):
    from experiments.structure_guided_decoder import prepare
    from utils.evaluation_progress import file_digest
    old=source();source_path=tmp_path/'source.ckpt';torch.save(old.state_dict(),source_path)
    digest=file_digest(source_path)
    cfg=dict(arm='joint',seed=20261013,source_checkpoint=str(source_path),source_checkpoint_sha256=digest,
        report_directory=str(tmp_path/'study'),study_fingerprint='synthetic-unit-test',prepare_per_task=1,
        init_tolerance=.15,prepare_max_steps=1,prepare_check_every=1,prepare_lr=1e-4,source_epoch=0)
    class Data:
        sample_ids=[dict(de_type=t) for t in (1,3,4,5,6)]
        def __init__(self,args):self.sampler=self
        def set_epoch(self,epoch):pass
        def __iter__(self):return iter((i%5,i,0) for i in range(3072))
        def __getitem__(self,key):
            index=key[0] if isinstance(key,tuple) else key
            image=torch.full((3,32,32),.2+.1*index)
            return (str(index),self.sample_ids[index]['de_type']),image,image*.8
    monkeypatch.setattr(prepare,'Source',lambda configuration:Source(configuration=configuration,**KW))
    monkeypatch.setattr(prepare,'AdaIR',lambda configuration,source_state:AdaIR(configuration=configuration,source_state=source_state,**KW))
    monkeypatch.setattr(prepare,'data_args',lambda cfg,split:None)
    monkeypatch.setattr(prepare,'FiveTaskDataset',Data)
    monkeypatch.setattr(prepare,'select_indices',lambda *args:list(range(5)))
    # Control the gate, not the method result: first teacher=30; initial
    # student=29; post-one-step audit=29.9. This tests orchestration only.
    counter=[0]
    def metric(*args):
        index=counter[0];counter[0]+=1
        return (30. if index<5 else 29. if index<10 else 29.9),.9
    monkeypatch.setattr(prepare,'tensor_metrics',metric)
    path=prepare.run(cfg,device='cpu')
    saved=torch.load(path,map_location='cpu',weights_only=False)['state_dict']
    report=json.loads((tmp_path/'study/preparation/report.json').read_text())
    assert report['passed'] and report['fitting_updates_executed']==1
    assert file_digest(source_path)==digest
    for name,value in old.encoder_level2.state_dict().items():
        torch.testing.assert_close(saved['net.encoder_level2.'+name],value,rtol=0,atol=0)
    torch.testing.assert_close(saved['net.decoder_level1.1.attn.core.qkv.weight'],old.decoder_level1[1].attn.qkv.weight,rtol=0,atol=0)
    assert prepare.run(cfg,device='cpu')==path  # No repeated fitting after approval.
