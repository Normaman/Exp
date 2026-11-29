import json
from pathlib import Path
import pytest
import torch
from experiments.stage_adaptir_joint import runtime
from experiments.stage_adaptir_joint.model import AdaIR,PREFIX,VERSION
from experiments.stage_adaptir_joint.run import parser,training_command
from experiments.stage_adaptir_joint.train import optimizer_groups
from experiments.stage_adaptir.model import AdaIR as Architecture,PREFIX as ARCH_PREFIX
from utils.evaluation_progress import file_digest

KW=dict(dim=8,num_blocks=[3,2,2,1],num_refinement_blocks=1,heads=[1,2,4,8])


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(57);torch.set_num_threads(2)


def fixture_fit(tmp_path,monkeypatch):
    net=Architecture(configuration=ARCH_PREFIX+'dynamic',**KW)
    state={k:v.detach().clone() for k,v in net.state_dict().items()}
    last={k:v.clone() for k,v in state.items()}
    last['fre1.restore.kernel_generator.bias'].add_(.2)
    best=dict(records=[dict(task=t,source_psnr=30.,current_psnr=28.,delta=-2.)
                       for t in ('denoise_25','derain','dehaze','deblur','enhance')],
              task_delta_psnr={t:-2. for t in ('denoise_25','derain','dehaze','deblur','enhance')},
              worst_task_delta=-2.,passed=False)
    root=tmp_path/'fit';root.mkdir()
    cfg_path=root/'configuration.json';cfg_path.write_text(json.dumps(dict(arm='spectral')))
    report=root/'report.json'
    report.write_text(json.dumps(dict(migration_fingerprint='synthetic',passed=False,
                                     fitting_updates_executed=256,after_fit=best)))
    record=root/'fit-0128.json';record.write_text(json.dumps(dict(step=128,loss=.1,**best)))
    path=root/'fit-last.pt'
    torch.save(dict(migration_fingerprint='synthetic',step=256,best=best,best_state=state,
                    state_dict=last,optimizer={'should_not_load':True}),path)
    monkeypatch.setattr(runtime,'validate_fit_configuration',lambda cfg:None)
    monkeypatch.setattr(runtime,'migration_fingerprint',lambda cfg:'synthetic')
    return path,cfg_path,state,last


def test_select_best_not_last_and_acceptance_does_not_rewrite_failed_gate(tmp_path,monkeypatch):
    path,cfg_path,state,last=fixture_fit(tmp_path,monkeypatch)
    report_hash=file_digest(path.parent/'report.json')
    old,meta,selected=runtime.inspect_fit(path,cfg_path)
    assert meta['fit_selected_step']==128 and meta['fit_last_step']==256
    assert meta['fit_gate_passed'] is False
    cfg=dict(**meta,study_fingerprint='synthetic',report_directory=str(tmp_path/'new'))
    net=AdaIR(configuration=PREFIX+'spectral',**KW)
    runtime.load_initialization(net,cfg)
    for k,v in state.items():
        if k!='_stage_adaptir_arm':torch.testing.assert_close(net.state_dict()[k],v,atol=0,rtol=0)
    assert not torch.equal(net.fre1.restore.kernel_generator.bias,last['fre1.restore.kernel_generator.bias'])
    assert file_digest(path.parent/'report.json')==report_hash
    init=json.loads((tmp_path/'new/initialization.json').read_text())
    assert init['accepted_failed_fit'] and not init['optimizer_state_loaded']
    assert not init['teacher_fitting_executed'] and all(p.requires_grad for p in net.parameters())
    with pytest.raises(RuntimeError,match='native joint'):runtime.native_checkpoint(path,cfg)


def test_mismatched_fit_and_missing_selected_record_are_rejected(tmp_path,monkeypatch):
    path,cfg_path,_,_=fixture_fit(tmp_path,monkeypatch)
    monkeypatch.setattr(runtime,'migration_fingerprint',lambda cfg:'different')
    with pytest.raises(RuntimeError,match='do not match'):runtime.inspect_fit(path,cfg_path)
    monkeypatch.setattr(runtime,'migration_fingerprint',lambda cfg:'synthetic')
    (path.parent/'fit-0128.json').unlink()
    with pytest.raises(RuntimeError,match='identify'):runtime.inspect_fit(path,cfg_path)


def test_groups_use_low_rate_for_pretrained_adapters_and_high_for_replacements():
    net=AdaIR(configuration=PREFIX+'spectral',**KW)
    cfg=dict(lr=2e-5,backbone_lr=2e-5,new_module_lr=1e-4)
    groups=optimizer_groups(net,cfg)
    membership={id(p):g['name'] for g in groups for p in g['params']}
    ids=[id(p) for g in groups for p in g['params']]
    assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in net.parameters()}
    assert membership[id(net.decoder_level1[2].attn.mixture_logits)]=='main_backbone'
    assert membership[id(net.fre1.guide.band_cutoff[-1].weight)]=='frequency_shared'
    assert membership[id(net.fre1.restore.kernel_generator.weight)]=='new_modules'
    for name,p in net.named_parameters():
        if name.startswith('encoder_level2.') and '.attn.filter.' in name:
            assert membership[id(p)]=='main_backbone'


def test_defaults_only_spectral_no_fit_phase_and_constant_after_warmup():
    args=parser().parse_args([])
    assert args.arms==['spectral'] and args.epochs==40 and args.warmup_epochs==1
    assert args.backbone_lr==2e-5 and args.lr==2e-5 and args.new_module_lr==1e-4
    assert not hasattr(args,'prepare_max_steps')
    cfg=dict(warmup_updates=384,warmup_start_factor=.1)
    assert runtime.warmup_factor(0,cfg)==.1
    assert runtime.warmup_factor(192,cfg)==pytest.approx(.55)
    assert runtime.warmup_factor(384,cfg)==1.
    assert runtime.warmup_factor(38400,cfg)==1.
    assert training_command('/tmp/a','/tmp/b')[-2:]==['--resume','/tmp/b']


def test_tiny_native_optimizer_scheduler_resume_and_full_test_commands(tmp_path,monkeypatch):
    import lightning.pytorch as pl
    from torch.utils.data import Dataset,DataLoader,SequentialSampler
    from experiments.stage_adaptir_joint import train,run
    import experiments.adaptive_kernel.train as shared
    from experiments.star_encoder_transfer.model import AdaIR as Source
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
    original=Source(configuration='star_encoder_transfer_l2_joint',**KW).eval()
    ref=tmp_path/'source.ckpt';torch.save(original.state_dict(),ref)
    monkeypatch.setattr(train,'AdaIR',lambda configuration:AdaIR(configuration=configuration,**KW))
    monkeypatch.setattr(shared,'Official',lambda configuration:Source(configuration='star_encoder_transfer_l2_joint',**KW))
    def full(*args):
        metrics={t:dict(psnr=30.,ssim=.9,count=1) for t in ('denoise_25','derain','dehaze','deblur','enhance')}
        return dict(score=1.,metrics=dict(current=metrics),delta_vs_source={t:-1. for t in metrics})
    monkeypatch.setattr(shared,'full_validation',full)
    cfg=dict(arm='spectral',model_variant='cart_ablation_'+PREFIX+'spectral',epochs=6,gradient_clip=1.,
        lr=2e-5,backbone_lr=2e-5,new_module_lr=1e-4,warmup_updates=12,warmup_start_factor=.1,
        source_epoch=0,fit_selected_step=128,fit_gate_passed=False,report_directory=str(tmp_path),
        audit_per_task=1,full_validation_every=2,official_checkpoint=str(ref),
        samples_per_epoch=4,batch_size=2,accumulate_grad_batches=1,run_name='toy')
    data=Data();training=DataLoader(data,batch_size=2,sampler=Sampler(data));validation=DataLoader(data,batch_size=1)
    def callbacks(resume=False):
        best=train.FullImageBest(dirpath=tmp_path,filename='best-balanced-{epoch:03d}-{val_score:.4f}',
            monitor='val_score',mode='max',save_top_k=1,save_on_train_epoch_end=False,auto_insert_metric_name=False)
        return ([BalancedCheckpointResume(best)] if resume else [])+[best,make_latest_checkpoint(tmp_path)]
    module=train.Experiment(cfg)
    trainer=pl.Trainer(accelerator='cpu',max_epochs=5,logger=False,callbacks=callbacks(),
        enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=-1)
    trainer.fit(module,training,validation)
    cp,epoch=runtime.native_checkpoint(tmp_path/'last.ckpt',cfg)
    assert epoch==5 and cp['successful_updates']==10 and cp['lr_schedulers'][0]['last_epoch']==10
    assert cp['optimizer_states'][0]['state']
    rates={g['name']:g['lr'] for g in cp['optimizer_states'][0]['param_groups']}
    assert rates['main_backbone']==pytest.approx(2e-5*.85)
    assert not json.loads((tmp_path/'validation-005.json').read_text())['fit_gate_passed']
    resumed=train.Experiment(cfg)
    trainer=pl.Trainer(accelerator='cpu',max_epochs=6,logger=False,callbacks=callbacks(True),
        enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=0)
    trainer.fit(resumed,training,validation,ckpt_path=tmp_path/'last.ckpt')
    cp,epoch=runtime.native_checkpoint(tmp_path/'last.ckpt',cfg)
    assert epoch==6 and cp['successful_updates']==12 and cp['lr_schedulers'][0]['last_epoch']==12
    rates={g['name']:g['lr'] for g in cp['optimizer_states'][0]['param_groups']}
    assert rates==runtime.peak_rates(cfg)
    corrupt=dict(cp);corrupt['successful_updates']=11
    torch.save(corrupt,tmp_path/'partial.ckpt')
    with pytest.raises(RuntimeError,match='complete'):runtime.native_checkpoint(tmp_path/'partial.ckpt',cfg)
    # Use the real native last plus best created by the CPU loop to verify
    # evaluation command selection without running any benchmark inference.
    monkeypatch.setattr(run,'ROOT',tmp_path.parent)
    # Redirect only the checkpoint folder lookup while preserving actual paths.
    monkeypatch.setattr(run,'native_checkpoint',lambda path,c:(cp,6))
    folder=tmp_path.parent/'experiment_checkpoints/toy';folder.mkdir(parents=True,exist_ok=True)
    (folder/'last.ckpt').touch();(folder/'best-balanced-001-1.0.ckpt').touch()
    args=parser().parse_args([])
    commands=run.evaluation_commands(args,cfg)
    assert len(commands)==2
    for command in commands:
        assert command[3]=='experiments.stage_adaptir_joint.evaluate'
        assert command[command.index('--max-images')+1]=='0'
        assert command[command.index('--denoise-sigmas')+1]=='25'
        assert '--save-images' in command and '--resume-evaluation' in command
