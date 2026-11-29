"""Synthetic CPU checks; never real-image fitting/training or benchmark inference."""
import copy
import csv
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import pytest
import torch
from experiments.bottleneck_afem.model import AdaIR as AFEMSource
from experiments.structure_frequency_chain.model import AdaIR, ARMS, PREFIX
from experiments.structure_frequency_chain.operators import AxialStructureAttention, LocalSpectralRefine
from experiments.structure_frequency_chain.runtime import source_digest, hparams, preparation_fingerprint
from utils.evaluation_progress import protocol_digest, file_digest

KW=dict(dim=8,num_blocks=[3,2,2,1],num_refinement_blocks=1,heads=[1,2,4,8])


@pytest.fixture(autouse=True)
def deterministic():
    old=torch.get_num_threads();torch.set_num_threads(2);torch.manual_seed(19)
    yield
    torch.set_num_threads(old)


def source():
    net=AFEMSource(configuration='bottleneck_afem_rfem_afem',**KW).eval()
    with torch.no_grad():
        for i in (1,2,3):getattr(net,f'fre{i}').para1.fill_(.5)
    return net


@pytest.mark.parametrize('arm',ARMS)
def test_pure_replacements_keep_skips_all_other_weights_and_native_markers(arm):
    old=source();state=copy.deepcopy(old.state_dict())
    net=AdaIR(configuration=PREFIX+arm,source_state=state,**KW).eval()
    for key,value in state.items():
        if not net.is_replacement_parameter(key):assert torch.equal(net.state_dict()[key],value),key
    assert not any('skip_selectors' in n for n in net.state_dict())
    assert not any('previous' in n or 'teacher' in n for n in net.state_dict())
    if arm in ('encoder','joint'):
        assert isinstance(net.encoder_level1[-1].attn,AxialStructureAttention)
        assert isinstance(net.encoder_level2[-1].attn,AxialStructureAttention)
        assert not isinstance(net.encoder_level2[0].attn,AxialStructureAttention)
    if arm in ('frequency','joint'):
        assert isinstance(net.fre2.frequency_refine,LocalSpectralRefine)
        assert isinstance(net.fre3.frequency_refine,LocalSpectralRefine)
        assert not hasattr(net.fre2.frequency_refine,'SpatialGate')
    x=torch.rand(1,3,32,48);actual=net(x)
    other=AdaIR(configuration=PREFIX+arm,**KW);other.load_state_dict(net.state_dict())
    torch.testing.assert_close(other(x),actual,atol=0,rtol=0)
    wrong=copy.deepcopy(net.state_dict());wrong['_structure_frequency_arm'].fill_(99)
    with pytest.raises(RuntimeError):other.load_state_dict(wrong)
    assert all(torch.equal(old.state_dict()[k],v) for k,v in state.items())


def test_all_new_gradients_local_condition_audits_and_four_disjoint_optimizer_groups():
    from experiments.structure_frequency_chain.train import optimizer_groups
    net=AdaIR(source_state=source().state_dict(),**KW)
    with torch.no_grad():
        for i in (2,3):net.get_submodule(f'fre{i}.frequency_refine.spectral_gain')[-1].weight.normal_(std=.1)
    x=torch.rand(1,3,32,48)
    out=net(x);out.square().mean().backward()
    for n,p in net.named_parameters():
        if net.is_replacement_parameter(n):assert p.grad is not None and torch.isfinite(p.grad).all(),n
        elif not net.is_permanently_frozen_parameter(n):assert p.requires_grad,n
    net.eval()
    with torch.inference_mode():
        native=net(x)
        for mode in ('no_axial_context','no_spectral','mean_affine','shuffle_affine'):
            net.set_chain_audit(mode)
            changed=net(x)
            assert (changed-native).square().mean()>0,mode
        net.set_chain_audit('native')
        torch.testing.assert_close(net(x),native,atol=0,rtol=0)
    cfg=dict(backbone_lr=5e-6,lr=1e-5,new_module_lr=5e-5,replacement_lr=5e-5)
    groups=optimizer_groups(net,cfg)
    assert {g['name'] for g in groups}=={'main_backbone','frequency_shared','existing_adapters','replacements'}
    ids=[id(p) for g in groups for p in g['params']]
    assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in net.parameters() if p.requires_grad}


def test_positive_gain_phase_and_mixed_precision_shapes():
    unit=LocalSpectralRefine(8)
    with torch.no_grad():unit.spectral_gain[-1].weight.normal_(std=.1)
    z=torch.randn(1,8,9,13)
    spectrum=torch.fft.rfft2(z,norm='ortho')
    gain=torch.exp(.5*unit.spectral_gain(torch.log1p(spectrum.abs())).tanh())
    torch.testing.assert_close(torch.angle(spectrum*gain),torch.angle(spectrum),atol=2e-7,rtol=2e-6)
    reconstructed=z+unit.frequency_correction(z)
    torch.testing.assert_close(torch.fft.rfft2(reconstructed,norm='ortho'),spectrum*gain,atol=1e-6,rtol=1e-5)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        out=unit(z,z*.3,z*.7)
    out.float().square().mean().backward()
    assert torch.isfinite(out).all()
    net=AdaIR(source_state=source().state_dict(),**KW)
    with torch.autocast('cpu',dtype=torch.bfloat16):result=net(torch.rand(1,3,32,48))
    result.float().square().mean().backward();assert torch.isfinite(result).all()


def test_shared_fitted_modules_identical_across_arms_not_old_parallel_branches():
    old=source();joint=AdaIR(source_state=old.state_dict(),**KW)
    with torch.no_grad():
        for n,p in joint.named_parameters():
            if joint.is_replacement_parameter(n):p.add_(.03)
    shared=joint.state_dict()
    for arm in ('encoder','frequency'):
        net=AdaIR(configuration=PREFIX+arm,source_state=old.state_dict(),**KW)
        net.load_joint_replacements(shared)
        for n,p in net.state_dict().items():
            if net.is_replacement_parameter(n):assert torch.equal(p,shared[n]),n
            elif n in old.state_dict():assert torch.equal(p,old.state_dict()[n]),n


def test_cli_default_a_b_ab_no_baseline_and_read_only_dry_run(monkeypatch):
    from experiments.structure_frequency_chain.run import parser,configurations,main
    from experiments.structure_frequency_chain.runtime import check
    args=parser().parse_args(['--tag','synthetic-structure-frequency-dry'])
    jobs=configurations(args)
    assert [r['arm'] for r in jobs]==list(ARMS)
    assert len({preparation_fingerprint(c) for c in jobs})==1
    for cfg in jobs:
        assert cfg['source_afem_epoch']==26 and cfg['source_epoch']==91
        assert cfg['epochs']==20 and cfg['samples_per_epoch']==3072 and cfg['batch_size']==2 and cfg['patch_size']==192
        assert cfg['no_baseline_training'] and cfg['prepare_max_steps']==1024
        check(cfg)
    monkeypatch.setattr(sys,'argv',['run','--tag','synthetic-structure-frequency-dry','--dry-run'])
    main();assert not Path(jobs[0]['report_directory']).exists()


def fixture_config(tmp_path,arm='joint'):
    ref=tmp_path/'source.ckpt';torch.save(source().state_dict(),ref)
    cfg=dict(version=1,arm=arm,model_variant='cart_ablation_'+PREFIX+arm,seed=19,
        source_checkpoint=str(ref),source_checkpoint_sha256=file_digest(ref),source_afem_epoch=26,
        source_epoch=91,source_sha256=source_digest(),training_data_sha256='synthetic',official_checkpoint=str(ref),
        official_sha256=file_digest(ref),epochs=6,samples_per_epoch=4,batch_size=2,patch_size=32,
        accumulate_grad_batches=1,prepare_max_steps=1,prepare_check_every=1,prepare_per_task=1,prepare_lr=1e-4,
        init_tolerance=.15,report_directory=str(tmp_path/arm),preparation_directory=str(tmp_path/'preparation'),
        lr=1e-5,backbone_lr=5e-6,new_module_lr=5e-5,replacement_lr=5e-5,
        audit_per_task=1,full_validation_every=2)
    cfg['study_fingerprint']=protocol_digest(cfg)
    return cfg


@pytest.mark.parametrize('passed',[False,True])
def test_bounded_preparation_gate_and_identical_shared_exports(tmp_path,monkeypatch,passed):
    from experiments.structure_frequency_chain import prepare
    from experiments.structure_frequency_chain.runtime import check_prepared
    class Sampler:
        def set_epoch(self,epoch):pass
        def __iter__(self):return iter(range(5))
    class Data:
        sample_ids=[dict(de_type=t,clean_id=str(t)) for t in (1,3,4,5,6)]
        sampler=Sampler()
        def __getitem__(self,i):
            x=torch.rand(3,32,32,generator=torch.Generator().manual_seed(i))
            return (str(i),self.sample_ids[i]['de_type']),x,x*.8
    cfg=fixture_config(tmp_path)
    monkeypatch.setattr(prepare,'AFEMSource',lambda configuration:AFEMSource(configuration=configuration,**KW))
    monkeypatch.setattr(prepare,'AdaIR',lambda configuration,source_state=None:AdaIR(configuration=configuration,source_state=source_state,**KW))
    monkeypatch.setattr(prepare,'FiveTaskDataset',lambda args:Data())
    calls=[]
    def metric(*args):
        calls.append(1)
        return (30. if passed or len(calls)>5 else 40.),.9
    monkeypatch.setattr(prepare,'tensor_metrics',metric)
    if passed:
        path=prepare.run(cfg,'cpu');assert path.exists() and check_prepared(cfg)
        report=json.loads((tmp_path/'preparation/report.json').read_text());assert report['updates_executed']==0
        joint=torch.load(tmp_path/'preparation/joint.ckpt',weights_only=False)['state_dict']
        for arm in ('encoder','frequency'):
            payload=torch.load(tmp_path/f'preparation/{arm}.ckpt',weights_only=False)['state_dict']
            net=AdaIR(configuration=PREFIX+arm,**KW)
            for n in net.state_dict():
                if net.is_replacement_parameter(n):assert torch.equal(payload['net.'+n],joint['net.'+n])
    else:
        with pytest.raises(RuntimeError,match='formal training NOT started'):prepare.run(cfg,'cpu')
        report=json.loads((tmp_path/'preparation/report.json').read_text())
        assert not report['passed'] and report['updates_executed']==1 and not check_prepared(cfg)
        assert not (tmp_path/'preparation/joint.ckpt').exists()
        rolling=torch.load(tmp_path/'preparation/fit-last.pt',weights_only=False)
        assert rolling['optimizer']['state']


def test_native_evaluation_pngs_resume_and_factory_restored(tmp_path,monkeypatch):
    from experiments.structure_frequency_chain import evaluate
    import evaluate_experiment as shared
    cfg=fixture_config(tmp_path)
    checkpoint=tmp_path/'native.ckpt';model=AdaIR(**KW)
    torch.save(dict(state_dict={'net.'+k:v for k,v in model.state_dict().items()},hyper_parameters=hparams(cfg),
        epoch=0,global_step=2,successful_updates=2,validated_epoch=1),checkpoint)
    monkeypatch.setattr(evaluate,'AdaIR',lambda configuration:AdaIR(configuration=configuration,**KW))
    root=tmp_path/'data'
    for folder in ('denoise/bsd68','derain/Rain100L/input','derain/Rain100L/target','enhance/lol/input',
                   'enhance/lol/target','dehaze/input','dehaze/target','deblur/gopro/input','deblur/gopro/target'):
        path=root/folder;path.mkdir(parents=True)
        Image.fromarray(np.random.default_rng(5).integers(0,256,(32,32,3),dtype=np.uint8)).save(path/'1.png')
    old=shared.build_model;old_registry=dict(shared.MODEL_MODULES)
    monkeypatch.setattr(sys,'argv',['evaluate','--ckpt',str(checkpoint),'--cpu','--data-root',str(root),
        '--output-root',str(tmp_path/'output'),'--denoise-sigmas','25','--save-images','--resume-evaluation'])
    evaluate.main();evaluate.main()
    assert shared.build_model is old and shared.MODEL_MODULES==old_registry
    folder=tmp_path/'output/cart_ablation_structure_frequency_joint/native'
    rows=list(csv.DictReader((folder/'per_image_metrics.csv').open()))
    assert len(rows)==5 and all(Path(r['restored']).exists() for r in rows)


def test_cpu_checkpoint_midrun_native_resume_and_full_initialization_gate(tmp_path,monkeypatch):
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader,SequentialSampler,Dataset
    from experiments.structure_frequency_chain import train
    from experiments.structure_frequency_chain.runtime import native_checkpoint
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
    from train_experiment import make_latest_checkpoint
    cfg=fixture_config(tmp_path);Path(cfg['report_directory']).mkdir()
    class Data(Dataset):
        sample_ids=[dict(de_type=t) for t in (1,3,4,5,6)]
        def __len__(self):return 5
        def __getitem__(self,i):
            x=torch.rand(3,32,32,generator=torch.Generator().manual_seed(i))
            return (str(i),self.sample_ids[i]['de_type']),x,x*.8
    class Sampler(SequentialSampler):
        def set_epoch(self,epoch):pass
        def __iter__(self):return iter(range(4))
        def __len__(self):return 4
    monkeypatch.setattr(train,'AdaIR',lambda configuration:AdaIR(configuration=configuration,**KW))
    monkeypatch.setattr(train,'AFEMSource',lambda configuration:AFEMSource(configuration=configuration,**KW))
    monkeypatch.setattr(train,'Official',lambda configuration:AFEMSource(configuration='bottleneck_afem_rfem_afem',**KW))
    def full(*args):
        delta={t:0. for t in ('denoise_25','derain','dehaze','deblur','enhance')}
        return dict(score=0.,delta_vs_source=delta)
    monkeypatch.setattr(train,'full_validation',full)
    dataset=Data();training=DataLoader(dataset,batch_size=2,sampler=Sampler(dataset));validation=DataLoader(dataset,batch_size=1)
    seen=[]
    class Inspect(pl.Callback):
        def on_train_epoch_start(self,trainer,module):
            if trainer.current_epoch==1:
                payload=torch.load(tmp_path/'last.ckpt',weights_only=False)
                assert payload['epoch']==0 and payload['global_step']==2
                assert payload['optimizer_states'][0]['state'];seen.append(True)
    def callbacks(resume=False):
        best=train.FullImageBest(dirpath=tmp_path,filename='best-balanced-{epoch:03d}-{val_score:.4f}',
            monitor='val_score',mode='max',save_top_k=1,save_on_train_epoch_end=False,auto_insert_metric_name=False)
        return ([BalancedCheckpointResume(best)] if resume else [])+[best,make_latest_checkpoint(tmp_path),Inspect()]
    module=train.Experiment(cfg)
    trainer=pl.Trainer(accelerator='cpu',max_epochs=5,logger=False,callbacks=callbacks(),
        enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=-1)
    trainer.fit(module,training,validation)
    saved,epoch=native_checkpoint(tmp_path/'last.ckpt',cfg)
    assert seen and epoch==5 and len(saved['optimizer_states'][0]['param_groups'])==4
    modes={r['mode'] for r in json.loads((Path(cfg['report_directory'])/'interventions-005.json').read_text())['records']}
    assert modes=={'no_axial_context','no_spectral','mean_affine','shuffle_affine'}
    resumed=train.Experiment(cfg)
    trainer=pl.Trainer(accelerator='cpu',max_epochs=6,logger=False,callbacks=callbacks(True),
        enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=0)
    trainer.fit(resumed,training,validation,ckpt_path=tmp_path/'last.ckpt')
    saved,epoch=native_checkpoint(tmp_path/'last.ckpt',cfg)
    assert epoch==6 and saved['successful_updates']==12 and len(list(tmp_path.glob('best-balanced-*.ckpt')))==1
    # A passed small preparation gate cannot bypass a failed full-image gate.
    monkeypatch.setattr(train,'full_validation',lambda *a:dict(score=-1.,delta_vs_source={'dehaze':-1.}))
    fresh=train.Experiment(cfg)
    trainer=pl.Trainer(accelerator='cpu',max_epochs=1,logger=False,enable_checkpointing=False,
        enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=-1)
    with pytest.raises(RuntimeError,match='Full-image initialization gate failed'):trainer.fit(fresh,training,validation)
    assert fresh.successful_updates==0


def test_independent_b_export_preserves_encoder_and_rejects_failed_metrics(tmp_path,monkeypatch):
    from experiments import select_structure_frequency_transfer as transfer
    from experiments.structure_frequency_chain.runtime import check_prepared
    cfg=fixture_config(tmp_path)
    joint=AdaIR(source_state=source().state_dict(),**KW)
    with torch.no_grad():
        for n,p in joint.named_parameters():
            if joint.is_replacement_parameter(n):p.add_(.01)
    fingerprint=preparation_fingerprint(cfg)
    saved=dict(preparation_fingerprint=fingerprint,step=1,selected_step=0,
        state_dict=joint.state_dict(),best_state=joint.state_dict(),best={})
    report=dict(preparation_fingerprint=fingerprint,updates_executed=1,selected_step=0,passed=False)
    metrics=dict(passed=True,task_delta_psnr={t:-.01 for t in ('denoise_25','derain','dehaze','deblur','enhance')})
    last=dict(step=1,arms={'frequency':metrics})
    step,state,row=transfer.select(cfg,saved,report,'last',last)
    monkeypatch.setattr(transfer.runtime,'ROOT',tmp_path)
    selected=transfer.configuration(cfg,'single-b')
    monkeypatch.setattr(transfer,'AdaIR',lambda configuration,source_state:AdaIR(configuration=configuration,source_state=source_state,**KW))
    provenance={'source':'synthetic'}
    transfer.export(cfg,selected,saved,step,state,row,provenance)
    assert check_prepared(selected)
    path=Path(selected['preparation_directory'])/'frequency.ckpt'
    payload=torch.load(path,weights_only=False)
    net=AdaIR(configuration=PREFIX+'frequency',**KW)
    native={k.removeprefix('net.'):v for k,v in payload['state_dict'].items()}
    net.load_state_dict(native)
    original=torch.load(cfg['source_checkpoint'],weights_only=False)
    for k,v in original.items():
        if not net.is_replacement_parameter(k):assert torch.equal(native[k],v),k
    approved=json.loads((path.parent/'report.json').read_text())
    assert approved['passed_arms']==['frequency'] and not approved['unselected_arms_approved']
    assert not (path.parent/'encoder.ckpt').exists() and not (path.parent/'joint.ckpt').exists()
    transfer.export(cfg,selected,saved,step,state,row,provenance)
    broken=copy.deepcopy(last);broken['arms']['frequency']['task_delta_psnr']['dehaze']=-1.
    with pytest.raises(RuntimeError,match='OWN unchanged'):transfer.select(cfg,saved,report,'last',broken)
