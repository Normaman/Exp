"""Synthetic CPU tests; NEVER launch real training or touch the user's GPU."""
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader,TensorDataset

from net.model_original import AdaIR as Original,FreModule,Attention
from experiments.conditional_aflb.model import AdaIR,ARMS,CONDITIONS,REPLACEMENT_ARMS,ORIGINAL_ARMS
from experiments.conditional_aflb.operators import NewRestorationBlock,LocalAggregation,WindowSpectralRecovery,AUDITS
from experiments.conditional_aflb.losses import reconstruction_loss

KW=dict(dim=8,num_blocks=[1,1,1,1],num_refinement_blocks=1,heads=[1,2,4,8])


@pytest.fixture(autouse=True)
def cpu_threads():
    before=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def make(arm='joint',**kwargs):
    torch.manual_seed(123)
    return AdaIR(arm=arm,max_width=8,**KW,**kwargs)


def test_exact_original_baseline_and_complete_replacement_all_three_scales():
    torch.manual_seed(123);original=Original(**KW).eval()
    original_state=copy.deepcopy(original.state_dict());image=torch.rand(1,3,32,48)
    with torch.inference_mode():
        expected=original(image)
        for arm in ARMS:
            net=make(arm).eval()
            torch.testing.assert_close(net(image),expected,atol=0,rtol=0)
            for name,value in net.state_dict().items():
                if not name.startswith(('fre1.','fre2.','fre3.','_conditional_')):
                    assert torch.equal(value,original_state[name]),name
            summary=net.parameter_summary()
            assert summary['original_aflb_instances']==(3 if arm in ORIGINAL_ARMS else 0)
            assert summary['replacement_instances']==(0 if arm in ORIGINAL_ARMS else 3)
            # Every original MDTA in the backbone survives unchanged.
            assert sum(isinstance(m,Attention) for m in net.modules())==sum(isinstance(m,Attention) for m in original.modules())
            if arm in REPLACEMENT_ARMS:
                assert all(not any(part in key for part in ('frequency_refine','channel_cross','rate_conv','para1','para2'))
                           for key in net.state_dict())
                for name,p in net.named_parameters():
                    if not name.startswith(('fre1.','fre2.','fre3.')):assert p.requires_grad


def test_common_new_initialization_and_condition_switches_do_not_change_other_tensor_values():
    source=make('joint').state_dict()
    for arm in REPLACEMENT_ARMS:
        net=make(arm)
        for name,tensor in net.state_dict().items():
            if not name.startswith('_conditional_'):assert torch.equal(tensor,source[name]),name
        a,b=CONDITIONS[arm]
        for name in ('fre1','fre2','fre3'):
            block=getattr(net,name)
            assert all(p.requires_grad==(a or b) for p in block.condition_encoder.parameters())
            assert all(p.requires_grad==a for p in block.spatial.condition_qk.parameters())
            assert all(p.requires_grad==b for p in block.spectral.condition_coefficients.parameters())
            assert block.spectral.response_bases.requires_grad==b


@pytest.mark.parametrize('shape',[(1,4,3,5),(2,4,9,13),(1,4,8,16)])
def test_signed_spectral_identity_padding_and_condition_gradients(shape):
    op=WindowSpectralRecovery(4)
    value=torch.randn(*shape,requires_grad=True)
    restored=op(value)
    torch.testing.assert_close(restored,value,atol=5e-7,rtol=2e-6)
    assert (restored<0).any()  # No ifft.abs() hidden loss of sign.
    condition=torch.randn_like(value,requires_grad=True)
    dynamic=op(value,condition)
    assert (dynamic-restored).square().mean()>0
    dynamic.square().mean().backward()
    assert condition.grad is not None and condition.grad.abs().sum()>0 and torch.isfinite(condition.grad).all()
    assert op.base_response.grad is not None and torch.isfinite(op.base_response.grad).all()


def test_local_attention_chunking_and_uniform_valid_boundary_neighbors():
    op=LocalAggregation(4,4,row_chunk=2)
    x=torch.randn(2,4,7,11,requires_grad=True);context=torch.randn(2,4,7,11)
    actual=op(x,context)
    op.row_chunk=32
    torch.testing.assert_close(op(x,context),actual,rtol=1e-6,atol=1e-6)
    # Uniform means average over valid image neighbors, not padded zeros.
    with torch.no_grad():
        op.qkv.weight.zero_();op.qkv.bias.zero_();op.qkv.bias[8:].fill_(1.)
    torch.testing.assert_close(op(x,uniform=True),torch.ones_like(x),atol=1e-6,rtol=1e-6)


def test_single_window_real_gain_does_not_invent_magnitude_only_features_or_phase():
    op=WindowSpectralRecovery(4)
    with torch.no_grad():op.base_response.normal_(std=.5)
    value=torch.randn(1,4,8,8)
    actual=op._grid(value,None,0)
    source_fft=torch.fft.rfft2(value,norm='ortho')
    output_fft=torch.fft.rfft2(actual,norm='ortho')
    ratio=(output_fft/source_fft)[source_fft.abs()>.1]
    assert float(ratio.imag.detach().abs().max())<2e-6
    assert float(ratio.real.detach().min())>.49 and float(ratio.real.detach().max())<1.51


@pytest.mark.parametrize('arm',REPLACEMENT_ARMS)
def test_nonzero_module_all_active_gradients_native_checkpoint_and_interventions(arm):
    net=make(arm)
    with torch.no_grad():
        for name in ('fre1','fre2','fre3'):getattr(net,name).residual_scale.fill_(.1)
    image=torch.rand(1,3,32,40)
    out=net(image);out.square().mean().backward()
    for name,p in net.named_parameters():
        if name.startswith(('fre1.','fre2.','fre3.')) and p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(),name
    saved=copy.deepcopy(net.state_dict());loaded=make(arm);loaded.load_state_dict(saved)
    net.eval();loaded.eval()
    with torch.inference_mode():
        expected=net(image);torch.testing.assert_close(loaded(image),expected,atol=0,rtol=0)
        for mode in AUDITS[1:]:
            net.set_intervention(mode);changed=net(image)
            assert changed.shape==image.shape and torch.isfinite(changed).all()
            if mode in ('bypass','uniform_spatial','identity_spectral') or arm!='unconditioned':
                assert (changed-expected).square().mean()>0,(arm,mode)
    with pytest.raises(RuntimeError,match='arm/version'):make('baseline').load_state_dict(saved)


def test_checkpointing_is_numerically_equal_and_bf16_has_finite_gradients():
    normal=make();recompute=make(activation_checkpoint=True)
    image=torch.rand(1,3,32,32)
    torch.testing.assert_close(normal(image),recompute(image),atol=0,rtol=0)
    with torch.autocast('cpu',dtype=torch.bfloat16):out=recompute(image)
    loss,_=reconstruction_loss(out,torch.rand_like(out),.1);loss.backward()
    for name in ('fre1','fre2','fre3'):
        grad=getattr(recompute,name).residual_scale.grad
        assert grad is not None and grad.abs().sum()>0 and torch.isfinite(grad).all()


def test_fft_real_imag_convention_exact_l1_and_phase_sensitivity():
    pred=torch.randn(2,3,128,128,requires_grad=True);target=torch.randn_like(pred)
    loss,parts=reconstruction_loss(pred,target,.1)
    official=.1*torch.view_as_real(torch.fft.fft2(pred-target)).abs().mean()
    torch.testing.assert_close(parts['weighted_fft'],official,atol=1e-5,rtol=1e-6)
    zero,_=reconstruction_loss(pred,target,0)
    torch.testing.assert_close(zero,(pred-target).abs().mean(),atol=0,rtol=0)
    _,shift=reconstruction_loss(target.roll(1,-1),target,.1)
    assert shift['weighted_fft']>0
    loss.backward();assert torch.isfinite(pred.grad).all()
    with pytest.raises(RuntimeError):reconstruction_loss(pred*float('nan'),target)


@pytest.fixture
def synthetic_train(tmp_path):
    # Generate synthetic arrays only, not user-image edits or real training.
    root=tmp_path/'Train';rng=np.random.default_rng(7)
    def image(relative):
        path=root/relative;path.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(rng.integers(0,256,(32,40,3),dtype=np.uint8)).save(path)
    for i in range(2):
        image(f'Denoise/{i}.png')
        image(f'Derain/rainy/rain-{i}.png');image(f'Derain/gt/norain-{i}.png')
        image(f'Dehaze/synthetic/part1/{i}_0.8_0.2.png');image(f'Dehaze/original/{i}.png')
        image(f'Deblur/blur/seq{i}_0001.png');image(f'Deblur/sharp/seq{i}_0001.png')
        image(f'Enhance/low/{i}.png');image(f'Enhance/gt/{i}.png')
    return root


def test_inventory_repeats_epoch_coverage_scene_splits_stateless_noise_and_pair_safety(synthetic_train):
    from experiments.conditional_aflb.data import inventory,split_records,RestorationDataset,EpochSampler,scene_key,family
    rows,summary=inventory(synthetic_train)
    assert len(rows)==14 and summary['unique_image_files']==18
    full=RestorationDataset(rows,patch=16,seed=3)
    assert len(full)==310
    sampler=EpochSampler(full,3);draws=list(sampler)
    assert len(draws)==len(set(i for i,_ in draws))==310
    assert {i for i,_ in draws}==set(range(310))
    train,val=split_records(rows,.5,5)
    assert len(train)==len(val)==7
    assert not {(family(r['task']),scene_key(r)) for r in train}&{(family(r['task']),scene_key(r)) for r in val}
    a=full[(0,2)];b=full[(0,2)];torch.testing.assert_close(a[1],b[1],atol=0,rtol=0)
    # Worker copies receive epoch in the sampler index, not a stale mutable property.
    assert any(not torch.equal(full[(i,2)][1],full[(i,3)][1]) for i in range(20))
    validation=RestorationDataset(val,16,3,False)
    torch.testing.assert_close(validation[0][1],validation[0][1],atol=0,rtol=0)
    (synthetic_train/'Derain/gt/norain-0.png').unlink()
    with pytest.raises(ValueError,match='Expected one target'):inventory(synthetic_train)


def test_dry_run_is_read_only_no_model_gpu_or_training(monkeypatch,synthetic_train,tmp_path,capsys):
    from experiments.conditional_aflb import run
    monkeypatch.setattr(run,'ensure_gpu_idle',lambda:pytest.fail('GPU access during dry-run'))
    monkeypatch.setattr(run,'__name__','not_main')
    import sys
    output=tmp_path/'outputs'
    monkeypatch.setattr(sys,'argv',['run','--train-root',str(synthetic_train),'--output-root',str(output),
        '--arms',*ARMS,'--dry-run'])
    run.main()
    assert not output.exists()
    assert 'virtual_epoch' in capsys.readouterr().out


def test_config_and_native_resume_reject_changed_budget_arm_and_incomplete_epoch(monkeypatch,synthetic_train,tmp_path):
    from experiments.conditional_aflb import run,runtime
    from experiments.conditional_aflb.data import inventory
    args=run.parser().parse_args(['--train-root',str(synthetic_train)])
    _,summary=inventory(synthetic_train)
    cfg=runtime.configuration(args,'joint',summary,'split',310)
    runtime.check_configuration(cfg)
    assert cfg['fft_weight']==0 and cfg['initialization'].startswith('SCRATCH')
    assert runtime.configuration(args,'joint_fft',summary,'split',310)['fft_weight']==.1
    changed=dict(cfg,epochs=20)
    with pytest.raises(RuntimeError):runtime.check_configuration(changed)
    payload=dict(hyper_parameters=dict(model_variant=cfg['model_variant'],study_configuration=cfg),
                 state_dict=make().state_dict(),completed_epochs=1,successful_updates=math.ceil(310/32))
    path=tmp_path/'native.ckpt';runtime.atomic_checkpoint(path,payload)
    assert runtime.native_checkpoint(path)[1]==cfg
    payload['successful_updates']-=1
    with pytest.raises(RuntimeError,match='complete'):runtime.validate_payload(payload)


def test_partial_accumulation_matches_effective_batch_and_schedule():
    from experiments.conditional_aflb.train import train_epoch,learning_rate
    # Five synthetic examples => one4-sample step and one1-sample step.
    class Toy(torch.nn.Module):
        def __init__(self):super().__init__();self.scale=torch.nn.Parameter(torch.tensor(.3))
        def forward(self,x):return x*self.scale
    x=torch.rand(5,3,8,8);y=torch.rand_like(x)
    loader=DataLoader(TensorDataset(torch.arange(5),x,y),batch_size=2)
    a,b=Toy(),Toy();oa=torch.optim.SGD(a.parameters(),lr=.02);ob=torch.optim.SGD(b.parameters(),lr=.02)
    cfg=dict(batch_size=2,accumulate=2,epochs=2,warmup_epochs=0,lr=.02,min_lr=0.,schedule='constant',
             precision='32-true',fft_weight=0.,fft_reference_size=128,clip_grad=0.)
    steps,_=train_epoch(a,loader,oa,cfg,torch.device('cpu'),0)
    for start in (0,4):
        ob.zero_grad();loss,_=reconstruction_loss(b(x[start:start+4]),y[start:start+4]);loss.backward();ob.step()
    assert steps==2
    torch.testing.assert_close(a.scale,b.scale,atol=1e-7,rtol=1e-6)
    cfg.update(schedule='cosine',epochs=3,warmup_epochs=1,min_lr=.001)
    assert learning_rate(cfg,0,2)<learning_rate(cfg,1,2)==.02
    assert learning_rate(cfg,5,2)==pytest.approx(.001)


def test_complete_epoch_optimizer_resume_and_best_last_on_synthetic_cpu_only(monkeypatch,synthetic_train,tmp_path):
    from experiments.conditional_aflb import run,runtime,train
    from experiments.conditional_aflb.data import inventory,split_records,RestorationDataset
    args=run.parser().parse_args(['--train-root',str(synthetic_train),'--epochs','2','--warmup-epochs','0',
        '--batch-size','2','--accumulate','2','--num-workers','0','--precision','32-true',
        '--device','cpu','--max-train-samples','5','--patch-size','16','--validation-fraction','.5'])
    rows,summary=inventory(synthetic_train);training,validation=split_records(rows,.5,args.seed)
    cfg=runtime.configuration(args,'joint',summary,'synthetic-split',5)
    def tiny(**kwargs):return AdaIR(arm=kwargs['arm'],max_width=8,**KW)
    monkeypatch.setattr(train,'AdaIR',tiny)
    # Deliberately interrupt before epoch2: the last COMPLETE epoch must remain.
    original_epoch=train.train_epoch
    def stop_after_first(net,loader,optimizer,cfg,device,completed_updates):
        if completed_updates:raise RuntimeError('synthetic interruption')
        return original_epoch(net,loader,optimizer,cfg,device,completed_updates)
    monkeypatch.setattr(train,'train_epoch',stop_after_first)
    directory=tmp_path/'interrupted'
    with pytest.raises(RuntimeError,match='synthetic interruption'):
        train.run(cfg,training,validation,directory,torch.device('cpu'))
    first,_=runtime.native_checkpoint(directory/'last.ckpt')
    assert first['completed_epochs']==1 and first['successful_updates']==2
    assert first['optimizer']['state'] and (directory/'best.ckpt').exists()
    monkeypatch.setattr(train,'train_epoch',original_epoch)
    train.run(cfg,training,validation,directory,torch.device('cpu'),resume=True)
    completed,_=runtime.native_checkpoint(directory/'last.ckpt')
    assert completed['completed_epochs']==2 and completed['successful_updates']==4
    assert (directory/'training_complete.json').exists()
    # Uninterrupted run must end with the same parameters, not merely finish.
    continuous=tmp_path/'continuous'
    train.run(cfg,training,validation,continuous,torch.device('cpu'))
    reference,_=runtime.native_checkpoint(continuous/'last.ckpt')
    for key,tensor in completed['state_dict'].items():
        torch.testing.assert_close(tensor,reference['state_dict'][key],rtol=0,atol=0)
    with pytest.raises(RuntimeError,match='--resume'):
        train.run(cfg,training,validation,continuous,torch.device('cpu'))


def test_evaluator_restores_shared_registry_and_defaults_to_sigma25(monkeypatch):
    import sys
    from experiments.conditional_aflb import evaluate
    shared=evaluate.shared
    original=shared.build_model,shared.load_checkpoint,shared.evaluation_protocol
    previous=dict(shared.MODEL_MODULES)
    def fake_main():
        assert sys.argv[-2:]==['--denoise-sigmas','25']
        assert 'conditional_aflb_joint' in shared.MODEL_MODULES
        raise RuntimeError('synthetic failure')
    monkeypatch.setattr(shared,'main',fake_main);monkeypatch.setattr(sys,'argv',['evaluate','--ckpt','fake'])
    with pytest.raises(RuntimeError,match='synthetic'):evaluate.main()
    assert (shared.build_model,shared.load_checkpoint,shared.evaluation_protocol)==original
    assert dict(shared.MODEL_MODULES)==previous


def test_end_to_end_native_cpu_evaluation_writes_five_task_metrics_pngs_and_resumes(monkeypatch,synthetic_train,tmp_path):
    import sys
    from experiments.conditional_aflb import evaluate,run,runtime
    from experiments.conditional_aflb.data import inventory
    root=tmp_path/'test';rng=np.random.default_rng(101)
    for directory,name in [('denoise/bsd68','clean.png'),('enhance/lol/input','1.png'),
        ('enhance/lol/target','1.png'),('derain/Rain100L/input','1.png'),
        ('derain/Rain100L/target','1.png'),('dehaze/input','1_0.8_0.2.png'),
        ('dehaze/target','1.png'),('deblur/gopro/input','1.png'),('deblur/gopro/target','1.png')]:
        path=root/directory/name;path.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8)).save(path)
    args=run.parser().parse_args(['--train-root',str(synthetic_train),'--max-width','8'])
    _,summary=inventory(synthetic_train)
    cfg=runtime.configuration(args,'joint',summary,'synthetic-split',1)
    calls=[]
    class Tiny(AdaIR):
        def __init__(self,**kwargs):super().__init__(**kwargs,**KW)
        def forward(self,*args,**kwargs):
            calls.append(1);return super().forward(*args,**kwargs)
    checkpoint=tmp_path/'test.ckpt'
    runtime.atomic_checkpoint(checkpoint,dict(hyper_parameters=dict(model_variant=cfg['model_variant'],study_configuration=cfg),
        state_dict=make().state_dict(),completed_epochs=1,successful_updates=1))
    monkeypatch.setattr(evaluate,'AdaIR',Tiny)
    output=tmp_path/'evaluations'
    argv=['evaluate','--ckpt',str(checkpoint),'--data-root',str(root),'--output-root',str(output),
          '--result-name','synthetic','--cpu','--save-images','--resume-evaluation']
    monkeypatch.setattr(sys,'argv',argv)
    evaluate.main()
    directory=output/'conditional_aflb_joint'/'synthetic'
    assert len(calls)==5 and len(list((directory/'restored_images').rglob('*.png')))==5
    assert (directory/'summary_metrics.csv').exists()
    assert json.loads((directory/'evaluation_complete.json').read_text())['num_images']==5
    evaluate.main()
    assert len(calls)==5  # Resume must not rerun already verified model forwards.


def test_mask_control_changes_only_empty_mask_not_backbone_parameters_or_nonempty_behavior():
    from experiments.conditional_aflb.mask_control import NonemptyMaskFreModule
    ordinary=make('baseline');control=make('mask_control')
    for key,value in ordinary.state_dict().items():
        if not key.startswith('_conditional_'):assert torch.equal(value,control.state_dict()[key]),key
    assert control.parameter_summary()['original_aflb_instances']==3
    for size in (16,32,64):
        op=FreModule(16,4,False)
        altered=NonemptyMaskFreModule.from_original(op)
        image=torch.rand(1,3,size,size)
        _,old_low=op.fft(image);_,new_low=altered.fft(image)
        assert old_low.abs().max()==0 and new_low.square().mean()>0
        assert int(altered.low_mask(altered.conv1(image)).sum())==4
    # At256, a zero-logit cutoff gives original half-size1: control must agree.
    op=FreModule(16,4,False)
    with torch.no_grad():
        for p in op.rate_conv.parameters():p.zero_()
    altered=NonemptyMaskFreModule.from_original(op);image=torch.rand(1,3,256,256)
    for old,new in zip(op.fft(image),altered.fft(image)):
        torch.testing.assert_close(old,new,rtol=0,atol=0)


def test_baseline_cpu_audit_is_measurement_not_restoration_claim():
    from experiments.conditional_aflb.audit_baseline import audit
    report=audit()
    assert [r['feature_size'][0] for r in report['measurements']]==[16,32,64]
    assert all(r['original_low_rms']==0 and r['control_low_rms']>0 for r in report['measurements'])
    assert report['official_provenance']['commit']=='ccb8b98e49614e07badd0641e5163fa7635c2f02'
    assert 'NOT demonstrated' in report['conclusion']


def test_execution_boundary_is_not_fingerprinted_as_a_new_training_recipe(synthetic_train):
    from experiments.conditional_aflb import run,runtime
    from experiments.conditional_aflb.data import inventory
    args=run.parser().parse_args(['--train-root',str(synthetic_train),'--until-epoch','20'])
    run.validate_args(args);_,summary=inventory(synthetic_train)
    first=runtime.configuration(args,'joint',summary,'split',310)
    args.until_epoch=40
    assert runtime.configuration(args,'joint',summary,'split',310)==first
    args.until_epoch=151
    with pytest.raises(ValueError,match='boundary'):run.validate_args(args)


def test_segmented_training_keeps_total_scheduler_horizon_and_exact_optimizer_resume(monkeypatch,synthetic_train,tmp_path):
    from experiments.conditional_aflb import run,runtime,train
    from experiments.conditional_aflb.data import inventory,split_records
    args=run.parser().parse_args(['--train-root',str(synthetic_train),'--epochs','3','--warmup-epochs','0',
        '--batch-size','2','--accumulate','2','--num-workers','0','--precision','32-true',
        '--device','cpu','--max-train-samples','5','--patch-size','16','--validation-fraction','.5'])
    rows,summary=inventory(synthetic_train);training,validation=split_records(rows,.5,args.seed)
    cfg=runtime.configuration(args,'joint',summary,'split',5)
    monkeypatch.setattr(train,'AdaIR',lambda **kwargs:AdaIR(arm=kwargs['arm'],max_width=8,**KW))
    directory=tmp_path/'segments'
    train.run(cfg,training,validation,directory,torch.device('cpu'),until_epoch=1)
    assert (directory/'segment_complete.json').exists() and not (directory/'training_complete.json').exists()
    first,saved=runtime.native_checkpoint(directory/'last.ckpt')
    assert first['completed_epochs']==1 and saved['epochs']==3
    train.run(cfg,training,validation,directory,torch.device('cpu'),resume=True,until_epoch=2)
    train.run(cfg,training,validation,directory,torch.device('cpu'),resume=True)
    final,_=runtime.native_checkpoint(directory/'last.ckpt')
    continuous=tmp_path/'continuous'
    train.run(cfg,training,validation,continuous,torch.device('cpu'))
    reference,_=runtime.native_checkpoint(continuous/'last.ckpt')
    assert final['successful_updates']==6
    for key,value in final['state_dict'].items():torch.testing.assert_close(value,reference['state_dict'][key],rtol=0,atol=0)
    assert final['history'][-1]['lr']==pytest.approx(cfg['min_lr'])


def test_region_proxies_report_support_and_validation_audits_only_when_requested():
    from experiments.conditional_aflb.metrics import region_statistics
    from experiments.conditional_aflb.train import validate
    blank=torch.zeros(1,3,16,16)
    regions=region_statistics(blank,blank,blank,'derain')
    assert 'near_clean_structure_mse' not in regions and regions['flat_mse']['pixels']==256
    net=make()
    with torch.no_grad():
        for name in ('fre1','fre2','fre3'):getattr(net,name).residual_scale.fill_(.1)
    image=torch.rand(1,3,32,32);target=torch.rand_like(image)
    # A list of one synthetic batch; no real validation data or GPU.
    result=validate(net,[(['derain'],image,target)],torch.device('cpu'),audit_per_task=1)
    assert len(result['condition_interventions'])==2
    assert 'derain' in result['regions']
    assert all(getattr(net,name).audit_mode=='native' for name in ('fre1','fre2','fre3'))


def test_report_compares_same_epoch_not_separately_selected_best_and_checks_recipe(tmp_path,synthetic_train):
    from experiments.conditional_aflb import run,runtime
    from experiments.conditional_aflb.data import inventory
    from experiments.conditional_aflb.report import comparison
    args=run.parser().parse_args(['--train-root',str(synthetic_train),'--validation-fraction','.05'])
    _,summary=inventory(synthetic_train)
    directory=tmp_path/'pair'
    for arm in ('unconditioned','joint'):
        cfg=runtime.configuration(args,arm,summary,'split',310)
        runtime.atomic_json(directory/arm/'configuration.json',cfg)
        history=[]
        for epoch in range(1,11 if arm=='unconditioned' else 10):
            psnr=30+epoch*.01+(arm=='joint')*.02
            history.append(dict(epoch=epoch,validation=dict(tasks=dict(derain=dict(psnr=psnr,ssim=.9,count=2)),
                macro_psnr=psnr,regions=dict(derain=dict(texture_mse=dict(mse=.001,images=2,pixels=500))),
                condition_interventions=[])))
        runtime.atomic_json(directory/arm/'history.json',history)
    result=comparison(directory)
    assert result['epoch']==9 and result['macro_delta']==pytest.approx(.02)
    assert result['windows']['recent5']['epochs']==[5,6,7,8,9]
    path=directory/'joint'/'configuration.json';cfg=json.loads(path.read_text());cfg['lr']*=2
    cfg['fingerprint']=runtime.digest({k:v for k,v in cfg.items() if k!='fingerprint'});runtime.atomic_json(path,cfg)
    with pytest.raises(ValueError,match='recipes differ'):comparison(directory)


def test_transfer_copies_only_backbone_and_common_fit_has_identical_B_E_function(tmp_path):
    from experiments.conditional_aflb.transfer import copy_backbone,zero_condition_heads,module_state,apply_modules,fit_batch
    teacher=Original(**KW).eval().requires_grad_(False)
    # A trained-like source must NOT be mistaken for zero residual scratch.
    with torch.no_grad():
        for name in ('fre1','fre2','fre3'):getattr(teacher,name).para1.fill_(.2)
    state=teacher.state_dict();b,e=make('unconditioned'),make('joint')
    copy_backbone(b,state);copy_backbone(e,state);zero_condition_heads(b)
    for name,p in b.named_parameters():p.requires_grad_(p.requires_grad and name.startswith(('fre1.','fre2.','fre3.')))
    optimizer=torch.optim.Adam([p for p in b.parameters() if p.requires_grad],lr=.01)
    image=torch.rand(1,3,32,32)
    before={k:v.clone() for k,v in b.state_dict().items() if not k.startswith(('fre1.','fre2.','fre3.'))}
    for _ in range(3):assert math.isfinite(fit_batch(b,teacher,image,optimizer))
    assert all(torch.equal(value,b.state_dict()[key]) for key,value in before.items())
    assert all(p.grad is None for p in teacher.parameters())
    assert any(getattr(b,name).residual_scale.abs().sum()>0 for name in ('fre1','fre2','fre3'))
    apply_modules(e,module_state(b));zero_condition_heads(e)
    b.eval();e.eval()
    torch.testing.assert_close(b(image),e(image),rtol=0,atol=0)
    # E's zero output heads must be able to learn, unlike disabled B paths.
    e(image).square().mean().backward()
    assert any(getattr(e,name).spatial.condition_qk.weight.grad.abs().sum()>0 for name in ('fre1','fre2','fre3'))
    assert any(getattr(e,name).spectral.condition_coefficients[-1].weight.grad.abs().sum()>0 for name in ('fre1','fre2','fre3'))
    with pytest.raises(RuntimeError,match='exact original'):copy_backbone(e,{'garbage':torch.tensor(0.)})


def test_transfer_dry_run_validates_source_without_loading_or_fitting(monkeypatch,synthetic_train,tmp_path,capsys):
    import sys
    from experiments.conditional_aflb import run,transfer
    source=tmp_path/'original.ckpt';torch.save(dict(state_dict=Original(**KW).state_dict()),source)
    monkeypatch.setattr(transfer,'initialize',lambda *a,**k:pytest.fail('dry-run fitted real data'))
    output=tmp_path/'dry'
    monkeypatch.setattr(sys,'argv',['run','--train-root',str(synthetic_train),'--init-backbone',str(source),
        '--validation-fraction','.5','--epochs','20','--warmup-epochs','0','--schedule','constant',
        '--backbone-lr','2e-6','--new-module-lr','2e-5','--output-root',str(output),'--dry-run'])
    run.main();assert not output.exists()
    assert 'TRANSFER V2:' in capsys.readouterr().out
    args=run.parser().parse_args(['--train-root',str(synthetic_train),'--init-backbone',str(source)])
    with pytest.raises(ValueError,match='holdout'):run.validate_args(args)


def test_shared_bounded_preparation_failure_cache_and_gate_on_synthetic_cpu(monkeypatch,synthetic_train,tmp_path):
    from experiments.conditional_aflb import run,runtime,transfer
    from experiments.conditional_aflb.data import inventory,split_records
    teacher=Original(**KW)
    source=tmp_path/'source.ckpt';torch.save(dict(state_dict={'net.'+k:v for k,v in teacher.state_dict().items()}),source)
    args=run.parser().parse_args(['--train-root',str(synthetic_train),'--init-backbone',str(source),
        '--validation-fraction','.5','--patch-size','16','--batch-size','2','--fit-steps','2','--fit-every','1',
        '--precision','32-true','--num-workers','0'])
    records,summary=inventory(synthetic_train);training,validation=split_records(records,.5,args.seed)
    cfg=runtime.configuration(args,'unconditioned',summary,'split',5)
    monkeypatch.setattr(transfer,'OriginalAdaIR',lambda:Original(**KW))
    monkeypatch.setattr(transfer,'AdaIR',lambda **kw:AdaIR(**dict(kw,max_width=8),**KW))
    original_measure=transfer.measure
    def bad(*a,**k):
        result=original_measure(*a,**k);result['worst_delta']=-1.;return result
    monkeypatch.setattr(transfer,'measure',bad)
    directory=tmp_path/'failed'
    with pytest.raises(RuntimeError,match='Formal training NOT started'):
        transfer.prepare(cfg,training,validation,directory,torch.device('cpu'),teacher.state_dict())
    assert not (directory/'prepared.ckpt').exists()
    report=json.loads((directory/'report.json').read_text());assert not report['passed']
    assert report['history'][-1]['step']==2
    # Restore the actual metric: identical scratch-like source needs no fitting.
    monkeypatch.setattr(transfer,'measure',original_measure)
    directory=tmp_path/'passed'
    modules=transfer.prepare(cfg,training,validation,directory,torch.device('cpu'),teacher.state_dict())
    assert (directory/'prepared.ckpt').exists()
    monkeypatch.setattr(transfer,'OriginalAdaIR',lambda:pytest.fail('cached preparation recomputed teacher'))
    assert modules.keys()==transfer.prepare(dict(cfg,arm='joint',model_variant='conditional_aflb_joint'),
        training,validation,directory,torch.device('cpu'),teacher.state_dict()).keys()


def test_transfer_group_lrs_and_native_resume_are_exact(monkeypatch,synthetic_train,tmp_path):
    from experiments.conditional_aflb import run,runtime,train,transfer
    from experiments.conditional_aflb.data import inventory,split_records
    source=tmp_path/'source.ckpt';torch.save(dict(state_dict=Original(**KW).state_dict()),source)
    args=run.parser().parse_args(['--train-root',str(synthetic_train),'--init-backbone',str(source),
        '--validation-fraction','.5','--patch-size','16','--batch-size','2','--accumulate','2',
        '--epochs','2','--warmup-epochs','0','--schedule','constant','--max-train-samples','5',
        '--lr','2e-5','--backbone-lr','2e-6','--new-module-lr','2e-5','--precision','32-true','--num-workers','0'])
    records,summary=inventory(synthetic_train);training,validation=split_records(records,.5,args.seed)
    cfg=runtime.configuration(args,'joint',summary,'split',5)
    monkeypatch.setattr(train,'AdaIR',lambda **kw:make(kw['arm']))
    monkeypatch.setattr(transfer,'initialize',lambda net,*a,**k:transfer.zero_condition_heads(net))
    directory=tmp_path/'segmented'
    train.run(cfg,training,validation,directory,torch.device('cpu'),until_epoch=1)
    train.run(cfg,training,validation,directory,torch.device('cpu'),resume=True)
    segmented,_=runtime.native_checkpoint(directory/'last.ckpt')
    continuous=tmp_path/'continuous'
    train.run(cfg,training,validation,continuous,torch.device('cpu'))
    reference,_=runtime.native_checkpoint(continuous/'last.ckpt')
    for key,value in segmented['state_dict'].items():torch.testing.assert_close(value,reference['state_dict'][key],rtol=0,atol=0)
    assert segmented['history'][-1]['group_lrs']==dict(backbone=2e-6,restoration_modules=2e-5)
    assert (directory/'initial_validation.json').exists()


def test_actual_transfer_initialization_is_shared_by_sequential_B_E_runs(monkeypatch,synthetic_train,tmp_path):
    from experiments.conditional_aflb import run,runtime,train,transfer
    from experiments.conditional_aflb.data import inventory,split_records
    source=tmp_path/'source.ckpt';torch.save(dict(state_dict=Original(**KW).state_dict()),source)
    args=run.parser().parse_args(['--train-root',str(synthetic_train),'--init-backbone',str(source),
        '--validation-fraction','.5','--patch-size','16','--batch-size','2','--accumulate','2',
        '--epochs','1','--warmup-epochs','0','--schedule','constant','--max-train-samples','2',
        '--precision','32-true','--num-workers','0','--max-width','8'])
    rows,summary=inventory(synthetic_train);training,validation=split_records(rows,.5,args.seed)
    monkeypatch.setattr(train,'AdaIR',lambda **kw:AdaIR(**kw,**KW))
    monkeypatch.setattr(transfer,'AdaIR',lambda **kw:AdaIR(**kw,**KW))
    monkeypatch.setattr(transfer,'OriginalAdaIR',lambda:Original(**KW))
    for arm in ('unconditioned','joint'):
        cfg=runtime.configuration(args,arm,summary,'split',2)
        train.run(cfg,training,validation,tmp_path/'study'/arm,torch.device('cpu'))
    initial=[json.loads((tmp_path/'study'/arm/'initial_validation.json').read_text()) for arm in ('unconditioned','joint')]
    assert initial[0]==initial[1]
    assert (tmp_path/'study'/'preparation'/'prepared.ckpt').exists()
    source.write_bytes(b'changed source content')
    with pytest.raises(RuntimeError,match='content changed'):transfer.original_state(cfg)


def test_realistic_small_source_skip_scales_are_preserved_not_forced_to_identity():
    from experiments.conditional_aflb.transfer import copy_interfaces
    teacher=Original(**KW)
    with torch.no_grad():
        for i,name in enumerate(('fre1','fre2','fre3')):
            block=getattr(teacher,name)
            block.para1.zero_()
            block.para2.copy_(torch.linspace(-.005,.04,block.para2.numel()).reshape_as(block.para2))
    state=teacher.state_dict();student=make('unconditioned')
    current=torch.randn(1,64,4,4)*3;image=torch.rand(1,3,32,32)
    legacy=student.fre1(image,current)
    copy_interfaces(student,state)
    corrected=student.fre1(image,current)
    torch.testing.assert_close(corrected,current*teacher.fre1.para2,rtol=0,atol=0)
    assert float(legacy.detach().square().mean().sqrt())>30*float(corrected.detach().square().mean().sqrt())
    for name in ('fre1','fre2','fre3'):
        block=getattr(student,name)
        assert torch.equal(block.skip_scale.detach().reshape(-1),state[name+'.para2'].reshape(-1))
        assert block.skip_scale.requires_grad  # Only prepare freezes these, not formal training.


def test_fit_uses_student_stage_inputs_and_RGB_gradient_reaches_early_modules():
    from experiments.conditional_aflb.transfer import copy_backbone,copy_interfaces,zero_condition_heads,fit_batch
    teacher=Original(**KW).eval().requires_grad_(False);student=make('unconditioned')
    with torch.no_grad():
        for name in ('fre1','fre2','fre3'):
            getattr(teacher,name).para1.fill_(.1);getattr(teacher,name).para2.fill_(.02)
    copy_backbone(student,teacher.state_dict());copy_interfaces(student,teacher.state_dict());zero_condition_heads(student)
    for name,param in student.named_parameters():
        param.requires_grad_(param.requires_grad and name.startswith(('fre1.','fre2.','fre3.')) and
                             not name.endswith(('skip_scale','residual_scale')))
    inputs={};handles=[]
    for prefix,net in (('teacher',teacher),('student',student)):
        def capture(module,args,prefix=prefix):inputs[prefix]=args[1].detach().clone()
        handles.append(net.fre2.register_forward_pre_hook(capture))
    optimizer=torch.optim.Adam([p for p in student.parameters() if p.requires_grad],lr=2e-4)
    parts=fit_batch(student,teacher,torch.rand(1,3,32,32),optimizer,feature_weight=0.,return_parts=True)
    for handle in handles:handle.remove()
    assert not torch.equal(inputs['student'],inputs['teacher'])
    assert parts['total']==parts['rgb'] and parts['normalized_stages']>0
    assert student.fre1.fusion[-1].weight.grad.abs().sum()>0
    assert student.fre1.skip_scale.grad is None
    assert all(p.grad is None for p in teacher.parameters())


def test_prepare_only_never_launches_formal_training_and_switch_is_not_a_recipe_change(monkeypatch,synthetic_train,tmp_path):
    import sys
    from experiments.conditional_aflb import run,runtime,transfer,train
    source=tmp_path/'source.ckpt';torch.save({},source)
    calls=[]
    monkeypatch.setattr(transfer,'original_state',lambda cfg:{})
    monkeypatch.setattr(transfer,'prepare',lambda *args:calls.append(args))
    monkeypatch.setattr(train,'run',lambda *a,**k:pytest.fail('prepare-only launched formal training'))
    argv=['--train-root',str(synthetic_train),'--init-backbone',str(source),'--validation-fraction','.5',
          '--device','cpu','--precision','32-true','--output-root',str(tmp_path/'study'),'--prepare-only']
    monkeypatch.setattr(sys,'argv',['run',*argv]);run.main();assert len(calls)==1
    a=run.parser().parse_args(argv);b=run.parser().parse_args([*argv,'--train-after-prepare'])
    assert a.prepare_only and not b.prepare_only
    assert runtime.configuration(a,'joint',{},'split',5)==runtime.configuration(b,'joint',{},'split',5)
