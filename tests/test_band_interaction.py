import copy
import inspect
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn
import torch.nn.functional as F
from experiments.band_interaction.operators import BandWindowAttention, BandRefine
from experiments.band_interaction.model import AdaIR, ARMS, SCALES
from experiments.spatial_frequency.model import AdaIR as Dual
from experiments.band_interaction.runtime import register
from experiments.band_interaction.run import parser, configuration, command, checkpoint_status, evaluation_commands
from experiments.band_interaction.train import BandInteractionExperiment

torch.set_num_threads(2)
TINY=dict(dim=8,num_blocks=[3,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4])


def carrier():
    model=Dual(configuration='spatial_frequency_dual',**TINY).eval()
    model.set_fusion_progress(1.)
    with torch.no_grad():
        for scale in SCALES:
            m=getattr(model,scale)
            m.legacy.para1.fill_(.5)
            m.fusion.fuse.weight.normal_(std=.02)
    return model


def test_same_and_other_band_masks_really_change_information_sources():
    same=BandWindowAttention(8,2,window=4)
    other=BandWindowAttention(8,2,window=4,cross=True)
    nn.init.normal_(same.project.weight,std=.2)
    other.load_state_dict(same.state_dict())
    x=torch.randn(1,2,8,5,7);changed=x.clone();changed[:,1]+=torch.randn_like(changed[:,1])*3
    torch.testing.assert_close(same(x)[:,0],same(changed)[:,0],atol=0,rtol=0)
    assert (other(x)[:,0]-other(changed)[:,0]).abs().max()>1e-5
    assert sum(p.numel() for p in same.parameters())==sum(p.numel() for p in other.parameters())


def test_shift_and_padding_masks_are_finite_and_block_cyclic_wrap():
    layer=BandWindowAttention(8,2,window=4,shift=2,cross=True)
    mask=layer._allowed(7,9,8,12,'cpu')
    assert mask.shape==(6,16,16) and mask.any(-1).all()
    # Bottom/right boundary windows must not attend across the cyclic seam.
    assert not mask[-1].all()
    for shape in [(1,1),(3,5),(7,9),(8,12)]:
        x=torch.randn(2,2,8,*shape,requires_grad=True)
        y=layer(x);assert y.shape==x.shape and torch.isfinite(y).all()
        y.square().mean().backward();assert torch.isfinite(x.grad).all()


def test_direction_interventions_disable_only_the_target_query_band():
    module=BandWindowAttention(8,2,window=4,cross=True)
    nn.init.normal_(module.project.weight,std=.1)
    x=torch.randn(1,2,8,4,8)
    native=module(x)
    no_lh=module(x,'no_low_to_high');no_hl=module(x,'no_high_to_low')
    torch.testing.assert_close(no_lh[:,1],x[:,1],atol=0,rtol=0)
    torch.testing.assert_close(no_lh[:,0],native[:,0],atol=0,rtol=0)
    torch.testing.assert_close(no_hl[:,0],x[:,0],atol=0,rtol=0)
    torch.testing.assert_close(no_hl[:,1],native[:,1],atol=0,rtol=0)


@pytest.mark.parametrize('arm',ARMS)
def test_exact_carrier_start_pure_replacement_and_recursive_resume(arm):
    donor=carrier();model=AdaIR(configuration='band_interaction_'+arm,**TINY).eval()
    result=model.load_state_dict(donor.state_dict(),strict=False)
    assert not result.unexpected_keys and all(k.startswith(model.allowed_missing_from_original()) for k in result.missing_keys)
    x=torch.rand(1,3,32,48)
    with torch.no_grad():torch.testing.assert_close(model(x),donor(x),atol=0,rtol=0)
    assert float(model._fusion_progress)==1.
    model.set_fusion_progress(.5)
    assert all(getattr(model,s).progress==1. for s in SCALES)
    a=nn.Module();a.net=model;b=nn.Module();b.net=AdaIR(configuration='band_interaction_'+arm,**TINY).eval()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():torch.testing.assert_close(a.net(x),b.net(x),atol=0,rtol=0)
    model.set_fusion_progress(1.);handles=[]
    if arm!='control':
        for scale in SCALES:
            old=getattr(model,scale).legacy.frequency_refine.legacy
            handles.append(old.register_forward_hook(lambda *a:pytest.fail('Old FreRefine executed after migration')))
    with torch.no_grad():assert torch.isfinite(model(x)).all()
    for h in handles:h.remove()
    bad=dict(donor.state_dict());bad.pop('output.weight')
    with pytest.raises(RuntimeError):model.load_state_dict(bad,strict=False)


@pytest.mark.parametrize('bf16',[False,True])
def test_window_matching_gets_finite_nonzero_gradients_after_zero_head_start(bf16):
    from net.model_original import FreRefine
    module=BandRefine(FreRefine(16),heads=2,cross=True);module.progress=1.
    optimizer=torch.optim.AdamW([p for p in module.parameters() if p.requires_grad],lr=1e-3)
    low,high,target=[torch.randn(2,16,9,13) for _ in range(3)]
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):out=module(low,high)
        F.l1_loss(out.float(),target).backward()
        if step==3:
            for n,p in module.named_parameters():
                if not n.startswith('legacy.'):
                    assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0,n
        optimizer.step()
    module.audit_mode='no_exchange';bypass=module(low,high)
    module.audit_mode='native';assert (module(low,high)-bypass).abs().sum()>0


def test_matched_arms_have_identical_parameters_and_initialization():
    a=AdaIR(configuration='band_interaction_intra',**TINY)
    b=AdaIR(configuration='band_interaction_inter',**TINY)
    donor=carrier().state_dict();a.load_state_dict(donor,strict=False);b.load_state_dict(donor,strict=False)
    assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())
    for n,p in a.named_parameters():torch.testing.assert_close(p,dict(b.named_parameters())[n],atol=0,rtol=0)


def test_cli_keeps_carrier_data_stream_and_five_task_budget():
    args=parser().parse_args([]);cfg=configuration(args,'inter');argv=command(cfg,Path('/tmp/band-config.json'))
    assert cfg['source_completed_epochs']>=4 and cfg['source_epoch']==40+cfg['source_completed_epochs']
    assert cfg['migration_updates']==3072 and cfg['epochs']==40
    assert argv[3]=='experiments.band_interaction.train'
    assert argv[argv.index('--model-variant')+1]=='cart_ablation_band_interaction_inter'
    assert argv[argv.index('--de-type')+1:argv.index('--five-task-profile')]==['denoise_25','derain','dehaze','deblur','enhance']


def test_native_resume_early_migration_then_eligible_best(tmp_path):
    from test_value_source_resume import snapshot
    cfg,early,_=snapshot(0,tmp_path);_,pure,best=snapshot(3,tmp_path)
    cfg.update(arm='inter',migration_updates=1536,validation_cases=370)
    for cp,value in [(early,.25),(pure,1.)]:
        cp['hyper_parameters'].update(band_interaction_version=1,study_configuration=cfg)
        cp['state_dict']['net._band_progress']=torch.tensor(value)
        p=cp['loops']['fit_loop']['epoch_loop.val_loop.batch_progress']['current'];p.update({k:370 for k in p})
    early['callbacks']['best'].update(best_model_path='',best_k_models={},best_model_score=None)
    torch.save(early,tmp_path/'last.ckpt');assert checkpoint_status(cfg,tmp_path)[0]==tmp_path/'last.ckpt'
    torch.save(pure,best);assert checkpoint_status(cfg,tmp_path)[0]==best
    pure['state_dict']['net._band_progress'].fill_(.5);torch.save(pure,best)
    with pytest.raises(RuntimeError):checkpoint_status(cfg,tmp_path)


def test_training_scopes_optimizer_progress_validation_and_interventions(tmp_path,monkeypatch):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    from net.model_frequency_expert_ablation import AdaIR as Official
    reference=tmp_path/'official.ckpt';source=tmp_path/'dual.ckpt'
    torch.save(Official(configuration='original',**TINY).state_dict(),reference);torch.save(carrier().state_dict(),source)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda *a,**kw:AdaIR(configuration='band_interaction_inter',**TINY))
    cfg=dict(arm='inter',epochs=40,run_name='toy',source_epoch=53,source_checkpoint=str(source),official_checkpoint=str(reference),
        precision='bf16-mixed',lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,migration_updates=3072,audit_per_task=1,
        five_task_profile='uniform_five',study_fingerprint='toy',source_sha256='toy',training_data_sha256='toy',official_sha256='toy',report_directory=str(tmp_path/'reports'))
    register();p=shared.build_parser();p.add_argument('--study-config',type=Path);p.add_argument('--five-task-profile')
    args=p.parse_args(command(cfg,tmp_path/'cfg.json')[4:])
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr');kw={}
    for name,param in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(args,key):kw[name]=getattr(args,key)
        elif param.default is inspect.Parameter.empty:raise AssertionError(name)
    module=BandInteractionExperiment(**kw,study_configuration=cfg);module.log=lambda *a,**kw:None;module.log_dict=lambda *a,**kw:None
    opt=module.configure_optimizers()['optimizer']
    assert {g['name']:g['lr'] for g in opt.param_groups}==dict(frequency_shared=5e-6,new_modules=5e-5,main_backbone=2e-6)
    assert not module.net.encoder_level1[0].attn.qkv.weight.requires_grad
    assert module.net.latent[0].attn.qkv.weight.requires_grad
    assert all(not p.requires_grad for n,p in module.net.named_parameters() if '.frequency_refine.legacy.' in n or '.legacy.channel_cross_agg.' in n)
    module._optimizer_attempted_steps=3071;module._optimizer_successful_steps=3071;module.net.set_fusion_progress(3071/3072)
    image=torch.rand(1,3,32,32);batch=((['a'],torch.tensor([1])),image,torch.rand_like(image))
    module.training_step(batch,0).backward();module.on_before_optimizer_step(opt);opt.step();module._optimizer_attempted_steps+=1
    assert module.net.fully_fused and float(module.net._fusion_progress)==1.
    cp=dict(hyper_parameters=copy.deepcopy(dict(module.hparams)),state_dict=module.state_dict(),global_step=3072)
    module.on_save_checkpoint(cp);module.on_load_checkpoint(cp)
    from experiments.multiscale_tksa.data import TASK_IDS
    module._trainer=SimpleNamespace(sanity_checking=False,current_epoch=9,
        val_dataloaders=SimpleNamespace(dataset=SimpleNamespace(sample_ids=[dict(de_type=t,clean_id=str(t)) for t in TASK_IDS])))
    with torch.no_grad():
        module.on_validation_epoch_start()
        for i,t in enumerate(TASK_IDS):module.validation_step((([str(t)],torch.tensor([t])),image,torch.rand_like(image)),i)
        module.on_validation_epoch_end()
    assert len(module._interventions)==35
    module.net.set_audit_mode('fre2:no_exchange')
    assert module.net.fre1.legacy.frequency_refine.audit_mode=='native'
    assert module.net.fre2.legacy.frequency_refine.audit_mode=='no_exchange'
    module.net.set_audit_mode('native')
