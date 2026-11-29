import copy
import inspect
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F

from experiments.soft_tksa.model import AdaIR as Donor
from experiments.sparse_attention.operators import SparseChannelAttention
from experiments.multiscale_tksa.model import AdaIR,EXISTING,ARMS
from experiments.multiscale_tksa.data import TASKS,TASK_IDS,FiveTaskDataset,family_probabilities
from experiments.multiscale_tksa.runtime import register
from experiments.multiscale_tksa.run import parser,command,checkpoint_status
from experiments.multiscale_tksa.train import MultiScaleExperiment,guard_best

torch.set_num_threads(2)
TINY=dict(dim=8,num_blocks=[3,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4])


@pytest.mark.parametrize('arm',ARMS)
def test_donor_exact_transfer_all_scales_strict_resume_and_migration(arm):
    donor=Donor(configuration='soft_tksa_soft',**TINY).eval()
    donor.get_submodule(EXISTING).mixture_logits.data.copy_(torch.tensor([.2,-.1,.5,1.]))
    model=AdaIR(configuration='multiscale_tksa_'+arm,**TINY).eval()
    result=model.load_state_dict(donor.state_dict(),strict=False)
    assert not result.unexpected_keys
    assert all(k.startswith(model.allowed_missing_from_original()) for k in result.missing_keys)
    for name,value in donor.state_dict().items():torch.testing.assert_close(model.state_dict()[name],value,atol=0,rtol=0)
    assert len(model.added_targets)==(4 if arm=='all' else 0)
    for stage in ('decoder_level1','decoder_level2','decoder_level3'):
        if arm=='all':assert all(isinstance(b.attn,SparseChannelAttention) for b in getattr(model,stage))
    assert not isinstance(model.latent[0].attn,SparseChannelAttention)
    assert not isinstance(model.refinement[0].attn,SparseChannelAttention)
    image=torch.rand(1,3,32,48)
    with torch.no_grad():torch.testing.assert_close(model(image),donor(image),atol=0,rtol=0)
    model.set_multiscale_progress(.5)
    assert model.get_submodule(EXISTING)._progress==1.
    clone=AdaIR(configuration='multiscale_tksa_'+arm,**TINY).eval();clone.load_state_dict(model.state_dict())
    with torch.no_grad():torch.testing.assert_close(clone(image),model(image),atol=0,rtol=0)
    model.set_multiscale_progress(1.);assert model.fully_sparse
    corrupted=dict(donor.state_dict());corrupted.pop('output.weight')
    with pytest.raises(RuntimeError,match='complete'):clone.load_state_dict(corrupted,strict=False)


@pytest.mark.parametrize('bf16',(False,True))
def test_checkpointed_training_gives_all_scale_mixer_and_backbone_gradients(bf16):
    model=AdaIR(configuration='multiscale_tksa_all',**TINY).train()
    model.set_multiscale_progress(1.)
    image=torch.rand(2,3,32,32);target=torch.rand_like(image)
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):loss=F.l1_loss(model(image).float(),target)
    loss.backward()
    for name in (*model.added_targets,EXISTING):
        grad=model.get_submodule(name).mixture_logits.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0,name
    assert model.decoder_level3[0].attn.qkv.weight.grad.abs().sum()>0


@pytest.mark.parametrize('profile',('uniform_five','preserve_family'))
def test_five_task_real_data_and_explicit_probability_profile(profile,monkeypatch):
    from train_experiment import build_parser
    from utils.dataset_utils import task_sampling_probabilities,validation_group_key
    args=build_parser().parse_args([])
    args.de_type=list(TASKS);args.seed=20261013;args.validation_fraction=.1
    args.samples_per_epoch=3072;args.patch_size=192;args.dataset_split='train'
    args.five_task_profile=profile
    if not Path(args.denoise_dir).exists():pytest.skip('Local reduced dataset required')
    train=FiveTaskDataset(args)
    valargs=SimpleNamespace(**vars(args));valargs.dataset_split='validation';validation=FiveTaskDataset(valargs)
    assert len(validation)==370
    assert set(s['de_type'] for s in train.sample_ids)==set(TASK_IDS)
    assert len(train.sampler)==3072
    train_groups={(s['de_type'],validation_group_key(s)) for s in train.sample_ids}
    val_groups={(s['de_type'],validation_group_key(s)) for s in validation.sample_ids}
    assert not train_groups&val_groups
    old=task_sampling_probabilities({i:1 for i in range(7)})
    now=family_probabilities(profile)
    if profile=='preserve_family':
        assert now[1]==pytest.approx(sum(old[i] for i in (0,1,2)))
        for i in (3,4,5,6):assert now[i]==pytest.approx(old[i])
    else:assert now=={i:.2 for i in TASK_IDS}
    for task in TASK_IDS:
        actual=sum(float(w) for s,w in zip(train.sample_ids,train.sampler.weights) if s['de_type']==task)
        assert actual==pytest.approx(now[task])
    train.sampler.set_epoch(45);a=list(train.sampler);train.sampler.set_epoch(45);assert a==list(train.sampler)
    assert all(train.sample_ids[i]['de_type'] in TASK_IDS for i,_,_ in a)
    # The real degradation function must still receive ID1 (sigma25), without remapping to ID0.
    index=next(i for i,s in enumerate(train.sample_ids) if s['de_type']==1)
    calls=[];original=train.D._add_gaussian_noise
    def observe(patch,sigma):
        calls.append(sigma);return original(patch,sigma)
    monkeypatch.setattr(train.D,'_add_gaussian_noise',observe)
    meta,noisy,clean=train[(index,0,45)]
    assert meta[1]==1 and noisy.shape==clean.shape==(3,192,192)
    assert calls==[25]  # Clipping at 0/255 changes measured noise std; inspect actual requested sigma.
    with pytest.raises(ValueError):FiveTaskDataset(SimpleNamespace(de_type=['denoise_15',*TASKS]))


def toy_experiment(tmp_path,monkeypatch,arm='all'):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    from net.model_frequency_expert_ablation import AdaIR as Official
    reference=tmp_path/'official.ckpt';initial=tmp_path/'source.ckpt'
    torch.save(Official(configuration='original',**TINY).state_dict(),reference)
    torch.save(Donor(configuration='soft_tksa_soft',**TINY).state_dict(),initial)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda variant,**kw:AdaIR(configuration='multiscale_tksa_'+arm,**TINY))
    cfg=dict(arm=arm,epochs=40,run_name='toy',source_epoch=40,source_checkpoint=str(initial),
        official_checkpoint=str(reference),precision='bf16-mixed',lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,
        sparse_updates=384,five_task_profile='uniform_five',study_fingerprint='toy',source_sha256='toy',training_data_sha256='toy',official_sha256='toy',
        report_directory=str(tmp_path/'reports'))
    register();cli=shared.build_parser();cli.add_argument('--study-config',type=Path);cli.add_argument('--five-task-profile')
    args=cli.parse_args(command(cfg,tmp_path/'config.json')[4:])
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kw={}
    for name,p in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(args,key):kw[name]=getattr(args,key)
        elif p.default is inspect.Parameter.empty:raise AssertionError(name)
    module=MultiScaleExperiment(**kw,study_configuration=cfg)
    module.log=lambda *a,**kw:None;module.log_dict=lambda *a,**kw:None
    return module


@pytest.mark.parametrize('arm',ARMS)
def test_training_constant_optimizer_sparse_counters_five_task_validation_and_resume(tmp_path,monkeypatch,arm):
    module=toy_experiment(tmp_path,monkeypatch,arm)
    result=module.configure_optimizers();optimizer=result['optimizer'];scheduler=result['lr_scheduler']['scheduler']
    assert {g['name']:g['lr'] for g in optimizer.param_groups}==dict(frequency_shared=5e-6,new_modules=5e-5,main_backbone=2e-6)
    assert all(not p.requires_grad for name,p in module.net.named_parameters() if name.startswith('encoder_level'))
    assert module.net.latent[0].attn.qkv.weight.requires_grad
    module._optimizer_successful_steps=383;module._optimizer_attempted_steps=383
    module.net.set_multiscale_progress(383/384)
    image=torch.rand(1,3,32,32)
    loss=module.training_step(((['a'],torch.tensor([1])),image,torch.rand_like(image)),0)
    loss.backward();module.on_before_optimizer_step(optimizer);optimizer.step();module._optimizer_attempted_steps+=1
    scheduler.step();assert module.net.fully_sparse
    cp=dict(hyper_parameters=copy.deepcopy(dict(module.hparams)),state_dict=module.state_dict(),global_step=384)
    module.on_save_checkpoint(cp);module.on_load_checkpoint(cp)
    assert module._optimizer_successful_steps==384
    module._trainer=SimpleNamespace(sanity_checking=False,current_epoch=4)
    with torch.no_grad():
        module.on_validation_epoch_start()
        for task in TASK_IDS:module.validation_step((([str(task)],torch.tensor([task])),image,torch.rand_like(image)),task)
        module.on_validation_epoch_end()
    import json
    row=json.loads((tmp_path/'reports/validation-005.json').read_text())
    assert row['denoise_sigma']==25 and len(row['metrics'])==5
    assert set(row['counts'])==set(TASKS)
    assert row['score']==pytest.approx(sum(row['deltas'][t] for t in ('denoise','derain','dehaze','deblur','enhance'))/5)


def test_native_resume_checks_sigma25_validation_loop_and_progress(tmp_path):
    from test_value_source_resume import snapshot
    cfg,early,_=snapshot(0,tmp_path);_,new,best=snapshot(1,tmp_path)
    cfg.update(arm='all',sparse_updates=768,validation_cases=370)
    for cp,progress in ((early,.5),(new,1.)):
        cp['hyper_parameters'].update(multiscale_tksa_version=1,study_configuration=cfg)
        cp['state_dict']['net._multiscale_progress']=torch.tensor(progress)
        val=cp['loops']['fit_loop']['epoch_loop.val_loop.batch_progress']['current']
        val.update({key:370 for key in val})
    early['callbacks']['best'].update(best_model_path='',best_k_models={},best_model_score=None)
    torch.save(early,tmp_path/'last.ckpt');assert checkpoint_status(cfg,tmp_path)[0]==tmp_path/'last.ckpt'
    torch.save(new,best);assert checkpoint_status(cfg,tmp_path)[0]==best
    new['loops']['fit_loop']['epoch_loop.val_loop.batch_progress']['current']['completed']=570
    torch.save(new,best)
    with pytest.raises(RuntimeError,match='loop'):checkpoint_status(cfg,tmp_path)


def test_best_requires_full_sparse_and_cli_uses_only_sigma25():
    called=[];callback=SimpleNamespace(on_validation_end=lambda *a:called.append(1))
    guard_best(callback);module=SimpleNamespace(net=SimpleNamespace(fully_sparse=False))
    callback.on_validation_end(None,module);assert not called
    module.net.fully_sparse=True;callback.on_validation_end(None,module);assert called==[1]
    args=parser().parse_args([])
    assert args.arm=='all' and args.epochs==40
    assert args.five_task_profile=='uniform_five'


def test_evaluation_saves_images_and_uses_only_sigma25_with_full_gopro(tmp_path,monkeypatch):
    from experiments.multiscale_tksa.run import evaluation_commands,test_helpers
    monkeypatch.setattr(test_helpers,'ROOT',tmp_path)
    directory=tmp_path/'experiment_checkpoints/toy';directory.mkdir(parents=True)
    (directory/'best-balanced-003-0.1000.ckpt').touch()
    args=parser().parse_args([])
    cmds=evaluation_commands(args,dict(arm='all',run_name='toy'),tmp_path/'results')
    assert len(cmds)==2
    for argv in cmds:
        assert argv[3]=='experiments.multiscale_tksa.evaluate'
        assert argv[argv.index('--denoise-sigmas')+1]=='25'
        assert '--save-images' in argv and '--resume-evaluation' in argv
    assert 'gopro-full' in cmds[1][cmds[1].index('--result-name')+1]
