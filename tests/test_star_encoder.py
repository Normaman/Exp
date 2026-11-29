import copy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from net.model_original import TransformerBlock
from experiments.soft_tksa.model import AdaIR as Source
from experiments.star_encoder.model import AdaIR, ARMS
from experiments.star_encoder.operators import WindowFilter, StarBlock
from experiments.star_encoder.data import select_indices, dataset_args, FullValidationDataset
from experiments.star_encoder.run import parser, configuration, command, checkpoint_status
from experiments.star_encoder.runtime import register
from experiments.star_encoder.train import StarEncoderExperiment, guard_best
from experiments.star_encoder.validation import tensor_metrics, fp32_evaluation

torch.set_num_threads(2)
TINY = dict(dim=8,num_blocks=[4,6,1,1],num_refinement_blocks=1,heads=[1,2,2,4])


@pytest.mark.parametrize('mode',('star','spatial'))
@pytest.mark.parametrize('bf16',(False,True))
def test_filter_zero_is_identity_and_nonzero_is_trainable_for_irregular_shapes(mode,bf16):
    layer = WindowFilter(4,mode)
    for h,w in [(1,1),(1,3),(7,11),(16,24)]:
        x = torch.randn(1,4,h,w,dtype=torch.bfloat16 if bf16 else torch.float32,requires_grad=True)
        out = layer(x); torch.testing.assert_close(out,x,atol=0,rtol=0)
        out.float().square().mean().backward()
        assert torch.isfinite(layer.delta.grad).all() and layer.delta.grad.abs().sum() > 0
        with torch.no_grad(): layer.delta.zero_()
    layer.delta.data.normal_(std=.03)
    assert not torch.equal(layer(x),x)


def test_star_core_matches_official_nonunit_filters_forward_and_gradients():
    from third_party.starir_reference.official_all_in_one_model import StarBlock as Official
    reference = Official(8,ffn_expansion_factor=2.,bias=False)
    reference.attn.fft_FSAS.data.normal_(mean=1.,std=.1)
    reference.ffn.fft.data.normal_(mean=1.,std=.1)
    old = TransformerBlock(8,2,2.,False,'WithBias')
    actual = StarBlock(old,'star'); state = reference.state_dict(); mapped = {}
    for name in actual.state_dict():
        if name == 'attn.filter.delta': mapped[name] = state['attn.fft_FSAS']-1
        elif name == 'ffn.filter.delta': mapped[name] = state['ffn.fft']-1
        else: mapped[name] = state[name.replace('attn.spatial.','attn.spatial.block.')]
    actual.load_state_dict(mapped)
    x = torch.randn(2,8,16,24,requires_grad=True); y = x.detach().clone().requires_grad_()
    out, expected = actual(x), reference(y)
    torch.testing.assert_close(out,expected,atol=3e-6,rtol=3e-5)
    out.square().mean().backward(); expected.square().mean().backward()
    torch.testing.assert_close(x.grad,y.grad,atol=3e-7,rtol=2e-4)
    for name,p in actual.named_parameters():
        key = 'attn.fft_FSAS' if name == 'attn.filter.delta' else 'ffn.fft' if name == 'ffn.filter.delta' else name.replace('attn.spatial.','attn.spatial.block.')
        torch.testing.assert_close(p.grad,dict(reference.named_parameters())[key].grad,atol=5e-7,rtol=3e-4)


@pytest.mark.parametrize('arm',ARMS)
def test_source_transfer_pure_replacements_and_recursive_native_load(arm):
    source = Source(configuration='soft_tksa_soft',**TINY).eval()
    model = AdaIR(configuration='star_encoder_'+arm,**TINY).eval()
    model.load_state_dict(source.state_dict(),strict=False)
    assert model.targets == ('encoder_level1.2','encoder_level1.3','encoder_level2.4','encoder_level2.5')
    assert sum(isinstance(m,StarBlock) for m in model.modules()) == (0 if arm == 'control' else 4)
    x = torch.rand(1,3,32,48)
    with torch.no_grad():
        out = model(x)
        if arm == 'control': torch.testing.assert_close(out,source(x),atol=0,rtol=0)
        else: assert torch.isfinite(out).all() and not torch.equal(out,source(x))
    a = nn.Module(); a.net = model
    b = nn.Module(); b.net = AdaIR(configuration='star_encoder_'+arm,**TINY).eval()
    b.load_state_dict(a.state_dict())
    with torch.no_grad(): torch.testing.assert_close(model(x),b.net(x),atol=0,rtol=0)
    damaged = dict(source.state_dict()); damaged.pop('output.weight')
    with pytest.raises(RuntimeError): model.load_state_dict(damaged,strict=False)
    wrong = dict(model.state_dict()); wrong['_star_encoder_arm'] = torch.tensor((ARMS.index(arm)+1)%3)
    with pytest.raises(RuntimeError): model.load_state_dict(wrong)
    if arm != 'control':
        for t in model.targets:
            assert not hasattr(model.get_submodule(t).attn,'qkv')
            assert torch.equal(model.get_submodule(t).ffn.project_in.weight,source.get_submodule(t).ffn.project_in.weight)


def test_star_spatial_shared_initialization_capacity_and_filter_interventions():
    source = Source(configuration='soft_tksa_soft',**TINY).state_dict()
    a = AdaIR(configuration='star_encoder_star',**TINY).eval(); a.load_state_dict(source,strict=False)
    b = AdaIR(configuration='star_encoder_spatial',**TINY).eval(); b.load_state_dict(source,strict=False)
    for n,p in a.named_parameters():
        if '.filter.delta' not in n: torch.testing.assert_close(p,dict(b.named_parameters())[n],atol=0,rtol=0)
    counts = [sum(p.numel() for t in m.targets for p in m.get_submodule(t).parameters()) for m in (a,b)]
    # Small test widths exaggerate the relative filter count; at the actual
    # C48/C96 widths the same 9C/filter difference is much smaller.
    assert abs(counts[0]-counts[1])/counts[0] < .06
    for t in a.targets:
        a.get_submodule(t).attn.filter.delta.data.normal_(std=.2)
        a.get_submodule(t).ffn.filter.delta.data.normal_(std=.2)
    x = torch.rand(1,3,32,48)
    with torch.no_grad():
        native = a(x)
        for mode in ('identity_star_filter','identity_ffn_filter','identity_filters','no_channel_modulation','enc1:identity_filters','enc2:identity_filters'):
            a.set_audit_mode(mode); changed = a(x)
            assert torch.isfinite(changed).all() and not torch.equal(changed,native),mode
        a.set_audit_mode('native'); torch.testing.assert_close(a(x),native,atol=0,rtol=0)


def test_json_roundtrip_cli_scope_initialization_and_evaluation_budget():
    args = parser().parse_args([]); cfg = configuration(args,'star')
    assert json.loads(json.dumps(cfg)) == cfg
    argv = command(cfg,Path('/tmp/star-encoder.json'))
    assert argv[3] == 'experiments.star_encoder.train'
    assert argv[argv.index('--cart-backbone-scope')+1] == 'all'
    assert argv[argv.index('--samples-per-epoch')+1] == '3072'
    assert 'preparation/prepared.ckpt' in argv[argv.index('--init-backbone')+1]
    assert cfg['source_epoch'] == 40 and cfg['validation_cases'] == 370
    assert cfg['full_validation_every'] == 5 and cfg['prepare_max_steps'] == 2048


def test_full_validation_preserves_images_noise_and_scene_separation():
    cfg = dict(seed=20261013,source_epoch=40)
    from experiments.multiscale_tksa.data import FiveTaskDataset
    full = FullValidationDataset(dataset_args(cfg,'validation'))
    crop = FiveTaskDataset(dataset_args(cfg,'validation'))
    assert len(full) == len(crop) == 370
    limits = {1:3,3:3,4:3,5:3,6:3}; indices = select_indices(full,limits,'test')
    assert len(indices) == len(set(indices)) == 15 and indices == select_indices(full,limits,'test')
    idx = next(i for i,s in enumerate(full.sample_ids) if s['de_type'] == 1)
    _,x,y = full[idx]
    from evaluate_experiment import deterministic_noise
    clean = np.rint(y.permute(1,2,0).numpy()*255).astype(np.uint8)
    expected = deterministic_noise(clean,25,Path(full.sample_ids[idx]['clean_id']).name,0)
    torch.testing.assert_close(x,torch.from_numpy(expected).permute(2,0,1).float()/255,atol=0,rtol=0)
    assert x.shape[-2:] != (192,192)


def experiment(tmp_path,monkeypatch,arm):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    from net.model_frequency_expert_ablation import AdaIR as Official
    reference = tmp_path/'official.ckpt'; torch.save(Official(configuration='original',**TINY).state_dict(),reference)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda *a,**kw:AdaIR(configuration='star_encoder_'+arm,**TINY))
    cfg = dict(arm=arm,epochs=40,run_name='toy',source_epoch=40,source_checkpoint=str(reference),official_checkpoint=str(reference),
        precision='bf16-mixed',lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,audit_per_task=1,
        five_task_profile='uniform_five',study_fingerprint='toy',source_sha256='toy',training_data_sha256='toy',
        official_sha256='toy',full_validation_every=5,report_directory=str(tmp_path/'reports'))
    register(); p = shared.build_parser(); p.add_argument('--study-config',type=Path); p.add_argument('--five-task-profile')
    args = p.parse_args(command(cfg,tmp_path/'cfg.json')[4:]); args.init_backbone = None
    mapping = dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kw = {}
    for name,param in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name == 'self': continue
        key = mapping.get(name,name)
        if hasattr(args,key): kw[name] = getattr(args,key)
        elif param.default is inspect.Parameter.empty: raise AssertionError(name)
    module = StarEncoderExperiment(**kw,study_configuration=cfg)
    module.log = lambda *a,**kw:None; module.log_dict = lambda *a,**kw:None
    return module


@pytest.mark.parametrize('arm',ARMS)
def test_actual_l1_checkpointed_backward_all_scopes_and_resume(tmp_path,monkeypatch,arm):
    module = experiment(tmp_path,monkeypatch,arm); model = module.net
    assert all(p.requires_grad for n,p in model.named_parameters() if not model.is_permanently_frozen_parameter(n))
    image,target = torch.rand(2,3,32,32),torch.rand(2,3,32,32)
    with torch.autocast('cpu',dtype=torch.bfloat16): loss = module.training_step((None,image,target),0)
    loss.backward()
    assert model.patch_embed.proj.weight.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    opt = module.configure_optimizers()['optimizer']
    assert {g['name']:g['lr'] for g in opt.param_groups} == dict(frequency_shared=5e-6,new_modules=5e-5,main_backbone=2e-6)
    module.on_before_optimizer_step(opt); opt.step(); module._optimizer_attempted_steps = 1
    cp = dict(hyper_parameters=copy.deepcopy(dict(module.hparams)),state_dict=module.state_dict(),global_step=1)
    module.on_save_checkpoint(cp); module.on_load_checkpoint(cp)
    assert module._optimizer_successful_steps == 1


def test_validation_uses_full_metrics_for_selection_and_no_stale_best(tmp_path,monkeypatch):
    import experiments.star_encoder.train as train
    module = experiment(tmp_path,monkeypatch,'star')
    result = dict(score=.123,delta_vs_source={t:0. for t in ('denoise_25','derain','dehaze','deblur','enhance')},
        metrics={'current':{t:dict(psnr=30.,ssim=.9) for t in ('denoise_25','derain','dehaze','deblur','enhance')}})
    monkeypatch.setattr(train,'full_validation',lambda *a:copy.deepcopy(result))
    module._trainer = SimpleNamespace(sanity_checking=False,current_epoch=4,
        val_dataloaders=SimpleNamespace(dataset=SimpleNamespace(sample_ids=[dict(de_type=t,clean_id=str(t)) for t in (1,3,4,5,6)])))
    module.eval(); module.on_validation_epoch_start()
    for i,t in enumerate((1,3,4,5,6)):
        module.validation_step((([str(t)],torch.tensor([t])),torch.rand(1,3,32,32),torch.rand(1,3,32,32)),i)
    module.on_validation_epoch_end()
    assert module.selection_ready and (tmp_path/'reports/full-validation-005.json').is_file()
    assert len(module._interventions) == 12
    calls = []; callback = SimpleNamespace(on_validation_end=lambda *a:calls.append(True))
    guard_best(callback); callback.on_validation_end(None,module); assert len(calls) == 1
    module.on_validation_epoch_start(); callback.on_validation_end(None,module); assert len(calls) == 1


def test_native_resume_checks_complete_loops_and_full_selection(tmp_path):
    from test_value_source_resume import snapshot
    cfg,cp,_ = snapshot(0,tmp_path); cfg.update(arm='star',full_validation_every=5)
    cp['hyper_parameters'].update(star_encoder_version=1,study_configuration=cfg)
    cp['state_dict'].update({'net._star_encoder_arm':torch.tensor(2),'net._star_encoder_version':torch.tensor(1)})
    p = cp['loops']['fit_loop']['epoch_loop.val_loop.batch_progress']['current']; p.update({k:370 for k in p})
    torch.save(cp,tmp_path/'last.ckpt'); assert checkpoint_status(cfg,tmp_path)[0] == tmp_path/'last.ckpt'
    cp['global_step'] -= 1; torch.save(cp,tmp_path/'last.ckpt')
    with pytest.raises(RuntimeError,match='complete finite'): checkpoint_status(cfg,tmp_path)


def test_full_image_validation_reference_cache_and_exact_shared_metrics(tmp_path,monkeypatch):
    import experiments.star_encoder.validation as validation
    source = Source(configuration='soft_tksa_soft',**TINY).eval()
    file = tmp_path/'source.ckpt'; torch.save(source.state_dict(),file)
    class FakeFull:
        sample_ids = [dict(de_type=t,clean_id=f'full-{t}.png') for t in (1,3,4,5,6)]
        def __init__(self,args): pass
        def __getitem__(self,index):
            t = self.sample_ids[index]['de_type']
            return ([str(t),t],torch.full((3,48,64),.2),torch.full((3,48,64),.6))
    monkeypatch.setattr(validation,'FullValidationDataset',FakeFull)
    monkeypatch.setattr(validation,'Source',lambda **kw:Source(**kw,**TINY))
    cfg = dict(seed=20261013,source_epoch=40,source_checkpoint=str(file),source_checkpoint_sha256='source',
               official_sha256='official',training_data_sha256='data',report_directory=str(tmp_path/'reports/star'))
    result = validation.full_validation(source,source,cfg)
    assert result['score'] == 0 and all(v == 0 for v in result['delta_vs_source'].values())
    assert len(result['records']) == 5 and (tmp_path/'reports/full-validation-reference.json').exists()
    monkeypatch.setattr(validation,'Source',lambda **kw:pytest.fail('Valid cache should not reload source'))
    repeated = validation.full_validation(source,source,cfg)
    assert repeated['metrics'] == result['metrics']


@pytest.mark.parametrize('arm',('control','star'))
def test_bounded_preparation_pass_failure_resume_and_training_only_updates(tmp_path,monkeypatch,arm):
    import experiments.star_encoder.prepare as preparation
    source = Source(configuration='soft_tksa_soft',**TINY).eval()
    weights = tmp_path/'source.ckpt'; torch.save(source.state_dict(),weights)
    from utils.evaluation_progress import file_digest
    checksum = file_digest(weights)
    images = [torch.rand(3,32,32) for _ in range(5)]
    with torch.no_grad():
        targets = [(source(x[None])[0].clamp(0,1)+.0001).clamp(0,1) for x in images]
    class FakeSampler:
        def set_epoch(self,epoch): self.epoch = epoch
        def __iter__(self): return iter(range(3072))
    class FakeDataset:
        sample_ids = [dict(de_type=t,clean_id=f'prepare-{t}.png') for t in (1,3,4,5,6)]
        sampler = FakeSampler()
        def __init__(self,args): self.split = args.dataset_split
        def __getitem__(self,index):
            index %= 5
            return ([str(index),self.sample_ids[index]['de_type']],images[index],targets[index])
    monkeypatch.setattr(preparation,'Source',lambda **kw:Source(**kw,**TINY))
    monkeypatch.setattr(preparation,'AdaIR',lambda **kw:AdaIR(**kw,**TINY))
    monkeypatch.setattr(preparation,'FiveTaskDataset',FakeDataset)
    cfg = dict(arm=arm,source_checkpoint=str(weights),source_checkpoint_sha256=checksum,seed=20261013,
        source_epoch=40,prepare_per_task=1,prepare_lr=1e-4,prepare_max_steps=2,prepare_min_steps=0,
        prepare_check_every=1,prepare_patience=2,init_tolerance=.001,study_fingerprint='test',
        report_directory=str(tmp_path/'reports'/arm))
    if arm == 'control':
        result = preparation.run(cfg,'cpu')
        assert result.is_file() and preparation.check_prepared(cfg)
        info = json.loads(preparation.paths(cfg)[2].read_text())
        assert info['passed'] and info['fitting_updates_executed'] == 0
    else:
        with pytest.raises(RuntimeError,match='formal training was not started'):
            preparation.run(cfg,'cpu')
        info = json.loads(preparation.paths(cfg)[2].read_text())
        assert not info['passed'] and info['fitting_updates_executed'] == 2
        rolling = torch.load(preparation.paths(cfg)[3],map_location='cpu',weights_only=False)
        assert rolling['step'] == 2 and rolling['optimizer']['state']
        for n,p in source.state_dict().items():
            if not n.startswith(('encoder_level1.2.','encoder_level1.3.','encoder_level2.4.','encoder_level2.5.')):
                torch.testing.assert_close(rolling['state_dict'][n],p,atol=0,rtol=0)
        with pytest.raises(RuntimeError,match='formal training was not started'):
            preparation.run(cfg,'cpu')
        assert torch.load(preparation.paths(cfg)[3],map_location='cpu',weights_only=False)['step'] == 2
    assert file_digest(weights) == checksum


def test_lightning_sparse_full_validation_selection_and_native_resume(tmp_path,monkeypatch):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint
    from torch.utils.data import Dataset,DataLoader,Sampler
    from train_experiment import make_latest_checkpoint
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
    import experiments.star_encoder.train as train
    result = dict(score=.123,delta_vs_source={t:0. for t in ('denoise_25','derain','dehaze','deblur','enhance')},
        metrics={'current':{t:dict(psnr=30.,ssim=.9) for t in ('denoise_25','derain','dehaze','deblur','enhance')}})
    monkeypatch.setattr(train,'full_validation',lambda *a:copy.deepcopy(result))
    class TinyData(Dataset):
        sample_ids = [dict(de_type=t,clean_id=str(t)) for t in (1,3,4,5,6)]
        def __len__(self): return 5
        def __getitem__(self,i):
            t = self.sample_ids[i]['de_type']
            return [str(i),t],torch.rand(3,32,32,generator=torch.Generator().manual_seed(i)),torch.full((3,32,32),.5)
    class EpochSampler(Sampler):
        def set_epoch(self,epoch): self.epoch = epoch
        def __iter__(self): return iter([0,1])
        def __len__(self): return 2
    trainloader = DataLoader(TinyData(),batch_size=2,sampler=EpochSampler())
    valloader = DataLoader(TinyData(),batch_size=1)
    directory = tmp_path/'weights'
    def build(total,resume=None):
        module = experiment(tmp_path,monkeypatch,'star')
        module.hparams.study_configuration['full_validation_every'] = 2
        del module.log; del module.log_dict
        best = ModelCheckpoint(dirpath=directory,filename='best-balanced-{epoch:03d}-{val_score:.4f}',
            monitor='val_score',mode='max',save_top_k=1,auto_insert_metric_name=False,save_on_train_epoch_end=False)
        guard_best(best)
        callbacks = ([BalancedCheckpointResume(best)] if resume else [])+[best,make_latest_checkpoint(directory)]
        trainer = pl.Trainer(accelerator='cpu',devices=1,max_epochs=total,logger=False,callbacks=callbacks,
            num_sanity_val_steps=0,enable_progress_bar=False,enable_model_summary=False)
        trainer.fit(module,trainloader,valloader,ckpt_path=resume,weights_only=False if resume else None)
        return module
    build(2)
    files = list(directory.glob('best-balanced-*.ckpt'))
    assert len(files) == 1 and torch.load(files[0],weights_only=False,map_location='cpu')['epoch'] == 1
    module = build(3,str(directory/'last.ckpt'))
    assert module._optimizer_successful_steps == 3
    final = torch.load(directory/'last.ckpt',weights_only=False,map_location='cpu')
    assert final['epoch'] == 2 and final['global_step'] == 3
    assert list(directory.glob('best-balanced-*.ckpt')) == files
