import copy
import inspect
import json
from pathlib import Path
import pytest
import torch
from torch import nn
from experiments.star_encoder_transfer.model import AdaIR as Selected
from experiments.star_encoder.operators import StarBlock, FilterFeedForward
from experiments.e2_star_expansion.model import AdaIR, ARMS
from experiments.e2_star_expansion.prepare import fitting_loss, check_prepared, accept_initialization
from experiments.e2_star_expansion.run import parser, configuration, command, checkpoint_status
from experiments.e2_star_expansion.train import ExpansionExperiment

torch.set_num_threads(2)
TINY = dict(dim=8,num_blocks=[4,6,1,1],num_refinement_blocks=1,heads=[1,2,2,4])


def models(arm):
    source = Selected(configuration='star_encoder_transfer_l2_joint',**TINY).eval()
    # Distinguishable trained filters in the two existing blocks must survive.
    for name in source.targets:
        source.get_submodule(name).ffn.filter.delta.data.normal_(std=.02)
    student = AdaIR(configuration='e2_star_expansion_'+arm,**TINY).eval()
    student.initialize_from_selected(source.state_dict())
    return source,student


@pytest.mark.parametrize('arm',ARMS)
def test_scope_preserved_weights_and_strict_native_roundtrip(arm):
    source,student = models(arm)
    assert student.extension_targets == tuple(f'encoder_level2.{i}' for i in range(4))
    assert sum(isinstance(m,StarBlock) for m in student.modules()) == (6 if arm == 'full' else 2)
    assert sum(isinstance(m,FilterFeedForward) for m in student.modules()) == (2 if arm == 'baseline' else 6)
    for name,p in source.state_dict().items():
        skipped = arm == 'full' and any(name.startswith(t+'.attn.') for t in student.extension_targets)
        if not skipped:
            torch.testing.assert_close(student.state_dict()[name],p,atol=0,rtol=0)
    outer = nn.Module(); outer.net = student
    clone = nn.Module(); clone.net = AdaIR(configuration='e2_star_expansion_'+arm,**TINY)
    clone.load_state_dict(outer.state_dict())
    clone.net.eval(); x = torch.rand(1,3,32,48)
    with torch.no_grad():
        torch.testing.assert_close(student(x),clone.net(x),atol=0,rtol=0)
        if arm != 'full':
            torch.testing.assert_close(student(x),source(x),atol=0,rtol=0)
    state = dict(student.state_dict()); state['_e2_expansion_version'] = torch.tensor(0)
    with pytest.raises(RuntimeError,match='arm/version'): student.load_state_dict(state)
    with pytest.raises(RuntimeError,match='Native expansion'): student.load_state_dict(source.state_dict(),strict=False)
    damaged = dict(source.state_dict()); damaged.pop('output.weight')
    with pytest.raises(RuntimeError,match='complete selected'): student.initialize_from_selected(damaged)


@pytest.mark.parametrize('mixed',[False,True])
def test_full_joint_fitting_only_new_blocks_have_gradients(mixed):
    teacher,student = models('full'); teacher.requires_grad_(False); student.train()
    for name,p in student.named_parameters():
        p.requires_grad_(any(name.startswith(n) for n in student.extension_prefixes))
    loss = fitting_loss(teacher,student,torch.rand(2,3,32,32),'joint',mixed)
    assert torch.isfinite(loss); loss.backward()
    for name,p in student.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(),name
        else:
            assert p.grad is None,name
    assert all(not m._forward_hooks for model in (teacher,student) for m in model.modules())


def test_dffn_extra_filters_learn_and_obey_stage_interventions():
    _,student = models('dffn'); x = torch.rand(2,3,32,32)
    student.train(); student(x).square().mean().backward()
    for name in student.extension_targets:
        layer = student.get_submodule(name+'.ffn.filter')
        assert layer.delta.grad.abs().sum() > 0
        layer.delta.data.normal_(std=.2)
    student.eval()
    with torch.no_grad():
        native = student(x)
        student.set_audit_mode('enc1:identity_filters')
        torch.testing.assert_close(student(x),native,atol=0,rtol=0)
        student.set_audit_mode('enc2:identity_filters')
        assert not torch.equal(student(x),native)
        student.set_audit_mode('native')
        torch.testing.assert_close(student(x),native,atol=0,rtol=0)


def test_real_source_recipe_and_offline_command():
    args = parser().parse_args([]); cfg = configuration(args,'dffn')
    assert args.arms == ['full','dffn'] and args.epochs == 40
    assert cfg['source_completed_epochs'] == 25 and cfg['parent_sampler_offset'] == 40
    assert cfg['source_epoch'] == 65 and cfg['denoise_sigma'] == 25
    assert cfg['samples_per_epoch'] == 3072 and cfg['updates_per_epoch'] == 384
    assert cfg == json.loads(json.dumps(cfg))
    from utils.evaluation_progress import protocol_digest
    assert cfg['study_fingerprint'] == protocol_digest({k:v for k,v in cfg.items() if k != 'study_fingerprint'})
    argv = command(cfg,Path('/tmp/test.json'))
    assert argv[3] == 'experiments.e2_star_expansion.train'
    assert argv[argv.index('--cart-backbone-scope')+1] == 'all'
    assert argv[argv.index('--init-backbone')+1].endswith('dffn/preparation/prepared.ckpt')


def test_bounded_fitting_resume_and_explicit_acceptance(tmp_path,monkeypatch):
    from experiments.e2_star_expansion import prepare as preparation
    source,student = models('full')
    original = copy.deepcopy(source.state_dict())
    images = [torch.rand(3,32,32) for _ in range(5)]; targets = images
    drawn = []
    class Sampler:
        def set_epoch(self,epoch): self.epoch = epoch
        def __iter__(self): return iter(range(3072))
    class Dataset:
        sampler = Sampler()
        def __init__(self,args): pass
        def __getitem__(self,i):
            drawn.append(i); return [str(i),(1,3,4,5,6)[i%5]],images[i%5],targets[i%5]
    def build(cfg,device):
        teacher = copy.deepcopy(source).requires_grad_(False).to(device)
        model = copy.deepcopy(student).to(device)
        for name,p in model.named_parameters():
            p.requires_grad_(any(name.startswith(n) for n in model.extension_prefixes))
        return teacher,model
    def probe(teacher,cfg,device):
        return [(t,str(j),images[j][None],targets[j][None],100.)
                for j,t in enumerate(('denoise_25','derain','dehaze','deblur','enhance'))]
    monkeypatch.setattr(preparation,'FiveTaskDataset',Dataset)
    monkeypatch.setattr(preparation,'build_models',build)
    monkeypatch.setattr(preparation,'probe_samples',probe)
    cfg = dict(arm='full',seed=20261013,source_epoch=65,prepare_lr=1e-4,prepare_max_steps=2,
        prepare_check_every=1,init_tolerance=.15,study_fingerprint='toy',report_directory=str(tmp_path),prepare_precision='32-true')
    original_loss = preparation.fitting_loss; calls = 0
    def interrupt(*a,**kw):
        nonlocal calls
        calls += 1
        if calls == 2: raise RuntimeError('test interruption')
        return original_loss(*a,**kw)
    monkeypatch.setattr(preparation,'fitting_loss',interrupt)
    with pytest.raises(RuntimeError,match='test interruption'): preparation.run(cfg,'cpu')
    drawn.clear(); monkeypatch.setattr(preparation,'fitting_loss',original_loss)
    assert preparation.run(cfg,'cpu') is None and drawn == [2,3]
    root,weight,report,rolling = preparation.paths(cfg)
    info = json.loads(report.read_text()); saved = torch.load(rolling,weights_only=False)
    assert info['fitting_updates_executed'] == saved['step'] == 2
    assert not info['passed'] and not check_prepared(cfg)
    assert saved['optimizer']['state'] and saved['changed_state'] and saved['rng']
    assert all(n.startswith(tuple(student.extension_prefixes)) for n in saved['changed_state'])
    before = report.read_bytes(); assert accept_initialization(cfg) and check_prepared(cfg)
    assert before == report.read_bytes()
    drawn.clear(); preparation.run(cfg,'cpu'); assert drawn == []
    # The original source network itself was never modified by preparation.
    for name,p in source.state_dict().items(): torch.testing.assert_close(p,original[name],atol=0,rtol=0)


@pytest.mark.parametrize('arm',['baseline','dffn'])
def test_function_preserving_arms_skip_fitting(tmp_path,monkeypatch,arm):
    from experiments.e2_star_expansion import prepare as preparation
    source,student = models(arm)
    monkeypatch.setattr(preparation,'build_models',lambda *a:(source,student))
    monkeypatch.setattr(preparation,'probe_samples',lambda *a:[])
    monkeypatch.setattr(preparation,'audit',lambda *a:dict(passed=True,task_delta_psnr={},worst_task_delta=0))
    monkeypatch.setattr(preparation,'fitting_loss',lambda *a:pytest.fail('Must not fit'))
    cfg = dict(arm=arm,seed=20261013,prepare_precision='32-true',study_fingerprint=arm,
               report_directory=str(tmp_path),init_tolerance=.15)
    assert preparation.run(cfg,'cpu').is_file()
    info = json.loads(preparation.paths(cfg)[2].read_text())
    assert info['fitting_updates_executed'] == 0 and check_prepared(cfg)


def experiment(tmp_path,monkeypatch,arm):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    from net.model_frequency_expert_ablation import AdaIR as Official
    from experiments.e2_star_expansion.runtime import register
    register()
    reference = tmp_path/'official.ckpt'
    torch.save(Official(configuration='original',**TINY).state_dict(),reference)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda *a,**kw:AdaIR(configuration='e2_star_expansion_'+arm,**TINY))
    cfg = dict(arm=arm,epochs=40,run_name='toy',source_epoch=65,source_checkpoint=str(reference),official_checkpoint=str(reference),
        precision='bf16-mixed',lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,audit_per_task=1,
        five_task_profile='uniform_five',study_fingerprint='toy',source_sha256='toy',training_data_sha256='toy',
        official_sha256='toy',full_validation_every=5,report_directory=str(tmp_path/'reports'))
    p = shared.build_parser(); p.add_argument('--study-config',type=Path); p.add_argument('--five-task-profile')
    args = p.parse_args(command(cfg,tmp_path/'cfg.json')[4:]); args.init_backbone = None
    mapping = dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kw = {}
    for name,param in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name == 'self': continue
        key = mapping.get(name,name)
        if hasattr(args,key): kw[name] = getattr(args,key)
        elif param.default is inspect.Parameter.empty: raise AssertionError(name)
    module = ExpansionExperiment(**kw,study_configuration=cfg)
    module.log = lambda *a,**kw:None; module.log_dict = lambda *a,**kw:None
    return module


@pytest.mark.parametrize('arm',ARMS)
def test_formal_training_all_active_weights_and_optimizers(tmp_path,monkeypatch,arm):
    module = experiment(tmp_path,monkeypatch,arm)
    assert all(p.requires_grad for n,p in module.net.named_parameters() if not module.net.is_permanently_frozen_parameter(n))
    loss = module.training_step((None,torch.rand(2,3,32,32),torch.rand(2,3,32,32)),0)
    loss.backward()
    assert module.net.patch_embed.proj.weight.grad.abs().sum() > 0
    opt = module.configure_optimizers()['optimizer']; module.on_before_optimizer_step(opt)
    assert {g['name']:g['lr'] for g in opt.param_groups} == dict(frequency_shared=5e-6,new_modules=5e-5,main_backbone=2e-6)
    opt.step(); module._optimizer_attempted_steps = 1
    cp = dict(hyper_parameters=copy.deepcopy(dict(module.hparams)),state_dict=module.state_dict(),global_step=1)
    module.on_save_checkpoint(cp); module.on_load_checkpoint(cp)
    assert module._optimizer_successful_steps == 1


def test_native_checkpoint_status_checks_arm_and_progress(tmp_path):
    from test_value_source_resume import snapshot
    from experiments.e2_star_expansion.runtime import VARIANTS
    cfg,cp,_ = snapshot(0,tmp_path)
    cfg.update(arm='dffn',full_validation_every=5)
    cp['hyper_parameters'].update(e2_expansion_version=1,model_variant=VARIANTS['dffn'],study_configuration=cfg)
    cp['state_dict'].update({'net._e2_expansion_arm':torch.tensor(2),'net._e2_expansion_version':torch.tensor(1)})
    progress = cp['loops']['fit_loop']['epoch_loop.val_loop.batch_progress']['current']
    progress.update({k:370 for k in progress})
    torch.save(cp,tmp_path/'last.ckpt')
    assert checkpoint_status(cfg,tmp_path) == (tmp_path/'last.ckpt',False)
    cp['state_dict']['net._e2_expansion_arm'] = torch.tensor(1); torch.save(cp,tmp_path/'last.ckpt')
    with pytest.raises(RuntimeError,match='arm/version'): checkpoint_status(cfg,tmp_path)


def test_training_wrapper_binds_and_restores_new_components(monkeypatch):
    from experiments.e2_star_expansion import train,runtime,prepare,validation
    base = train.base
    previous = base.StarEncoderExperiment,base.full_validation,base.check_prepared
    def check():
        assert base.StarEncoderExperiment is ExpansionExperiment
        assert base.full_validation is validation.full_validation
        assert base.check_prepared is prepare.check_prepared
        assert base.VARIANTS == runtime.VARIANTS
        base.register()
    monkeypatch.setattr(base,'main',check)
    train.main()
    assert (base.StarEncoderExperiment,base.full_validation,base.check_prepared) == previous


def test_validation_uses_selected_source_and_restores_loader(monkeypatch):
    from experiments.e2_star_expansion import validation
    old = validation.shared.Source
    def check(*a):
        model = validation.shared.Source(configuration='soft_tksa_soft')
        assert isinstance(model,Selected) and model.transfer_arm == 'l2_joint'
        return 'ok'
    monkeypatch.setattr(validation.shared,'full_validation',check)
    assert validation.full_validation(None,None,{}) == 'ok'
    assert validation.shared.Source is old


def test_lightning_best_selection_last_and_native_resume(tmp_path,monkeypatch):
    import test_star_encoder as prior
    monkeypatch.setattr(prior,'experiment',lambda path,patch,unused:experiment(path,patch,'dffn'))
    prior.test_lightning_sparse_full_validation_selection_and_native_resume(tmp_path,monkeypatch)


def test_full_image_validation_caches_selected_donor_not_soft_only(tmp_path,monkeypatch):
    from experiments.e2_star_expansion import validation
    source,net = models('baseline')
    file = tmp_path/'selected.ckpt'; torch.save(source.state_dict(),file)
    class FakeFull:
        sample_ids = [dict(de_type=t,clean_id=f'full-{t}.png') for t in (1,3,4,5,6)]
        def __init__(self,args): pass
        def __getitem__(self,index):
            t = self.sample_ids[index]['de_type']
            return [str(t),t],torch.full((3,48,64),.2),torch.full((3,48,64),.6)
    monkeypatch.setattr(validation.shared,'FullValidationDataset',FakeFull)
    monkeypatch.setattr(validation,'SelectedEncoder',lambda **kw:Selected(**kw,**TINY))
    cfg = dict(seed=20261013,source_epoch=65,source_checkpoint=str(file),source_checkpoint_sha256='selected',
        official_sha256='official',training_data_sha256='data',report_directory=str(tmp_path/'reports/baseline'))
    result = validation.full_validation(net,source,cfg)
    assert result['score'] == 0 and all(v == 0 for v in result['delta_vs_source'].values())
    assert len(result['records']) == 5
    monkeypatch.setattr(validation,'SelectedEncoder',lambda **kw:pytest.fail('Cache should reuse selected reference'))
    assert validation.full_validation(net,source,cfg)['metrics'] == result['metrics']


def test_evaluation_entrypoint_rejects_wrong_checkpoint_and_restores_protocol(tmp_path,monkeypatch):
    import sys
    import evaluate_experiment as shared
    from experiments.e2_star_expansion import evaluate,runtime
    cp = dict(hyper_parameters=dict(e2_expansion_version=1,model_variant=runtime.VARIANTS['dffn'],
        study_configuration=dict(arm='dffn',source_sha256=runtime.source_digest())))
    path = tmp_path/'last.ckpt'; torch.save(cp,path)
    monkeypatch.setattr(sys,'argv',['evaluate','--ckpt',str(path)])
    original = lambda *a:{}
    monkeypatch.setattr(shared,'evaluation_protocol',original)
    def check():
        assert shared.evaluation_protocol(None,'dffn')['e2_expansion_source_sha256'] == runtime.source_digest()
    monkeypatch.setattr(shared,'main',check)
    evaluate.main(); assert shared.evaluation_protocol is original
    cp['hyper_parameters']['model_variant'] = runtime.VARIANTS['full']; torch.save(cp,path)
    with pytest.raises(RuntimeError,match='Wrong expansion'): evaluate.main()
