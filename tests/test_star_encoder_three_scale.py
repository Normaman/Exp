import copy
import inspect
import json
from pathlib import Path
import pytest
import torch
from torch import nn
from experiments.soft_tksa.model import AdaIR as Source
from experiments.star_encoder.model import AdaIR as Old
from experiments.star_encoder.operators import StarBlock
from experiments.star_encoder_three_scale.model import AdaIR
from experiments.star_encoder_three_scale.prepare import fitting_loss,check_prepared,accept_initialization
from experiments.star_encoder_three_scale.run import parser,configuration,command,checkpoint_status
from experiments.star_encoder_three_scale.train import ThreeScaleExperiment

torch.set_num_threads(2)
TINY = dict(dim=8,num_blocks=[4,6,6,1],num_refinement_blocks=1,heads=[1,2,2,4])
TARGETS = ('encoder_level1.2','encoder_level1.3','encoder_level2.4','encoder_level2.5','encoder_level3.4','encoder_level3.5')


def models():
    source = Source(configuration='soft_tksa_soft',**TINY).eval()
    student = AdaIR(**TINY).eval()
    student.load_state_dict(source.state_dict(),strict=False)
    return source,student


def test_six_whole_replacements_preserve_every_other_source_tensor_and_native_roundtrip():
    source,student = models()
    assert student.targets == TARGETS
    assert sum(isinstance(m,StarBlock) for m in student.modules()) == 6
    for name,p in source.state_dict().items():
        if not any(name.startswith(t+'.') for t in TARGETS):
            torch.testing.assert_close(p,student.state_dict()[name],atol=0,rtol=0)
    for t in TARGETS:
        assert not hasattr(student.get_submodule(t).attn,'qkv')
        torch.testing.assert_close(student.get_submodule(t).ffn.project_in.weight,
                                   source.get_submodule(t).ffn.project_in.weight,atol=0,rtol=0)
    outer = nn.Module(); outer.net = student
    clone = nn.Module(); clone.net = AdaIR(**TINY).eval()
    clone.load_state_dict(outer.state_dict())
    with torch.no_grad():
        x = torch.rand(1,3,32,48)
        torch.testing.assert_close(clone.net(x),student(x),atol=0,rtol=0)
    old = Old(configuration='star_encoder_star',**TINY)
    with pytest.raises(RuntimeError): student.load_state_dict(old.state_dict())
    state = dict(student.state_dict()); state['_star_three_scale_version'] = torch.tensor(0)
    with pytest.raises(RuntimeError): student.load_state_dict(state)


@pytest.mark.parametrize('mixed',(False,True))
def test_joint_fitting_gradients_reach_all_six_blocks_but_not_frozen_backbone(mixed):
    source,student = models(); source.requires_grad_(False); student.train()
    for name,p in student.named_parameters():
        p.requires_grad_(any(name.startswith(t+'.') for t in TARGETS))
    loss = fitting_loss(source,student,torch.rand(2,3,32,32),mixed)
    assert torch.isfinite(loss)
    loss.backward()
    for name,p in student.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(),name
        else:
            assert p.grad is None,name
    assert all(p.grad is None for p in source.parameters())
    assert all(not m._forward_hooks for net in (source,student) for m in net.modules())


def test_third_scale_only_filter_intervention_changes_actual_restoration():
    _,student = models()
    for name in TARGETS[-2:]:
        student.get_submodule(name).attn.filter.delta.data.normal_(std=.2)
        student.get_submodule(name).ffn.filter.delta.data.normal_(std=.2)
    image = torch.rand(1,3,32,48)
    with torch.no_grad():
        native = student(image)
        student.set_audit_mode('enc3:identity_filters')
        changed = student(image)
        assert not torch.equal(changed,native)
        assert all(student.get_submodule(t).audit_mode == 'native' for t in TARGETS[:4])
        student.set_audit_mode('native')
        torch.testing.assert_close(student(image),native,atol=0,rtol=0)


def test_signed_configuration_and_cli_use_same_source_and_training_budget():
    from utils.evaluation_progress import protocol_digest
    args = parser().parse_args([]); cfg = configuration(args)
    assert args.phase == 'prepare' and args.arms == ['star']
    assert cfg['targets'] == list(TARGETS) and cfg['source_epoch'] == 40
    assert cfg['prepare_max_steps'] == 2048 and cfg['denoise_sigma'] == 25
    assert cfg['family_sampling_probabilities'] == {str(t):.2 for t in (1,3,4,5,6)}
    assert cfg == json.loads(json.dumps(cfg))
    assert cfg['study_fingerprint'] == protocol_digest({k:v for k,v in cfg.items() if k != 'study_fingerprint'})
    argv = command(cfg,Path('/tmp/three.json'))
    assert argv[3] == 'experiments.star_encoder_three_scale.train'
    for key,value in [('--cart-backbone-scope','all'),('--samples-per-epoch','3072'),('--patch-size','192'),
                      ('--batch-size','2'),('--accumulate-grad-batches','4')]:
        assert argv[argv.index(key)+1] == value


def test_bounded_fitting_native_resume_and_explicit_failed_gate_acceptance(tmp_path,monkeypatch):
    import experiments.star_encoder_three_scale.prepare as preparation
    source,student = models(); frozen = copy.deepcopy(source.state_dict())
    images = [torch.rand(3,32,32) for _ in range(5)]
    with torch.no_grad(): targets = [source(x[None])[0].clamp(0,1) for x in images]
    drawn = []
    class Sampler:
        def set_epoch(self,epoch): self.epoch = epoch
        def __iter__(self): return iter(range(3072))
    class Dataset:
        sampler = Sampler()
        def __init__(self,args): pass
        def __getitem__(self,i):
            drawn.append(i); j = i%5
            return [str(j),(1,3,4,5,6)[j]],images[j],targets[j]
    def build(cfg,device):
        teacher = copy.deepcopy(source).requires_grad_(False).to(device)
        m = copy.deepcopy(student).to(device)
        for n,p in m.named_parameters(): p.requires_grad_(any(n.startswith(t+'.') for t in TARGETS))
        return teacher,m
    def probe(teacher,cfg,device):
        return [(t,str(j),images[j][None],targets[j][None],100.)
                for j,t in enumerate(('denoise_25','derain','dehaze','deblur','enhance'))]
    monkeypatch.setattr(preparation,'FiveTaskDataset',Dataset)
    monkeypatch.setattr(preparation,'build_models',build)
    monkeypatch.setattr(preparation,'probe_samples',probe)
    cfg = dict(seed=20261013,source_epoch=40,prepare_lr=1e-4,prepare_max_steps=2,prepare_check_every=1,
        init_tolerance=.15,study_fingerprint='toy',report_directory=str(tmp_path),prepare_precision='32-true')
    # Interrupt before step2: resume must restore Adam and use draw2/3, not repeat0/1.
    real_loss = preparation.fitting_loss
    calls = 0
    def interrupt(*a,**kw):
        nonlocal calls
        calls += 1
        if calls == 2: raise RuntimeError('test interruption')
        return real_loss(*a,**kw)
    monkeypatch.setattr(preparation,'fitting_loss',interrupt)
    with pytest.raises(RuntimeError,match='test interruption'):
        preparation.run(cfg,'cpu')
    drawn.clear(); monkeypatch.setattr(preparation,'fitting_loss',real_loss)
    assert preparation.run(cfg,'cpu') is None and drawn == [2,3]
    root,weight,report,rolling = preparation.paths(cfg)
    info = json.loads(report.read_text()); saved = torch.load(rolling,weights_only=False)
    assert not info['passed'] and info['fitting_updates_executed'] == saved['step'] == 2
    assert saved['optimizer']['state'] and weight.exists() and not check_prepared(cfg)
    for n,v in frozen.items():
        if not any(n.startswith(t+'.') for t in TARGETS):
            torch.testing.assert_close(saved['state_dict'][n],v,atol=0,rtol=0)
    before = report.read_bytes(); assert accept_initialization(cfg) and check_prepared(cfg)
    assert report.read_bytes() == before
    drawn.clear(); preparation.run(cfg,'cpu'); assert not drawn
    weight.write_bytes(b'bad')
    with pytest.raises(RuntimeError,match='evidence changed'): check_prepared(cfg)


def experiment(tmp_path,monkeypatch,unused=None):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    from net.model_frequency_expert_ablation import AdaIR as Official
    from experiments.star_encoder_three_scale.runtime import register
    reference = tmp_path/'official.ckpt'
    torch.save(Official(configuration='original',**TINY).state_dict(),reference)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda *a,**kw:AdaIR(**TINY))
    cfg = dict(arm='star',epochs=40,run_name='toy',source_epoch=40,source_checkpoint=str(reference),official_checkpoint=str(reference),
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
    module = ThreeScaleExperiment(**kw,study_configuration=cfg)
    module.log = lambda *a,**kw:None; module.log_dict = lambda *a,**kw:None
    return module


def test_formal_training_updates_backbone_and_six_blocks(tmp_path,monkeypatch):
    module = experiment(tmp_path,monkeypatch)
    assert len(module.net.targets) == 6
    assert all(p.requires_grad for n,p in module.net.named_parameters() if not module.net.is_permanently_frozen_parameter(n))
    loss = module.training_step((None,torch.rand(2,3,32,32),torch.rand(2,3,32,32)),0)
    loss.backward()
    assert module.net.patch_embed.proj.weight.grad.abs().sum() > 0
    for t in TARGETS:
        assert module.net.get_submodule(t).attn.filter.delta.grad.abs().sum() > 0
    opt = module.configure_optimizers()['optimizer']; module.on_before_optimizer_step(opt)
    opt.step(); module._optimizer_attempted_steps = 1
    cp = dict(hyper_parameters=copy.deepcopy(dict(module.hparams)),state_dict=module.state_dict(),global_step=1)
    module.on_save_checkpoint(cp); module.on_load_checkpoint(cp)
    assert module._optimizer_successful_steps == 1 and module.hparams.star_three_scale_version == 1


def test_lightning_full_validation_best_and_last_native_resume(tmp_path,monkeypatch):
    import test_star_encoder as prior
    monkeypatch.setattr(prior,'experiment',experiment)
    prior.test_lightning_sparse_full_validation_selection_and_native_resume(tmp_path,monkeypatch)


def test_native_checkpoint_status_requires_three_scale_version(tmp_path):
    from test_value_source_resume import snapshot
    cfg,cp,_ = snapshot(0,tmp_path)
    cfg.update(arm='star',full_validation_every=5)
    cp['hyper_parameters'].update(star_encoder_version=1,star_three_scale_version=1,study_configuration=cfg)
    cp['state_dict'].update({'net._star_encoder_arm':torch.tensor(2),'net._star_encoder_version':torch.tensor(1),
                            'net._star_three_scale_version':torch.tensor(1)})
    progress = cp['loops']['fit_loop']['epoch_loop.val_loop.batch_progress']['current']
    progress.update({k:370 for k in progress})
    torch.save(cp,tmp_path/'last.ckpt')
    assert checkpoint_status(cfg,tmp_path)[0] == tmp_path/'last.ckpt'
    cp['state_dict']['net._star_three_scale_version'] = torch.tensor(0)
    torch.save(cp,tmp_path/'last.ckpt')
    with pytest.raises(RuntimeError,match='three-scale training'): checkpoint_status(cfg,tmp_path)


def test_offline_training_entrypoint_binds_new_model_and_checks_then_restores(monkeypatch):
    from experiments.star_encoder_three_scale import train,runtime,prepare
    base = train.base
    before = base.StarEncoderExperiment,base.source_digest,base.check_prepared
    def check():
        assert base.StarEncoderExperiment is ThreeScaleExperiment
        assert base.source_digest is runtime.source_digest
        assert base.check_prepared is prepare.check_prepared
        base.register()
        assert base.VARIANTS == runtime.VARIANTS
    monkeypatch.setattr(base,'main',check)
    train.main()
    assert (base.StarEncoderExperiment,base.source_digest,base.check_prepared) == before


def test_evaluation_entrypoint_validates_identity_and_restores_protocol(tmp_path,monkeypatch):
    import sys
    import evaluate_experiment as shared
    from experiments.star_encoder_three_scale import evaluate,runtime
    _,net = models()
    cp = dict(hyper_parameters=dict(star_three_scale_version=1,
        study_configuration=dict(source_sha256=runtime.source_digest())),
        state_dict={'net.'+n:v for n,v in net.state_dict().items()})
    path = tmp_path/'last.ckpt'; torch.save(cp,path)
    monkeypatch.setattr(sys,'argv',['evaluate','--ckpt',str(path)])
    original = lambda *a:{}
    monkeypatch.setattr(shared,'evaluation_protocol',original)
    def check():
        assert shared.evaluation_protocol(None,'star')['star_three_scale_source_sha256'] == runtime.source_digest()
    monkeypatch.setattr(shared,'main',check)
    evaluate.main()
    assert shared.evaluation_protocol is original
    cp['hyper_parameters']['star_three_scale_version'] = 0; torch.save(cp,path)
    with pytest.raises(RuntimeError,match='Wrong three-scale'): evaluate.main()
