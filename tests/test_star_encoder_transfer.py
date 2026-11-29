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
from experiments.star_encoder_transfer.model import AdaIR,ARMS
from experiments.star_encoder_transfer.prepare import fitting_loss,teacher_prefix,feature_error
from experiments.star_encoder_transfer.run import parser,configuration,command,checkpoint_status
from experiments.star_encoder_transfer.train import TransferExperiment

torch.set_num_threads(2)
TINY = dict(dim=8,num_blocks=[4,6,1,1],num_refinement_blocks=1,heads=[1,2,2,4])


def states():
    source = Source(configuration='soft_tksa_soft',**TINY).eval()
    warm = Old(configuration='star_encoder_star',**TINY).eval()
    warm.load_state_dict(source.state_dict(),strict=False)
    with torch.no_grad():
        for name in warm.targets: warm.get_submodule(name).ffn.project_out.weight.add_(.01)
    return source,warm


@pytest.mark.parametrize('arm',ARMS)
def test_scope_warm_reuse_original_l1_and_strict_recursive_resume(arm):
    source,warm = states(); m = AdaIR(configuration='star_encoder_transfer_'+arm,**TINY).eval()
    m.initialize(source.state_dict(),warm.state_dict())
    count = 2 if arm.startswith('l2_') else 4
    assert len(m.targets) == count and sum(isinstance(x,StarBlock) for x in m.modules()) == count
    for name in m.targets:
        for key,p in m.get_submodule(name).state_dict().items():
            torch.testing.assert_close(p,warm.get_submodule(name).state_dict()[key],atol=0,rtol=0)
    if arm.startswith('l2_'):
        for key,p in m.encoder_level1.state_dict().items():
            torch.testing.assert_close(p,source.encoder_level1.state_dict()[key],atol=0,rtol=0)
    else:
        x = torch.rand(1,3,32,48)
        with torch.no_grad(): torch.testing.assert_close(m(x),warm(x),atol=0,rtol=0)
    outer = nn.Module(); outer.net = m
    clone = nn.Module(); clone.net = AdaIR(configuration='star_encoder_transfer_'+arm,**TINY).eval()
    clone.load_state_dict(outer.state_dict())
    x = torch.rand(1,3,32,48)
    with torch.no_grad(): torch.testing.assert_close(m(x),clone.net(x),atol=0,rtol=0)
    with pytest.raises(RuntimeError,match='initialize'): m.load_state_dict(warm.state_dict(),strict=False)
    broken = dict(m.state_dict()); broken['_star_transfer_arm'] = torch.tensor((ARMS.index(arm)+1)%4)
    with pytest.raises(RuntimeError): m.load_state_dict(broken)


@pytest.mark.parametrize('arm',ARMS)
@pytest.mark.parametrize('mixed',(False,True))
def test_fitting_gradients_update_only_replacement_blocks_and_leave_no_hooks(arm,mixed):
    source,warm = states(); source.requires_grad_(False)
    m = AdaIR(configuration='star_encoder_transfer_'+arm,**TINY).train()
    m.initialize(source.state_dict(),warm.state_dict())
    for name,p in m.named_parameters(): p.requires_grad_(any(name.startswith(t+'.') for t in m.targets))
    loss = fitting_loss(source,m,torch.rand(2,3,32,32),m.fitting_method,mixed)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in source.parameters())
    for name,p in m.named_parameters():
        if p.requires_grad: assert p.grad is not None and torch.isfinite(p.grad).all(),name
        else: assert p.grad is None,name
    for net in (m,source):
        for layer in net.modules(): assert not layer._forward_hooks


def test_later_joint_loss_reaches_earlier_block_but_local_loss_does_not():
    source,warm = states(); source.requires_grad_(False)
    m = AdaIR(configuration='star_encoder_transfer_all_joint',**TINY).eval()
    m.initialize(source.state_dict(),warm.state_dict())
    x = torch.rand(2,3,32,32); name = m.targets[-1]; reference = {}; actual = {}
    def teacher_hook(module,args,out): reference.update(inp=args[0].detach(),out=out.detach())
    def student_hook(module,args,out): actual['out'] = out
    handle = source.get_submodule(name).register_forward_hook(teacher_hook)
    with torch.no_grad(): teacher_prefix(source,x)
    handle.remove()
    handle = m.get_submodule(name).register_forward_hook(student_hook)
    m.transfer_prefix(x); handle.remove()
    first_parameter = m.get_submodule(m.targets[0]).attn.to_hidden.weight
    joint = feature_error(actual['out'],reference['out'],reference['inp'])
    grad = torch.autograd.grad(joint,first_parameter)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    local = feature_error(m.get_submodule(name)(reference['inp']),reference['out'],reference['inp'])
    assert torch.autograd.grad(local,first_parameter,allow_unused=True)[0] is None


def test_signed_recipe_roundtrip_fixed_budget_and_preparation_default():
    from experiments.star_encoder_transfer.run import inspect_warm
    args = parser().parse_args([]); info = inspect_warm(args.warm_checkpoint,args.source)
    configs = [configuration(args,a,info) for a in ARMS]
    assert args.phase == 'prepare'
    assert all(json.loads(json.dumps(c)) == c for c in configs)
    assert len({c['warm_checkpoint_sha256'] for c in configs}) == 1
    assert len({c['prepare_draw_offset'] for c in configs}) == 1
    assert all(c['prepare_max_steps'] == 2048 and c['prepare_precision'] == '32-true' for c in configs)
    cfg = configs[-1]; argv = command(cfg,Path('/tmp/transfer.json'))
    assert argv[3] == 'experiments.star_encoder_transfer.train'
    assert argv[argv.index('--cart-backbone-scope')+1] == 'all'
    assert argv[argv.index('--samples-per-epoch')+1] == '3072'
    assert 'preparation/prepared.ckpt' in argv[argv.index('--init-backbone')+1]


def experiment(tmp_path,monkeypatch,arm):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    from net.model_frequency_expert_ablation import AdaIR as Official
    reference = tmp_path/'official.ckpt'; torch.save(Official(configuration='original',**TINY).state_dict(),reference)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda *a,**kw:AdaIR(configuration='star_encoder_transfer_'+arm,**TINY))
    cfg = dict(arm=arm,epochs=40,run_name='toy',source_epoch=40,source_checkpoint=str(reference),official_checkpoint=str(reference),
        precision='bf16-mixed',lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,audit_per_task=1,
        five_task_profile='uniform_five',study_fingerprint='toy',source_sha256='toy',training_data_sha256='toy',
        official_sha256='toy',full_validation_every=5,report_directory=str(tmp_path/'reports'))
    from experiments.star_encoder_transfer.runtime import register
    register(); p = shared.build_parser(); p.add_argument('--study-config',type=Path); p.add_argument('--five-task-profile')
    args = p.parse_args(command(cfg,tmp_path/'cfg.json')[4:]); args.init_backbone = None
    mapping = dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kw = {}
    for name,param in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name == 'self': continue
        key = mapping.get(name,name)
        if hasattr(args,key): kw[name] = getattr(args,key)
        elif param.default is inspect.Parameter.empty: raise AssertionError(name)
    module = TransferExperiment(**kw,study_configuration=cfg)
    module.log = lambda *a,**kw:None; module.log_dict = lambda *a,**kw:None
    return module


@pytest.mark.parametrize('arm',ARMS)
def test_formal_restore_loss_unfreezes_active_backbone_and_preserves_native_resume(tmp_path,monkeypatch,arm):
    module = experiment(tmp_path,monkeypatch,arm)
    assert all(p.requires_grad for n,p in module.net.named_parameters() if not module.net.is_permanently_frozen_parameter(n))
    image,target = torch.rand(2,3,32,32),torch.rand(2,3,32,32)
    loss = module.training_step((None,image,target),0); loss.backward()
    assert module.net.patch_embed.proj.weight.grad.abs().sum() > 0
    opt = module.configure_optimizers()['optimizer']; module.on_before_optimizer_step(opt)
    opt.step(); module._optimizer_attempted_steps = 1
    cp = dict(hyper_parameters=copy.deepcopy(dict(module.hparams)),state_dict=module.state_dict(),global_step=1)
    module.on_save_checkpoint(cp); module.on_load_checkpoint(cp)
    assert module._optimizer_successful_steps == 1 and module.hparams.star_transfer_version == 1


def test_native_transfer_checkpoint_selector_checks_actual_version_and_epoch(tmp_path):
    from test_value_source_resume import snapshot
    cfg,cp,_ = snapshot(0,tmp_path); cfg.update(arm='l2_joint',full_validation_every=5)
    cp['hyper_parameters'].update(star_transfer_version=1,study_configuration=cfg)
    cp['state_dict'].update({'net._star_transfer_arm':torch.tensor(3),'net._star_transfer_version':torch.tensor(1)})
    progress = cp['loops']['fit_loop']['epoch_loop.val_loop.batch_progress']['current']
    progress.update({k:370 for k in progress}); torch.save(cp,tmp_path/'last.ckpt')
    assert checkpoint_status(cfg,tmp_path)[0] == tmp_path/'last.ckpt'
    cp['global_step'] -= 1; torch.save(cp,tmp_path/'last.ckpt')
    with pytest.raises(RuntimeError,match='complete finite'): checkpoint_status(cfg,tmp_path)


@pytest.mark.parametrize('arm',('all_joint','l2_joint','all_local','l2_local'))
def test_fixed_extra_budget_resumes_without_replaying_old_draws_or_touching_source(tmp_path,monkeypatch,arm):
    import experiments.star_encoder_transfer.prepare as preparation
    source,warm = states(); source.eval()
    images = [torch.rand(3,32,32) for _ in range(5)]
    with torch.no_grad(): targets = [(source(x[None])[0].clamp(0,1)+.0001).clamp(0,1) for x in images]
    drawn = []
    class FakeSampler:
        def set_epoch(self,epoch): self.epoch = epoch
        def __iter__(self): return iter(range(3072))
    class FakeDataset:
        sample_ids = [dict(de_type=t,clean_id=f'transfer-{t}.png') for t in (1,3,4,5,6)]
        sampler = FakeSampler()
        def __init__(self,args): self.split = args.dataset_split
        def __getitem__(self,i):
            if self.split == 'train': drawn.append(i)
            j = i%5
            return [str(j),self.sample_ids[j]['de_type']],images[j],targets[j]
    def models(cfg,device):
        teacher = copy.deepcopy(source).requires_grad_(False).to(device)
        model = AdaIR(configuration='star_encoder_transfer_'+arm,**TINY).to(device)
        model.initialize(source.state_dict(),warm.state_dict())
        for name,p in model.named_parameters(): p.requires_grad_(any(name.startswith(t+'.') for t in model.targets))
        return teacher,model
    monkeypatch.setattr(preparation,'build_models',models)
    monkeypatch.setattr(preparation,'FiveTaskDataset',FakeDataset)
    cfg = dict(arm=arm,seed=20261013,source_epoch=40,prepare_per_task=1,prepare_lr=1e-4,
        prepare_max_steps=2,prepare_check_every=1,init_tolerance=.0001,study_fingerprint='test',
        report_directory=str(tmp_path/'reports'/arm),prepare_precision='32-true',prepare_draw_offset=2048,
        warm_best_step=1920,fitting_method=arm.rsplit('_',1)[1])
    assert preparation.run(cfg,'cpu') is None
    assert drawn == [1024,1025,1026,1027]
    root,weight,report,rolling = preparation.paths(cfg)
    info = json.loads(report.read_text())
    assert info['fitting_updates_executed'] == 2 and not info['passed'] and not weight.exists()
    saved = torch.load(rolling,map_location='cpu',weights_only=False)
    assert saved['step'] == 2 and saved['optimizer']['state']
    for name,p in source.state_dict().items():
        if not any(name.startswith(t+'.') for t in warm.targets):
            torch.testing.assert_close(saved['state_dict'][name],p,atol=0,rtol=0)
    if arm.startswith('l2_'):
        for name,p in source.encoder_level1.state_dict().items():
            torch.testing.assert_close(saved['state_dict']['encoder_level1.'+name],p,atol=0,rtol=0)
    original = rolling.read_bytes(); drawn.clear()
    assert preparation.run(cfg,'cpu') is None
    assert not drawn and rolling.read_bytes() == original


def test_transfer_model_lightning_full_validation_selection_and_native_resume(tmp_path,monkeypatch):
    # Exercise the inherited real Lightning path with the L2-only native model,
    # including an epoch without fresh selection metrics after resuming.
    import test_star_encoder as prior
    monkeypatch.setattr(prior,'experiment',lambda path,mp,unused:experiment(path,mp,'l2_joint'))
    prior.test_lightning_sparse_full_validation_selection_and_native_resume(tmp_path,monkeypatch)
