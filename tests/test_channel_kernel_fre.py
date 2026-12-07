import copy
import json
from types import SimpleNamespace
import pytest
import torch
from torch import nn

from experiments.channel_kernel_fre.operators import GroupedKernel,RecoveryFre,ChannelRelation,ARMS,GROUPS
from experiments.channel_kernel_fre.model import AdaIR,MARKERS,FRE_PREFIXES,optimizer_groups,is_core,family
from experiments.channel_kernel_fre.prepare import signature,TeacherFeatures,normalized_feature_loss
from experiments.bottleneck_afem.model import AdaIR as Source


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def tiny():
    opts=dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source=Source(**opts).eval()
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f'fre{i}').para1.fill_(.2);getattr(source,f'fre{i}').para2.fill_(.02)
    return source,opts


@pytest.mark.parametrize('arm',ARMS)
@pytest.mark.parametrize('shape',[(2,8,7,9),(1,8,1,1)])
def test_shapes_identity_kernel_and_all_finite_gradients(arm,shape):
    core=GroupedKernel(8,arm)
    value,current=torch.randn(shape,requires_grad=True),torch.randn(shape)
    out=core(value,current)
    assert torch.equal(out,value)
    (out-torch.randn_like(out)).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
    assert core.kernel_generator.weight.grad.norm()>0
    assert core.gain_generator.weight.grad.norm()>0


def opened_core(arm='grouped'):
    core=GroupedKernel(8,arm)
    with torch.no_grad():
        core.kernel_generator.weight.normal_(std=.03)
        core.gain_generator.weight.normal_(std=.2)
        core.context.weight.normal_(std=.1)
    return core


def test_real_group_specificity_and_no_image_or_channel_group_leakage():
    core=opened_core();x=torch.randn(2,8,9,11);current=torch.randn_like(x)
    native=core(x,current)
    separate=torch.cat([core(x[i:i+1],current[i:i+1]) for i in range(2)])
    assert torch.allclose(native,separate,atol=2e-6)
    assert core.correction_kernels(current).std(1).mean()>0
    # Kernels depend on CURRENT, not on changed value groups.
    changed=x.clone();changed[:,2:4]+=10
    out=core(changed,current)
    assert torch.equal(out[:,:2],native[:,:2])
    assert torch.equal(out[:,4:],native[:,4:])


def test_shared_has_same_capacity_but_tied_effective_fields():
    grouped=opened_core();shared=GroupedKernel(8,'channel');shared.load_state_dict(grouped.state_dict())
    x=torch.randn(2,8,9,11)
    k=shared.correction_kernels(x)
    assert torch.equal(k,k[:,:1].expand_as(k))
    assert sum(p.numel() for p in grouped.parameters())==sum(p.numel() for p in shared.parameters())
    grouped.audit_mode='tie_groups'
    assert torch.equal(grouped(x,x),shared(x,x))


def test_identical_initial_groups_can_specialize_after_one_update():
    core=GroupedKernel(8,'grouped')
    value,current=torch.randn(2,8,9,11),torch.randn(2,8,9,11)
    core.tie_parameters_()
    before=core.correction_kernels(current)
    assert torch.equal(before,before[:,:1].expand_as(before))
    opt=torch.optim.SGD(core.parameters(),lr=.01)
    (core(value,current)-torch.randn_like(value)).square().mean().backward()
    opt.step()
    after=core.correction_kernels(current)
    assert after.std(1,unbiased=False).mean()>1e-7


def test_context_group_spectrum_spatial_interventions_and_bf16():
    core=opened_core();x=torch.randn(2,8,9,11)
    native=core(x,x)
    for mode in ('flat_groups','mean_kernel','shuffle_kernel','identity_kernel','tie_groups','no_context'):
        core.audit_mode=mode
        assert (core(x,x)-native).abs().max()>1e-6,mode
    core.audit_mode='native'
    with torch.autocast('cpu',dtype=torch.bfloat16):loss=core(x,x).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
    assert core.context.weight.grad.norm()>0


def test_channel_relation_reuses_source_but_QK_read_current_V_is_local():
    source,opts=tiny();old=source.fre3.channel_cross_agg
    mixer=ChannelRelation(old)
    assert torch.equal(mixer.q.weight,old.q.weight)
    assert torch.equal(mixer.k.weight,old.kv.weight.chunk(2)[0])
    s,v=torch.randn(2,16,9,11),torch.randn(2,16,9,11)
    native=mixer(s,v)
    mixer.audit_mode='identity_attention'
    assert torch.equal(mixer(s,v),v)
    for mode in ('uniform_attention','shuffle_attention'):
        mixer.audit_mode=mode
        assert (mixer(s,v)-native).abs().max()>1e-6
    mixer.audit_mode='native'
    assert torch.allclose(mixer(s,v),torch.cat([mixer(s[i:i+1],v[i:i+1]) for i in range(2)]),atol=2e-6)


def test_non_fre_retention_tail_parameter_reuse_and_all_active_gradients():
    source,opts=tiny();state=source.state_dict()
    for arm in ('local','grouped'):
        net=AdaIR(**opts,configuration='channel_kernel_fre_'+arm,source_state=state)
        for name,value in state.items():
            if not name.startswith(FRE_PREFIXES) or name.endswith(('.para1','.para2')):
                assert torch.equal(net.state_dict()[name],value),name
        for i in (1,2,3):
            fre,old=getattr(net,f'fre{i}'),getattr(source,f'fre{i}').channel_cross_agg
            assert torch.equal(fre.value.weight,old.kv.weight.chunk(2)[1])
            assert torch.equal(fre.readout.weight,old.project_out.weight)
            assert not hasattr(fre,'frequency_refine') and not hasattr(fre,'channel_cross_agg')
        optimizer_groups(net,5e-6,1e-5,5e-5)
        net(torch.rand(1,3,32,40)).square().mean().backward()
        assert all(p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


@pytest.mark.parametrize('amp',[False,True])
def test_exact_common_channel_grouped_initialization_and_native_family_checks(amp):
    source,opts=tiny();state=source.state_dict()
    channel=AdaIR(**opts,configuration='channel_kernel_fre_channel',source_state=state).eval()
    with torch.no_grad():
        for i in (1,2,3):
            core=getattr(channel,f'fre{i}').core
            core.kernel_generator.weight.normal_(std=.003)
    channel.tie_kernel_parameters_()
    x=torch.rand(1,3,32,40)
    for arm in ('grouped','grouped_flat'):
        net=AdaIR(**opts,configuration='channel_kernel_fre_'+arm,source_state=state).eval()
        net.load_common_preparation(channel.state_dict())
        assert sum(p.numel() for p in net.parameters())==sum(p.numel() for p in channel.parameters())
        with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp):
            assert torch.equal(channel(x),net(x))
        with pytest.raises(RuntimeError):net.load_state_dict(channel.state_dict())
    local=AdaIR(**opts,configuration='channel_kernel_fre_local',source_state=state)
    with pytest.raises(RuntimeError,match='FAMILY'):local.load_common_preparation(channel.state_dict())
    bad=copy.deepcopy(channel.state_dict());bad['fre1.core.kernel_generator.bias'][0]=1
    with pytest.raises(RuntimeError,match='tie'):channel.load_common_preparation(bad)
    assert signature(dict(arm='channel',seed=1))==signature(dict(arm='grouped',seed=1))
    assert signature(dict(arm='channel',seed=1))!=signature(dict(arm='local',seed=1))


def test_fitting_updates_new_fre_only_and_preserves_tied_fields():
    source,opts=tiny();net=AdaIR(**opts,configuration='channel_kernel_fre_channel',source_state=source.state_dict())
    net.set_neutral_gains(True);net.set_shared_kernels(True)
    for name,p in net.named_parameters():p.requires_grad_(is_core(name) and '.gain_generator.' not in name)
    capture=TeacherFeatures(source)
    try:
        with torch.no_grad():source(torch.rand(1,3,32,40))
        normalized_feature_loss(net,capture.pairs).backward()
        assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
        opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1e-4,weight_decay=0.)
        opt.step();net.tie_kernel_parameters_()
        # SAME fields in all groups; neutral gains, so family load is accepted.
        net.load_common_preparation(net.state_dict())
    finally:capture.close()


def test_budget_guard_registry_and_defaults():
    from experiments.channel_kernel_fre.run import parser,recipe
    from experiments.channel_kernel_fre import register_models
    from utils.model_factory import MODEL_MODULES
    args=parser().parse_args([])
    assert args.arms==['local','channel','grouped']
    args.batch_size=32;args.accumulate_grad_batches=1
    with pytest.raises(ValueError,match='batch8'):recipe(args,'grouped')
    register_models();assert MODEL_MODULES['cart_ablation_channel_kernel_fre_grouped']=='experiments.channel_kernel_fre.model'


@pytest.mark.parametrize('arm',('local','grouped'))
def test_synthetic_lightning_full_reporting_and_checkpoint_contract(tmp_path,monkeypatch,arm):
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader
    from experiments.channel_kernel_fre import train as training
    source,opts=tiny();state=source.state_dict()
    path=tmp_path/'source.pt';torch.save(dict(state_dict=state),path)
    epochs=5 if arm=='grouped' else 1
    cfg=dict(arm=arm,seed=1,init_ckpt=str(path),tag='smoke',epochs=epochs,
        backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,source_sha256='smoke',
        patch_size=32,train_root=str(tmp_path),lists_sha256={},code_sha256={},
        intervention_crops_per_task=1,updates_per_epoch=1)
    prepared=tmp_path/'prepared.pt'
    common=AdaIR(**opts,configuration='channel_kernel_fre_'+family(arm),source_state=state)
    torch.save(dict(state_dict={'net.'+k:v for k,v in common.state_dict().items()},
        preparation_only=True,preparation_signature=signature(cfg)),prepared)
    original_model,original_source=training.AdaIR,training.Source
    monkeypatch.setattr(training,'AdaIR',lambda **kw:original_model(**opts,**kw))
    monkeypatch.setattr(training,'Source',lambda:original_source(**opts))
    result=tmp_path/'results';result.mkdir()
    monkeypatch.setattr(training,'directories',lambda cfg:(result,tmp_path/'weights'))
    module=training.StudyExperiment(cfg,prepared)
    class Data(pl.LightningDataModule):
        start_epoch=0
        sampler=SimpleNamespace(last_iterator_epoch=0)
        def train_dataloader(self):
            return DataLoader([(['train',1,'key'],torch.rand(3,32,32),torch.rand(3,32,32))],batch_size=1)
        def val_dataloader(self):
            return DataLoader([([str(t),t,str(t)],torch.rand(3,32,32),torch.rand(3,32,32)) for t in (1,3,4,5,6)],batch_size=1)
    trainer=pl.Trainer(accelerator='cpu',devices=1,max_epochs=epochs,logger=False,enable_checkpointing=False,
        enable_progress_bar=False,enable_model_summary=False,num_sanity_val_steps=-1,default_root_dir=tmp_path)
    trainer.fit(module,datamodule=Data())
    history=json.loads((result/'history.json').read_text())
    assert len(history)==epochs and history[-1]['global_step']==epochs
    if epochs==5:
        assert len(history[-1]['interventions'])==18
        assert (result/'five_epoch_report.json').exists()
    saved={};module.on_save_checkpoint(saved);module.on_load_checkpoint(saved)
    with pytest.raises(RuntimeError):module.on_load_checkpoint(dict(saved,channel_kernel_fre_recipe_sha256='bad'))
