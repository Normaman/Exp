import copy
import json
from types import SimpleNamespace
import pytest
import torch
from torch import nn

from experiments.afem_fre_replace.operators import KernelRecovery,RecoveryFre,ARMS,AUDITS
from experiments.afem_fre_replace.model import AdaIR,MARKERS,FRE_PREFIXES,optimizer_groups,is_core
from experiments.afem_fre_replace.prepare import signature,TeacherFeatures,normalized_feature_loss
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.bottleneck_afem.operators import IdentityAdaptiveFrequency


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
            getattr(source,f'fre{i}').para1.fill_(.2)
            getattr(source,f'fre{i}').para2.fill_(.02)
    return source,opts


@pytest.mark.parametrize('arm',ARMS)
@pytest.mark.parametrize('shape',[(2,8,7,9),(1,8,1,1),(1,8,3,11)])
def test_identity_initial_kernel_shapes_and_full_gradients(arm,shape):
    core=KernelRecovery(8,arm)
    x=torch.randn(shape,requires_grad=True)
    out=core(x)
    assert torch.equal(out,x)
    (out-torch.randn_like(out)).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
    assert core.kernel_generator.weight.grad.norm()>0
    assert core.gain_generator.weight.grad.norm()>0


def test_spectral_matches_existing_afem_not_a_new_operator_claim():
    old=IdentityAdaptiveFrequency(8);new=KernelRecovery(8,'spectral')
    with torch.no_grad():
        old.kernel_generator.weight.normal_(std=.03)
        old.gain_generator.weight.normal_(std=.2)
    new.load_state_dict(old.state_dict(),strict=True)
    x=torch.randn(2,8,9,13)
    assert torch.equal(new(x),old(x))


def test_same_capacity_common_neutral_function_and_actual_spectral_difference():
    dynamic=KernelRecovery(8,'dynamic');spectral=KernelRecovery(8,'spectral')
    with torch.no_grad():
        dynamic.kernel_generator.weight.normal_(std=.03)
        dynamic.gain_generator.weight.normal_(std=.2)
    spectral.load_state_dict(dynamic.state_dict())
    x=torch.randn(2,8,9,13)
    assert sum(p.numel() for p in dynamic.parameters())==sum(p.numel() for p in spectral.parameters())
    assert (dynamic(x)-spectral(x)).abs().max()>1e-4
    spectral.audit_mode='flat_groups'
    assert torch.equal(spectral(x),dynamic(x))
    spectral.audit_mode='native'
    for core in (dynamic,spectral):core.neutral_gains=True
    assert torch.equal(spectral(x),dynamic(x))


def test_kernel_interventions_and_no_batch_mix_bf16():
    core=KernelRecovery(8,'spectral')
    with torch.no_grad():
        core.kernel_generator.weight.normal_(std=.02)
        core.gain_generator.weight.normal_(std=.1)
    x=torch.randn(2,8,9,13)
    native=core(x)
    assert torch.allclose(native,torch.cat([core(z[None]) for z in x]),atol=2e-6)
    for mode in ('flat_groups','mean_kernel','shuffle_kernel','identity_kernel'):
        core.audit_mode=mode
        assert (core(x)-native).abs().max()>1e-6,mode
    core.audit_mode='native'
    with torch.autocast('cpu',dtype=torch.bfloat16):out=core(x)
    out.square().mean().backward()
    assert torch.isfinite(out).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())


def test_complete_fre_only_retention_pairing_and_native_guards():
    source,opts=tiny();state=copy.deepcopy(source.state_dict())
    torch.manual_seed(4);dynamic=AdaIR(**opts,configuration='afem_fre_replace_dynamic',source_state=state)
    # Emulate a nontrivial FITTED function, still with neutral gain outputs.
    with torch.no_grad():
        dynamic.fre1.core.kernel_generator.weight.normal_(std=.001)
        dynamic.fre2.readout.weight.add_(torch.randn_like(dynamic.fre2.readout.weight)*.001)
    spectral=AdaIR(**opts,configuration='afem_fre_replace_spectral',source_state=state)
    spectral.load_common_preparation(dynamic.state_dict())
    for name,value in state.items():
        if not name.startswith(FRE_PREFIXES) or name.endswith(('.para1','.para2')):
            assert torch.equal(spectral.state_dict()[name],value),name
    for i in (1,2,3):
        fre=getattr(spectral,f'fre{i}')
        assert set(fre._modules)=={'value','core','readout'}
        assert not hasattr(fre,'frequency_refine') and not hasattr(fre,'channel_cross_agg')
    x=torch.rand(1,3,32,40)
    for amp in (False,True):
        with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp):
            assert torch.equal(dynamic(x),spectral(x))
    optimizer_groups(spectral,5e-6,1e-5,5e-5)
    spectral(x).square().mean().backward()
    assert all(p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() for p in spectral.parameters())
    spectral.set_intervention('bypass_fre',levels=(2,))
    assert spectral.fre2.core.audit_mode=='bypass_fre' and spectral.fre1.core.audit_mode=='native'
    with pytest.raises(RuntimeError):spectral.load_state_dict(dynamic.state_dict())
    bad=copy.deepcopy(dynamic.state_dict());bad['fre1.core.gain_generator.bias'].fill_(.1)
    with pytest.raises(RuntimeError,match='exactly zero'):spectral.load_common_preparation(bad)
    assert signature(dict(arm='dynamic',seed=1))==signature(dict(arm='spectral',seed=1))


def test_teacher_fits_full_outputs_not_scales_or_carrier():
    source,opts=tiny();net=AdaIR(**opts,source_state=source.state_dict())
    net.set_neutral_gains(True)
    for name,p in net.named_parameters():p.requires_grad_(is_core(name) and '.gain_generator.' not in name)
    capture=TeacherFeatures(source)
    try:
        with torch.no_grad():source(torch.rand(1,3,32,40))
        normalized_feature_loss(net,capture.pairs).backward()
        assert all(p.grad is None for name,p in net.named_parameters() if not p.requires_grad)
        assert net.fre1.readout.weight.grad.norm()>0
        assert net.fre1.core.kernel_generator.weight.grad.norm()>0
    finally:capture.close()


def test_budget_guard_and_opt_in_registry():
    from experiments.afem_fre_replace.run import parser,recipe
    from experiments.afem_fre_replace import register_models
    from utils.model_factory import MODEL_MODULES
    args=parser().parse_args(['--batch-size','32','--accumulate-grad-batches','1'])
    with pytest.raises(ValueError,match='batch8'):recipe(args,'spectral')
    register_models()
    assert MODEL_MODULES['cart_ablation_afem_fre_replace_spectral']=='experiments.afem_fre_replace.model'


@pytest.mark.parametrize('arm',ARMS)
def test_synthetic_lightning_reporting_resume_contract(tmp_path,monkeypatch,arm):
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader
    from experiments.afem_fre_replace import train as training
    source,opts=tiny();state=source.state_dict()
    source_path=tmp_path/'source.pt';torch.save(dict(state_dict=state),source_path)
    epochs=5 if arm=='spectral' else 1
    cfg=dict(arm=arm,seed=1,init_ckpt=str(source_path),tag='smoke',epochs=epochs,
        backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,source_sha256='smoke',
        patch_size=32,train_root=str(tmp_path),lists_sha256={},code_sha256={},
        intervention_crops_per_task=1,updates_per_epoch=1)
    prepared=tmp_path/'prepared.pt'
    common=AdaIR(**opts,configuration='afem_fre_replace_dynamic',source_state=state)
    torch.save(dict(state_dict={'net.'+k:v for k,v in common.state_dict().items()},
        preparation_only=True,preparation_signature=signature(cfg)),prepared)
    orig_model,orig_source=training.AdaIR,training.Source
    monkeypatch.setattr(training,'AdaIR',lambda **kwargs:orig_model(**opts,**kwargs))
    monkeypatch.setattr(training,'Source',lambda:orig_source(**opts))
    results=tmp_path/'results';results.mkdir()
    monkeypatch.setattr(training,'directories',lambda cfg:(results,tmp_path/'weights'))
    module=training.StudyExperiment(cfg,prepared)
    class Data(pl.LightningDataModule):
        start_epoch=0
        sampler=SimpleNamespace(last_iterator_epoch=0)
        def train_dataloader(self):
            return DataLoader([(['train',1,'key'],torch.rand(3,32,32),torch.rand(3,32,32))],batch_size=1)
        def val_dataloader(self):
            return DataLoader([([str(t),t,str(t)],torch.rand(3,32,32),torch.rand(3,32,32)) for t in (1,3,4,5,6)],batch_size=1)
    trainer=pl.Trainer(accelerator='cpu',devices=1,max_epochs=epochs,logger=False,
        enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,
        num_sanity_val_steps=-1,default_root_dir=tmp_path)
    trainer.fit(module,datamodule=Data())
    assert json.loads((results/'initial_scale_audit.json').read_text())['status']=='passed'
    history=json.loads((results/'history.json').read_text())
    assert len(history)==epochs and history[-1]['global_step']==epochs
    if epochs==5:
        assert len(history[-1]['interventions'])==8
        assert (results/'five_epoch_report.json').exists()
    saved={};module.on_save_checkpoint(saved);module.on_load_checkpoint(saved)
    with pytest.raises(RuntimeError):module.on_load_checkpoint(dict(saved,afem_fre_replace_recipe_sha256='wrong'))
