import copy

import pytest
import torch
from torch import nn

from experiments.csa_fre.operators import ARMS,AUDITS,SpatialCrossBandRefine
from experiments.csa_fre.model import AdaIR,MARKERS,is_core,optimizer_groups,initialization_record
from experiments.bottleneck_afem.model import AdaIR as Source


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def inputs(shape=(2,8,9,11)):
    return [torch.randn(shape,requires_grad=True) for _ in range(3)]


def apply(core,values):
    low,high,current=values
    return core.forward_with_context(low,high,restoration=current)


@pytest.mark.parametrize('arm',ARMS)
@pytest.mark.parametrize('shape',[(2,8,9,11),(1,8,1,1),(1,8,2,7)])
def test_shape_padding_and_zero_attention(arm,shape):
    core=SpatialCrossBandRefine(8,arm)
    values=inputs(shape)
    output=apply(core,values)
    assert output.shape==shape and torch.isfinite(output).all()
    assert torch.equal(output,core.base(*values))
    tokens,shape=core.partition(values[0])
    assert torch.equal(core.unpartition(tokens,shape),values[0])
    # Any normalized attention over valid all-one values must remain one,
    # including tiny/partial windows. Padding must not dilute values.
    q,k=[torch.randn(values[0].shape[0],core.inner,*values[0].shape[-2:]) for _ in range(2)]
    message,_=core.attend(q,k,torch.ones_like(q),0)
    assert torch.allclose(message,torch.ones_like(message),atol=2e-6)


def opened(arm='decomposed'):
    torch.manual_seed(17)
    core=SpatialCrossBandRefine(8,arm)
    with torch.no_grad():
        core.exchange_readout.weight.normal_(std=.1)
    return core


def test_all_interventions_act_and_head_parts_add_up():
    core=opened();values=inputs()
    native=apply(core,values)
    changed={}
    for mode in AUDITS[1:]:
        core.audit=mode;changed[mode]=apply(core,values)
        assert torch.isfinite(changed[mode]).all(),mode
        assert (changed[mode]-native).abs().max()>1e-7,mode
    base=core.base(*values)
    assert torch.equal(changed['off'],base)
    assert torch.allclose(changed['no_shared']+changed['no_local']-base,native,atol=2e-6)
    control=SpatialCrossBandRefine(8,'window')
    control.load_state_dict(core.state_dict(),strict=True)
    assert torch.equal(apply(control,values),changed['window_attention'])
    assert sum(p.numel() for p in core.parameters())==sum(p.numel() for p in control.parameters())


def test_shared_relation_is_per_image_not_batch_and_masks_padding():
    core=opened()
    values=inputs()
    together=apply(core,values)
    apart=torch.cat([apply(core,[x[i:i+1] for x in values]) for i in range(2)])
    assert torch.allclose(together,apart,atol=2e-6)
    valid=torch.ones(1,3,16,dtype=torch.bool)
    scores=torch.randn(2,3,4,16,16)
    _,mean,difference,_=core.relation_logits(scores,valid)
    assert torch.allclose(mean,scores.mean(1,keepdim=True))
    assert difference.mean(1).abs().max()<2e-7


@pytest.mark.parametrize('arm',ARMS)
def test_first_and_second_update_gradient_coverage(arm):
    core=SpatialCrossBandRefine(8,arm);values=inputs()
    opt=torch.optim.AdamW(core.parameters(),lr=1e-3)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        output=apply(core,values)
        (output-torch.randn_like(output)).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
        assert core.exchange_readout.weight.grad.norm()>0
        if step:
            assert core.low_matching[0].weight.grad.norm()>0
            assert core.high_matching[0].weight.grad.norm()>0
            assert core.low_value.weight.grad.norm()>0
            assert core.high_value.weight.grad.norm()>0
            assert core.log_temperature.grad.norm()>0
        opt.step()


@pytest.mark.parametrize('arm',ARMS)
def test_bf16_forward_backward(arm):
    core=opened(arm);values=inputs()
    with torch.autocast('cpu',dtype=torch.bfloat16):
        output=apply(core,values);loss=output.float().square().mean()
    loss.backward()
    assert torch.isfinite(output).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())


def test_actual_spatial_values_are_aggregated_and_band_identity_matters():
    core=opened();values=inputs()
    captured=[]
    handle=core.high_value.register_forward_hook(lambda m,i,o:captured.append(o))
    try:
        native=apply(core,values)
        grad=torch.autograd.grad(native.square().mean(),captured[-1],retain_graph=True)[0]
        assert grad.norm()>0
        core.audit='no_cross'
        assert (native-apply(core,values)).norm()>0
    finally:
        handle.remove()


def tiny():
    opts=dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source=Source(**opts).eval()
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f'fre{i}').para1.fill_(.2)
            getattr(source,f'fre{i}').para2.fill_(.02)
    return source,opts


def test_retained_source_three_scales_common_initial_images_and_native_loading():
    source,opts=tiny();state=copy.deepcopy(source.state_dict());nets={}
    for arm in ARMS:
        torch.manual_seed(31)
        nets[arm]=AdaIR(**opts,configuration='csa_fre_'+arm,source_state=state).eval()
        for name,value in state.items():
            if not is_core(name):
                assert torch.equal(nets[arm].state_dict()[name],value),name
    candidate=nets['decomposed'];control=nets['window']
    candidate.load_common_preparation(control.state_dict())
    x=torch.rand(1,3,32,40)
    with torch.no_grad():
        assert torch.equal(candidate(x),control(x))
    for i in (1,2,3):
        fre=getattr(candidate,f'fre{i}')
        assert hasattr(fre,'channel_cross_l') and hasattr(fre,'channel_cross_h') and hasattr(fre,'channel_cross_agg')
        assert hasattr(fre,'band_cutoff')
        assert not hasattr(fre.frequency_refine,'SpatialGate')
        assert not hasattr(fre.frequency_refine,'ChannelGate')
    clone=AdaIR(**opts,configuration='csa_fre_decomposed')
    clone.load_state_dict(candidate.state_dict(),strict=True)
    with pytest.raises(RuntimeError):clone.load_state_dict(control.state_dict(),strict=True)
    with pytest.raises(RuntimeError):clone.load_state_dict(state,strict=True)
    broken=copy.deepcopy(control.state_dict())
    broken['fre1.frequency_refine.exchange_readout.weight'].fill_(.1)
    with pytest.raises(RuntimeError):candidate.load_common_preparation(broken)


def test_full_model_active_gradients_optimizer_and_retained_attention_execution():
    source,opts=tiny()
    net=AdaIR(**opts,source_state=source.state_dict()).eval()
    groups=optimizer_groups(net,5e-6,1e-5,5e-5)
    assert len(groups)==3
    assert all(not p.requires_grad for n,p in net.named_parameters() if net.is_permanently_frozen_parameter(n))
    assert all(p.requires_grad for n,p in net.named_parameters() if not net.is_permanently_frozen_parameter(n))
    seen=[];handles=[]
    for i in (1,2,3):
        for name in ['conv1','channel_cross_l','channel_cross_h','channel_cross_agg']:
            handles.append(getattr(getattr(net,f'fre{i}'),name).register_forward_hook(
                lambda m,a,o,key=(i,name):seen.append(key)))
    try:
        output=net(torch.rand(1,3,32,32));output.square().mean().backward()
    finally:
        for handle in handles:handle.remove()
    assert len(seen)==12 and len(set(seen))==12
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
    report=initialization_record(net)
    assert report['all_active_backbone_unfrozen'] and report['frozen_legacy_names']


def test_calibration_only_changes_base_and_uses_true_teacher_pairs():
    from experiments.csa_fre.prepare import TeacherFeatures,normalized_feature_loss
    source,opts=tiny();net=AdaIR(**opts,source_state=source.state_dict())
    capture=TeacherFeatures(source)
    before=copy.deepcopy(net.state_dict())
    for n,p in net.named_parameters():p.requires_grad_(is_core(n) and '.base_fusion.' in n)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.001,weight_decay=0.)
    try:
        with torch.no_grad():source(torch.rand(1,3,32,32))
        assert set(capture.pairs)=={1,2,3}
        normalized_feature_loss(net,capture.pairs).backward();opt.step()
    finally:capture.close()
    changed=[n for n,v in net.state_dict().items() if not torch.equal(v,before[n])]
    assert changed and all('.base_fusion.' in n for n in changed)
    assert all(getattr(net,f'fre{i}').frequency_refine.exchange_readout.weight.count_nonzero()==0 for i in (1,2,3))


def test_fixed_effective_batch_guard_and_common_signature():
    from experiments.csa_fre.run import parser,recipe
    from experiments.csa_fre.prepare import signature
    args=parser().parse_args(['--batch-size','32','--accumulate-grad-batches','1'])
    with pytest.raises(ValueError,match='effective batch8'):recipe(args,'decomposed')
    assert signature(dict(arm='window',seed=1))==signature(dict(arm='decomposed',seed=1))
    assert signature(dict(arm='window',seed=1))!=signature(dict(arm='window',seed=2))


def test_lightning_synthetic_reporting_and_checkpoint_contract(tmp_path,monkeypatch):
    import json
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader
    from types import SimpleNamespace
    from experiments.csa_fre import train as training
    from experiments.csa_fre.prepare import signature
    source,opts=tiny();state=source.state_dict()
    source_path=tmp_path/'source.pt';torch.save(dict(state_dict=state),source_path)
    cfg=dict(arm='decomposed',seed=1,init_ckpt=str(source_path),tag='smoke',epochs=1,
             backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,source_sha256='smoke',
             patch_size=32,train_root=str(tmp_path),lists_sha256={},code_sha256={},
             intervention_crops_per_task=1,updates_per_epoch=1)
    prepared=tmp_path/'prepared.pt'
    common=AdaIR(**opts,configuration='csa_fre_window',source_state=state)
    torch.save(dict(state_dict={'net.'+k:v for k,v in common.state_dict().items()},
                    preparation_only=True,preparation_signature=signature(cfg)),prepared)
    original_model=training.AdaIR;original_source=training.Source
    monkeypatch.setattr(training,'AdaIR',lambda **kwargs:original_model(**opts,**kwargs))
    monkeypatch.setattr(training,'Source',lambda:original_source(**opts))
    results=tmp_path/'results';results.mkdir()
    monkeypatch.setattr(training,'directories',lambda cfg:(results,tmp_path/'weights'))
    module=training.StudyExperiment(cfg,prepared)
    class Data(pl.LightningDataModule):
        start_epoch=0
        sampler=SimpleNamespace(last_iterator_epoch=0)
        def train_dataloader(self):
            return DataLoader([(['train',1,'train-key'],torch.rand(3,32,32),torch.rand(3,32,32))],batch_size=1)
        def val_dataloader(self):
            return DataLoader([([str(t),t,str(t)],torch.rand(3,32,32),torch.rand(3,32,32))
                               for t in (1,3,4,5,6)],batch_size=1)
    trainer=pl.Trainer(accelerator='cpu',devices=1,max_epochs=1,logger=False,
                      enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,
                      num_sanity_val_steps=-1,default_root_dir=tmp_path)
    trainer.fit(module,datamodule=Data())
    assert (results/'initial_metrics.json').exists()
    assert json.loads((results/'initial_scale_audit.json').read_text())['status']=='passed'
    history=json.loads((results/'history.json').read_text())
    assert len(history)==1 and history[0]['global_step']==1
    saved={};module.on_save_checkpoint(saved);module.on_load_checkpoint(saved)
    with pytest.raises(RuntimeError):module.on_load_checkpoint(dict(saved,csa_fre_recipe_sha256='wrong'))
