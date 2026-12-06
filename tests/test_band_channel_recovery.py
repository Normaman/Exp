import copy

import pytest
import torch

from experiments.band_channel_recovery.operators import ARMS,AUDITS,RegionalBandChannel
from experiments.band_channel_recovery.model import AdaIR,MARKERS,FRE_PREFIXES,optimizer_groups
from experiments.band_channel_recovery.prepare import TeacherFeatures,normalized_feature_loss,signature
from experiments.bottleneck_afem.model import AdaIR as Source


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('arm',ARMS)
@pytest.mark.parametrize('shape',[(2,8,17,19),(1,8,1,1),(1,8,2,7)])
def test_padding_shapes_and_nonzero_readout(arm,shape):
    core=RegionalBandChannel(8,arm,heads=2,window=4)
    x=torch.randn(shape,requires_grad=True);image=torch.rand(shape[0],3,21,25)
    output=core(image,x)
    assert output.shape==x.shape and torch.isfinite(output).all()
    assert output.square().mean()>0
    for layer in core.readouts:
        assert layer.weight.count_nonzero()>0
    z=torch.randn(shape[0],4,8,max(1,shape[2]//2),max(1,shape[3]//2))
    tokens,size=core.partition(z)
    assert torch.equal(core.unpartition(tokens,size),z)
    q,k=torch.randn_like(z),torch.randn_like(z)
    out,_=core.aggregate(q,k,torch.ones_like(z))
    assert torch.allclose(out,torch.ones_like(z),atol=1e-6)
    core.audit='identity_attention'
    out,_=core.aggregate(q,k,z)
    assert torch.equal(out,z)


@pytest.mark.parametrize('arm',ARMS)
def test_gradients_open_on_first_update_and_bf16(arm):
    core=RegionalBandChannel(8,arm,heads=2,window=4)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        output=core(torch.rand(2,3,18,20),torch.randn(2,8,17,19))
        loss=(output.float()-torch.randn_like(output)).abs().mean()
    loss.backward()
    for name,p in core.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    for p in (core.matching[0].weight,core.values[0][0].weight,
              core.readouts[0].weight,core.log_temperature,core.observation[0].weight):
        assert p.grad.norm()>0


def test_mandatory_value_transfer_and_equal_capacity():
    torch.manual_seed(4);joint=RegionalBandChannel(8,'joint',heads=2,window=4)
    torch.manual_seed(4);intra=RegionalBandChannel(8,'intra',heads=2,window=4)
    assert all(torch.equal(v,intra.state_dict()[k]) for k,v in joint.state_dict().items())
    q,k=torch.randn(1,4,8,9,11),torch.randn(1,4,8,9,11)
    v=torch.randn_like(q,requires_grad=True)
    result,stats=joint.aggregate(q,k,v)
    g=torch.autograd.grad(result[:,0].square().mean(),v)[0]
    assert g[:,1:].norm()>0 and stats['cross_band_mass']>0
    result,stats=intra.aggregate(q,k,v)
    g=torch.autograd.grad(result[:,0].square().mean(),v)[0]
    assert g[:,1:].count_nonzero()==0 and stats['cross_band_mass']==0
    joint.audit='no_cross'
    assert torch.equal(joint.aggregate(q,k,v)[0],result)


def test_interventions_and_no_batch_mixing():
    torch.manual_seed(7)
    core=RegionalBandChannel(8,'joint',heads=2,window=4)
    image,x=torch.rand(2,3,21,25),torch.randn(2,8,17,19)
    native=core(image,x)
    separate=torch.cat([core(image[i:i+1],x[i:i+1]) for i in range(2)])
    assert torch.allclose(native,separate,atol=2e-6)
    for mode in AUDITS[1:]:
        core.audit=mode
        altered=core(image,x)
        assert torch.isfinite(altered).all()
        assert (altered-native).abs().max()>1e-7,mode


def tiny():
    opts=dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source=Source(**opts).eval()
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f'fre{i}').para1.fill_(.2)
            getattr(source,f'fre{i}').para2.fill_(.02)
    return source,opts


def test_complete_replacement_retention_native_load_and_active_gradients():
    source,opts=tiny();state=copy.deepcopy(source.state_dict())
    net=AdaIR(**opts,source_state=state)
    for name,value in state.items():
        if not name.startswith(FRE_PREFIXES) or name.endswith(('.para1','.para2')):
            assert torch.equal(net.state_dict()[name],value),name
    for i in (1,2,3):
        fre=getattr(net,f'fre{i}')
        assert set(fre._modules)=={'core'}
        assert not hasattr(fre,'frequency_refine') and not hasattr(fre,'channel_cross_agg')
    optimizer_groups(net,5e-6,1e-5,5e-5)
    net(torch.rand(1,3,32,40)).square().mean().backward()
    assert all(p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    with pytest.raises(RuntimeError):
        AdaIR(**opts,configuration='band_channel_recovery_intra').load_state_dict(net.state_dict())
    with pytest.raises(RuntimeError):
        AdaIR(**opts).load_state_dict({k:v for k,v in net.state_dict().items() if k not in MARKERS})


def test_teacher_fits_entire_fre_with_all_values_behind_attention():
    source,opts=tiny();net=AdaIR(**opts,source_state=source.state_dict())
    capture=TeacherFeatures(source)
    try:
        with torch.no_grad():source(torch.rand(1,3,32,40))
        assert set(capture.pairs)=={1,2,3}
        normalized_feature_loss(net,capture.pairs).backward()
        for i in (1,2,3):
            core=getattr(net,f'fre{i}').core
            assert core.matching[0].weight.grad.norm()>0
            assert core.readouts[0].weight.grad.norm()>0
    finally:
        capture.close()
    assert signature(dict(arm='joint',seed=1))!=signature(dict(arm='intra',seed=1))


def test_budget_guard_before_io():
    from experiments.band_channel_recovery.run import parser,recipe
    args=parser().parse_args(['--batch-size','32','--accumulate-grad-batches','1'])
    with pytest.raises(ValueError,match='batch8'):
        recipe(args,'joint')


def test_lightning_synthetic_reporting_and_checkpoint_contract(tmp_path,monkeypatch):
    import json
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader
    from types import SimpleNamespace
    from experiments.band_channel_recovery import train as training
    from experiments.band_channel_recovery.prepare import signature
    source,opts=tiny();state=source.state_dict()
    source_path=tmp_path/'source.pt';torch.save(dict(state_dict=state),source_path)
    cfg=dict(arm='joint',seed=1,init_ckpt=str(source_path),tag='smoke',epochs=1,
             backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,source_sha256='smoke',
             patch_size=32,train_root=str(tmp_path),lists_sha256={},code_sha256={},
             intervention_crops_per_task=1,updates_per_epoch=1)
    prepared=tmp_path/'prepared.pt'
    common=AdaIR(**opts,configuration='band_channel_recovery_joint',source_state=state)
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
    with pytest.raises(RuntimeError):module.on_load_checkpoint(dict(saved,band_channel_recovery_recipe_sha256='wrong'))

