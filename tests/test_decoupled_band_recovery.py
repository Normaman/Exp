"""Synthetic wiring/gradient tests, never formal training on user data."""
import copy

import pytest
import torch
from torch import nn

from experiments.coherent_band_recovery.operators import BandSpatialRecovery,analysis,synthesis
from experiments.coherent_band_recovery.model import AdaIR as V3
from experiments.coherent_band_recovery.local_audit import state_digest
from experiments.coherent_band_recovery.training import optimizer_groups
from experiments.local_band_transfer_v2.model import AdaIR as V2
from experiments.decoupled_band_recovery.operators import DecoupledRecovery,ARMS,OFFSETS
from experiments.decoupled_band_recovery.model import AdaIR


@pytest.fixture(autouse=True)
def seeded():
    torch.set_num_threads(2);torch.manual_seed(23)


def prototype(arm):return DecoupledRecovery(BandSpatialRecovery(8),arm=arm,row_chunk=3)


def activate(op):
    nn.init.normal_(op.score[-1].weight,std=.1)
    for value in op.values:
        nn.init.normal_(value[-1].weight,std=.03)
        nn.init.normal_(value[-1].bias,std=.01)


def tiny_source():
    source=V2(dim=8,num_blocks=[1,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4],configuration="fre_replace_v2_proposal").eval()
    with torch.no_grad():
        for level in (1,2,3):
            fre=getattr(source,f"fre{level}");fre.para1.fill_(.3)
            nn.init.normal_(fre.frequency_refine.band_update[-1].weight,std=.02)
    trained=V3(source).eval()
    for level in (1,2,3):nn.init.normal_(getattr(trained.backbone,f"fre{level}").spatial.score[-1].weight,std=.1)
    return trained


@pytest.mark.parametrize("arm",ARMS[1:])
def test_neutral_start_reference_gradients_and_unblocked_value_readouts(arm):
    op=prototype(arm);x=torch.randn(1,8,13,15);g=torch.randn_like(x)
    result=op(x,g)
    assert torch.count_nonzero(result)==0
    (result*torch.randn_like(result)).mean().backward()
    assert float(op.score[-1].weight.grad.norm())>0
    for value in op.values:
        norm=float(value[-1].weight.grad.norm())
        assert torch.isfinite(value[-1].weight.grad).all()
        if arm=="coupled_local":assert norm==0
        else:assert norm>0


def test_three_operator_arms_have_identical_initial_parameters_and_capacity():
    source=BandSpatialRecovery(8);operators=[]
    for arm in ARMS[1:]:
        torch.manual_seed(9);operators.append(DecoupledRecovery(source,arm=arm))
    assert len({sum(p.numel() for p in op.parameters()) for op in operators})==1
    for name,value in operators[0].state_dict().items():
        for other in operators[1:]:torch.testing.assert_close(value,other.state_dict()[name],rtol=0,atol=0)


def test_source_relocation_preserves_provenance_and_checkpoint(tmp_path,monkeypatch):
    from experiments.decoupled_band_recovery import loading
    from experiments.coherent_band_recovery.training import identity
    from utils.evaluation_progress import file_digest
    backbone=tmp_path/"relocated-v2.ckpt";backbone.write_bytes(b"original V2 contents")
    cfg=dict(arm="haar",init_ckpt="/unavailable/local/v2.ckpt",
             source_sha256=file_digest(backbone),code_sha256={})
    checkpoint=tmp_path/"phase7.ckpt"
    torch.save(dict(hyper_parameters=dict(cfg=cfg),coherent_recipe_sha256=identity(cfg),
                    state_dict={},epoch=6,global_step=2688),checkpoint)
    source=nn.Identity();received=[]
    def fake_load(moved):
        received.append(moved)
        return source,nn.Identity(),dict(epoch=61)
    monkeypatch.setattr(loading,"load_v3",fake_load)
    before=file_digest(checkpoint)
    model,meta=loading.load_source(checkpoint,backbone)
    assert model is source and meta["epoch"]==7
    assert received[0]["init_ckpt"]==str(backbone.resolve())
    assert cfg["init_ckpt"]=="/unavailable/local/v2.ckpt"
    assert file_digest(checkpoint)==before
    backbone.write_bytes(b"wrong checkpoint")
    with pytest.raises(RuntimeError,match="original source checkpoint changed"):
        loading.load_source(checkpoint,backbone)


def test_decoupled_minus_coupled_is_exactly_prior_weighted_band_restoration():
    local=prototype("decoupled_local");activate(local)
    coupled=prototype("coupled_local");coupled.load_state_dict(local.state_dict())
    x,g=torch.randn(1,8,12,14),torch.randn(1,8,12,14)
    bands,size=analysis(x,"haar");guides,_=analysis(g,"haar")
    state=local.state_descriptor(BandSpatialRecovery.descriptor_input(bands))
    context=local.guide_descriptor(BandSpatialRecovery.descriptor_input(guides))
    _,prior=local.probabilities(state,context)
    values=torch.stack([op(torch.cat((z,guide),1)) for op,z,guide in zip(local.values,bands,guides)],1)
    b,_,c,h,w=values.shape
    neighbors=BandSpatialRecovery._neighbors(torch.nn.functional.pad(values.reshape(b,4*c,h,w),(2,)*4,mode="replicate"),0,h,w)
    neighbors=neighbors.reshape(b,len(OFFSETS),4,local.heads,c//local.heads,h,w)
    weights=prior.transpose(1,2)[:,:,None,:,None]
    pooled=(neighbors*weights).sum(1).reshape(b,4,c,h,w)
    expected=synthesis(tuple(pooled.unbind(1)),size,"haar")
    torch.testing.assert_close(local(x,g)-coupled(x,g),expected,rtol=1e-5,atol=1e-6)


def test_fixed_reference_is_not_whole_module_off_and_value_intervention_is_real():
    op=prototype("decoupled_local")
    for value in op.values:nn.init.constant_(value[-1].bias,.1)
    x,g=torch.randn(1,8,12,14),torch.randn(1,8,12,14)
    op.audit="fixed_references";active=op(x,g)
    assert float(active.detach().square().mean())>0
    op.audit="off";assert torch.count_nonzero(op(x,g))==0
    op.audit="identity_values";assert torch.count_nonzero(op(x,g))==0


def test_corrected_shuffle_does_not_inject_boundary_prior_artifacts():
    op=prototype("decoupled_local")
    for value in op.values:nn.init.constant_(value[-1].bias,.1)
    x,g=torch.randn(1,8,12,14),torch.randn(1,8,12,14)
    normal=op(x,g);op.audit="shuffle_scores"
    torch.testing.assert_close(op(x,g),normal,rtol=0,atol=0)


@pytest.mark.parametrize("arm",ARMS)
def test_all_full_model_arms_share_v3_off_start_and_preserve_source(arm):
    source=tiny_source();before=state_digest(source);x=torch.randn(1,3,32,32)
    with torch.no_grad():
        native=source(x)
        source.set_intervention("fixed_weights");expected=source(x);source.set_intervention("native")
        net=AdaIR(source,arm=arm).eval();output=net(x)
    torch.testing.assert_close(output,expected,rtol=1e-5,atol=2e-6)
    assert not torch.allclose(native,expected,rtol=1e-6,atol=1e-7)
    assert state_digest(source)==before
    groups,_=optimizer_groups(net,5e-6,5e-5)
    assert any(n.startswith("backbone.encoder_level1.") and p.requires_grad for n,p in net.named_parameters())
    for name,p in net.named_parameters():
        if ".spatial.values." in name:assert p.requires_grad
    assert len({id(p) for group in groups for p in group["params"]})==sum(p.requires_grad for p in net.parameters())


def test_full_model_capacity_and_checkpoint_arm_guard():
    source=tiny_source();models=[AdaIR(source,arm=arm) for arm in ARMS[1:]]
    assert all(module.training for model in models for module in model.modules())
    assert not source.training
    counts=[sum(p.numel() for p in m.parameters()) for m in models];assert len(set(counts))==1
    models[0].load_state_dict(models[0].state_dict())
    with pytest.raises(RuntimeError,match="Wrong decoupled"):
        models[1].load_state_dict(models[0].state_dict())


def test_chunked_forward_and_backward_are_equivalent():
    a=prototype("decoupled_local");activate(a);b=copy.deepcopy(a);b.row_chunk=99
    x,g=torch.randn(1,8,12,14),torch.randn(1,8,12,14)
    outa,outb=a(x,g),b(x,g)
    torch.testing.assert_close(outa,outb,rtol=1e-5,atol=1e-6)
    outa.square().mean().backward();outb.square().mean().backward()
    for (name,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
        torch.testing.assert_close(p.grad,q.grad,rtol=3e-5,atol=1e-7,msg=name)


def test_bf16_forward_backward_is_finite_and_values_learn_immediately():
    net=AdaIR(tiny_source()).eval();x,y=torch.randn(1,3,32,32),torch.randn(1,3,32,32)
    with torch.autocast("cpu",dtype=torch.bfloat16):loss=(net(x).float()-y).abs().mean()
    loss.backward()
    assert torch.isfinite(loss)
    for level in (1,2,3):
        for value in getattr(net.backbone,f"fre{level}").spatial.values:
            assert value[-1].weight.grad is not None and float(value[-1].weight.grad.float().norm())>0


@pytest.mark.parametrize("arm",("base","decoupled_local"))
def test_synthetic_training_checkpoint_resume_and_constant_lrs(tmp_path,monkeypatch,arm):
    import json
    import lightning.pytorch as pl
    from torch.utils.data import Dataset,DataLoader
    from lightning.pytorch.callbacks import ModelCheckpoint
    from experiments.decoupled_band_recovery import train
    from experiments.coherent_band_recovery.training import PairedSamples,PairedSampler,sample_rng,identity
    from train_experiment import make_latest_checkpoint
    source=tiny_source()
    cfg=dict(version=4,arm=arm,tag="synthetic-v4",row_chunk=8,base_lr=5e-6,new_lr=5e-5,seed=17,
             patch_size=32,source_sha256="synthetic-phase7",lists_sha256={},code_sha256={},train_root=str(tmp_path),epochs=2)
    monkeypatch.setattr(train,"load_arm",lambda c:(AdaIR(source,arm=c["arm"]),AdaIR(source,arm="base"),dict(epoch=7)))
    results,checkpoints=tmp_path/"results",tmp_path/"checkpoints"
    monkeypatch.setattr(train,"directories",lambda c:(results,checkpoints))
    monkeypatch.setattr(torch.cuda,"get_device_name",lambda *a:"synthetic CPU")
    class Pair(Dataset):
        sample_ids=[dict(de_type=t) for t in (1,3,4,5,6)]
        def __len__(self):return 5
        def __getitem__(self,i):return [str(i),self.sample_ids[i]["de_type"]],torch.rand(3,32,32),torch.rand(3,32,32)
    class Data(pl.LightningDataModule):
        def setup(self,stage=None):
            self.trainset=PairedSamples(Pair(),True);self.valset=PairedSamples(Pair(),False)
            self.sampler=PairedSampler(self.trainset.base.sample_ids,2,17)
        def train_dataloader(self):return DataLoader(self.trainset,sampler=self.sampler)
        def val_dataloader(self):
            with sample_rng(99):pairs=[self.valset[i] for i in range(5)]
            return DataLoader(pairs)
    def trainer(epochs):
        best=ModelCheckpoint(dirpath=checkpoints,filename="best-{epoch:03d}",monitor="val_macro_delta_psnr",mode="max",
                             save_top_k=1,save_on_train_epoch_end=True)
        return pl.Trainer(accelerator="cpu",max_epochs=epochs,accumulate_grad_batches=2,logger=False,
            callbacks=[train.EpochSampler(),best,make_latest_checkpoint(checkpoints)],
            enable_progress_bar=False,enable_model_summary=False,num_sanity_val_steps=0)
    trainer(1).fit(train.StudyExperiment(cfg),datamodule=Data())
    last=checkpoints/"last.ckpt";saved=torch.load(last,map_location="cpu",weights_only=False)
    assert saved["global_step"]==1 and saved["epoch"]==0
    assert saved["decoupled_recipe_sha256"]==identity(cfg) and saved["optimizer_states"][0]["state"]
    module=train.StudyExperiment(cfg);trainer(2).fit(module,datamodule=Data(),ckpt_path=last)
    saved=torch.load(last,map_location="cpu",weights_only=False)
    assert saved["global_step"]==2 and saved["epoch"]==1
    expected={5e-6} if arm=="base" else {5e-6,5e-5}
    assert {g["lr"] for g in saved["optimizer_states"][0]["param_groups"]}==expected
    assert [r["phase_epoch"] for r in json.loads((results/"history.json").read_text())]==[1,2]
    saved["decoupled_recipe_sha256"]="wrong arm"
    with pytest.raises(RuntimeError,match="Wrong V4"):
        module.on_load_checkpoint(saved)


def test_v4_epoch5_audits_restore_native_and_have_distinct_off_reference_modes(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from experiments.decoupled_band_recovery import train
    source=tiny_source()
    cfg=dict(arm="decoupled_local",base_lr=5e-6,new_lr=5e-5,seed=17,patch_size=32,
             source_sha256="synthetic",code_sha256={},lists_sha256={},train_root=str(tmp_path))
    monkeypatch.setattr(train,"load_arm",lambda c:(AdaIR(source),AdaIR(source,arm="base"),dict(epoch=7)))
    monkeypatch.setattr(train,"directories",lambda c:(tmp_path/"results",tmp_path/"checkpoints"))
    monkeypatch.setattr(torch.cuda,"get_device_name",lambda *a:"synthetic CPU")
    module=train.StudyExperiment(cfg).eval();module._trainer=SimpleNamespace(current_epoch=4)
    for level in (1,2,3):activate(getattr(module.net.backbone,f"fre{level}").spatial)
    module.on_validation_epoch_start()
    with torch.no_grad():
        module.validation_step(([['synthetic'],torch.tensor([1]),['content']],torch.rand(1,3,32,32),torch.rand(1,3,32,32)),0)
    assert len(module.interventions)==8
    modes={r["mode"] for r in module.interventions}
    assert {"off","fixed_references","identity_values","shuffle_scores"}<=modes
    assert all(getattr(module.net.backbone,f"fre{level}").spatial.audit=="native" for level in (1,2,3))
