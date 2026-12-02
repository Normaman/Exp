"""Synthetic-only launcher, optimizer and resume tests; no real-model training."""
import copy
import json
import random

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from experiments.coherent_band_recovery import train, run
from experiments.coherent_band_recovery.training import (
    PairedSamples, PairedSampler, build_arm, identity, optimizer_groups, sample_rng,
)
from experiments.local_band_transfer_v2.model import AdaIR as V2
from train_experiment import make_latest_checkpoint
from lightning.pytorch.callbacks import ModelCheckpoint


@pytest.fixture(autouse=True)
def seeded():
    torch.set_num_threads(2);torch.manual_seed(19)


def tiny():
    source=V2(dim=8,num_blocks=[1,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4],
              configuration="fre_replace_v2_proposal")
    with torch.no_grad():
        for level in (1,2,3):getattr(source,f"fre{level}").para1.fill_(.3)
    return source


@pytest.mark.parametrize("arm",("v2","polyphase","haar"))
def test_optimizer_unfreezes_active_paths_and_excludes_only_fixed_or_unused(arm):
    net=build_arm(tiny(),arm)
    groups,report=optimizer_groups(net,5e-6,5e-5)
    names={n:p for n,p in net.named_parameters()}
    prefix="" if arm=="v2" else "backbone."
    assert names[prefix+"patch_embed.proj.weight"].requires_grad
    carrier=prefix+"fre1."+("" if arm=="v2" else "carrier.")
    assert names[carrier+"conv1.weight"].requires_grad
    assert not names[carrier+"conv.weight"].requires_grad
    assert not names[carrier+"band_cutoff.0.weight"].requires_grad
    assert not names[carrier+"rate_conv.0.weight"].requires_grad
    included={id(p) for g in groups for p in g["params"]}
    assert included=={id(p) for p in names.values() if p.requires_grad}
    assert set(report["groups"])==({"pretrained"} if arm=="v2" else {"pretrained","new_spatial"})


def test_capacity_controls_have_equal_optimizer_sizes():
    source=tiny()
    reports=[optimizer_groups(build_arm(source,arm),5e-6,5e-5)[1] for arm in ("polyphase","haar")]
    assert reports[0]==reports[1]


def test_epoch_sampler_is_paired_and_addressable():
    samples=[dict(de_type=task) for task,count in ((1,30),(3,3),(4,12),(5,4),(6,5)) for _ in range(count)]
    a,b=PairedSampler(samples,32,17),PairedSampler(samples,32,17)
    assert list(a)==list(b)
    a.set_epoch(4); b.set_epoch(4)
    assert list(a)==list(b)
    b.set_epoch(0)
    assert list(a)!=list(b)
    # Five tasks have exactly equal aggregate SAMPLING probability, not quotas.
    masses=[sum(float(a.weights[i]) for i,s in enumerate(samples) if s["de_type"]==t) for t in (1,3,4,5,6)]
    assert masses==pytest.approx([.2]*5)


def test_sample_rng_is_reproducible_and_restores_global_states():
    state=(random.getstate(),np.random.get_state(),torch.random.get_rng_state().clone())
    draws=[]
    for _ in range(2):
        with sample_rng(13):draws.append((random.random(),float(np.random.rand()),float(torch.rand(()))))
    assert draws[0]==draws[1]
    assert state[0]==random.getstate()
    assert np.array_equal(state[1][1],np.random.get_state()[1])
    assert torch.equal(state[2],torch.random.get_rng_state())


class RandomPair(Dataset):
    sample_ids=[dict(de_type=t) for t in (1,3,4,5,6)]
    def __getitem__(self,index):
        return [str(index),self.sample_ids[index]["de_type"]],torch.rand(3,32,32),torch.rand(3,32,32)
    def __len__(self):return 5


def test_augmentations_do_not_depend_on_worker_count():
    dataset=PairedSamples(RandomPair(),True)
    a=DataLoader(dataset,sampler=PairedSampler(dataset.base.sample_ids,5,17),num_workers=0)
    b=DataLoader(dataset,sampler=PairedSampler(dataset.base.sample_ids,5,17),num_workers=2)
    for first,second in zip(a,b):
        torch.testing.assert_close(first[1],second[1],rtol=0,atol=0)
        torch.testing.assert_close(first[2],second[2],rtol=0,atol=0)


def test_synthetic_lightning_checkpoint_and_resume(tmp_path,monkeypatch):
    """Two tiny synthetic epochs; never reads or updates the user's weights."""
    source=tiny()
    cfg=dict(version=1,arm="haar",tag="synthetic",row_chunk=8,base_lr=5e-6,new_lr=5e-5,
             seed=17,patch_size=32,source_sha256="synthetic",lists_sha256={},code_sha256={},
             train_root=str(tmp_path),epochs=2,accumulate=2)
    monkeypatch.setattr(train,"load_arm",lambda c:(build_arm(source,c["arm"]),copy.deepcopy(source),dict(epoch=61,global_step=42)))
    results,checkpoints=tmp_path/"results",tmp_path/"checkpoints"
    monkeypatch.setattr(train,"directories",lambda c:(results,checkpoints))
    monkeypatch.setattr(torch.cuda,"get_device_name",lambda *a:"synthetic CPU only")

    class Data(pl.LightningDataModule):
        def setup(self,stage=None):
            self.trainset=PairedSamples(RandomPair(),True)
            self.valset=PairedSamples(RandomPair(),False)
            self.sampler=PairedSampler(self.trainset.base.sample_ids,2,17)
        def train_dataloader(self):return DataLoader(self.trainset,sampler=self.sampler)
        def val_dataloader(self):
            # Fix synthetic validation content as real validation would do.
            with sample_rng(99):pairs=[self.valset[i] for i in range(5)]
            return DataLoader(pairs)

    def trainer(epochs):
        best=ModelCheckpoint(dirpath=checkpoints,filename="best-{epoch:03d}",monitor="val_macro_delta_psnr",mode="max",
                             save_top_k=1,save_on_train_epoch_end=True)
        return pl.Trainer(accelerator="cpu",max_epochs=epochs,precision="32-true",accumulate_grad_batches=2,
            callbacks=[train.EpochSampler(),best,make_latest_checkpoint(checkpoints)],logger=False,
            enable_progress_bar=False,enable_model_summary=False,num_sanity_val_steps=0)

    first=train.StudyExperiment(cfg);trainer(1).fit(first,datamodule=Data())
    last=checkpoints/"last.ckpt"
    assert last.exists()
    saved=torch.load(last,map_location="cpu",weights_only=False)
    assert saved["epoch"]==0 and saved["global_step"]==1
    assert saved["optimizer_states"][0]["state"]
    assert saved["coherent_recipe_sha256"]==identity(cfg)
    second=train.StudyExperiment(cfg)
    trainer(2).fit(second,datamodule=Data(),ckpt_path=last)
    saved=torch.load(last,map_location="cpu",weights_only=False)
    assert saved["epoch"]==1 and saved["global_step"]==2
    assert {g["lr"] for g in saved["optimizer_states"][0]["param_groups"]}=={5e-6,5e-5}
    history=json.loads((results/"history.json").read_text())
    assert [h["phase_epoch"] for h in history]==[1,2]
    assert all(set(h["tasks"])=={"denoise_25","derain","dehaze","deblur","enhance"} for h in history)
    bad=copy.deepcopy(saved);bad["coherent_recipe_sha256"]="another arm"
    with pytest.raises(RuntimeError,match="Wrong phase/arm/recipe"):
        second.on_load_checkpoint(bad)


def test_default_local_budget_and_changed_recipe_guard(tmp_path,monkeypatch):
    args=run.parser().parse_args([])
    assert args.batch_size*args.accumulate_grad_batches==8
    assert args.arms==["haar"] and args.epochs==20 and args.samples_per_epoch==3072
    monkeypatch.setattr(run,"directories",lambda c:(tmp_path/"r",tmp_path/"w"))
    (tmp_path/"r").mkdir()
    (tmp_path/"r/configuration.json").write_text(json.dumps(dict(arm="haar")))
    with pytest.raises(RuntimeError,match="Recipe changed"):
        run.inspect_existing(dict(arm="polyphase"),False)


def test_epoch5_interventions_restore_native_mode(tmp_path,monkeypatch):
    from types import SimpleNamespace
    source=tiny()
    cfg=dict(arm="haar",tag="synthetic",row_chunk=8,base_lr=5e-6,new_lr=5e-5,
             seed=17,patch_size=32,source_sha256="synthetic",lists_sha256={},code_sha256={},train_root=str(tmp_path))
    monkeypatch.setattr(train,"load_arm",lambda c:(build_arm(source,c["arm"]),copy.deepcopy(source),dict(epoch=61)))
    monkeypatch.setattr(train,"directories",lambda c:(tmp_path/"results",tmp_path/"checkpoints"))
    monkeypatch.setattr(torch.cuda,"get_device_name",lambda *a:"synthetic CPU only")
    module=train.StudyExperiment(cfg).eval()
    module._trainer=SimpleNamespace(current_epoch=4)
    for level in (1,2,3):
        torch.nn.init.normal_(getattr(module.net.backbone,f"fre{level}").spatial.score[-1].weight,std=.1)
    module.on_validation_epoch_start()
    with torch.no_grad():
        module.validation_step(([['synthetic'],torch.tensor([1]),['content']],torch.rand(1,3,32,32),torch.rand(1,3,32,32)),0)
    assert len(module.interventions)==4
    assert all(np.isfinite(row['delta_psnr']) for row in module.interventions)
    assert any(row['clipped_output_change_rms']>0 for row in module.interventions)
    assert all(getattr(module.net.backbone,f"fre{level}").spatial.audit=="native" for level in (1,2,3))
