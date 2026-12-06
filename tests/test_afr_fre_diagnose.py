import copy
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.afr_fre.diagnose import intervention, select_samples, summarize
from experiments.afr_fre.model import AdaIR
from experiments.afr_fre.resume_safe import SnapshotSampler
from experiments.coherent_band_recovery.training import PairedSampler


@pytest.fixture(autouse=True)
def setup():
    torch.set_num_threads(2)
    torch.manual_seed(7)


def test_sampling_fixed_seed_and_limits():
    samples = [{"de_type": t} for t in (1, 3, 4, 5, 6) for _ in range(50)]
    dataset = SimpleNamespace(base=SimpleNamespace(sample_ids=samples))
    a = select_samples(dataset, 42)
    assert a == select_samples(dataset, 42)
    assert a != select_samples(dataset, 43)
    assert len(a) == len(set(a)) == 70
    assert {t: sum(samples[i]["de_type"] == t for i in a) for t in (1, 3, 4, 5, 6)} == {1: 20, 3: 20, 4: 10, 5: 10, 6: 10}


def test_interventions_restore_exact_state_even_after_exception():
    net = AdaIR(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1, heads=[1, 2, 4, 8])
    before = copy.deepcopy(net.state_dict())
    for mode in ("off", "shuffle_mix", "alpha_x4", "beta_x4"):
        with pytest.raises(ValueError, match="test failure"):
            with intervention(net, mode):
                if mode == "alpha_x4":
                    assert float(net.fre1.afrm.alpha_logit.sigmoid()) == pytest.approx(.08)
                if mode == "beta_x4":
                    torch.testing.assert_close(net.fre1.scb.beta, before["fre1.scb.beta"] * 4)
                raise ValueError("test failure")
        for k, v in net.state_dict().items():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)
        assert net.fre1.audit == net.fre2.audit == net.fre3.audit == "native"


def test_summary_uses_paired_native_and_reports_region_support():
    rows = []
    for i in range(4):
        for mode, delta in (("native", 0.), ("off", .1)):
            rows.append(dict(task="derain", dataset_index=i, mode=mode, psnr=30 + i + delta, ssim=.9,
                regions={"texture_mse": dict(error_sum=1. + delta, images=1, pixels=4)}))
    result = next(r for r in summarize(rows, 5) if r["mode"] == "off")
    assert result["mean_delta_native"] == pytest.approx(.1)
    assert result["delta_ci95"] == pytest.approx([.1, .1])
    assert result["regions"]["texture_mse"]["images"] == 4
    assert result["regions"]["texture_mse"]["pixels"] == 16


def test_snapshot_sampler_matches_original_correct_epoch_but_does_not_mix_seeds():
    samples = [{"de_type": t} for t in (1, 3, 4, 5, 6) for _ in range(4)]
    original, safe = [c(samples, 40, 11) for c in (PairedSampler, SnapshotSampler)]
    original.set_epoch(4); safe.set_epoch(4)
    expected = list(original)
    iterator = iter(safe)
    first = next(iterator)
    safe.set_epoch(5)
    assert [first, *iterator] == expected


def test_prefetched_lightning_resume_matches_continuous_sampling(tmp_path):
    """Tiny CPU SGD(lr=0) scaffold: no real image model/dataset updates."""
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader, Dataset
    from experiments.afr_fre.train import EpochSampler
    from train_experiment import make_latest_checkpoint

    class Keys(Dataset):
        def __len__(self): return 20
        def __getitem__(self, key): return torch.tensor(key)

    class Data(pl.LightningDataModule):
        def __init__(self, epoch):
            super().__init__()
            self.sampler = SnapshotSampler([{"de_type": t} for t in (1, 3, 4, 5, 6) for _ in range(4)], 40, 123)
            self.sampler.set_epoch(epoch)
        def train_dataloader(self):
            return DataLoader(Keys(), batch_size=4, sampler=self.sampler, num_workers=2, persistent_workers=True)

    class Model(pl.LightningModule):
        def __init__(self):
            super().__init__(); self.p = torch.nn.Parameter(torch.tensor(1.)); self.draws = {}
        def training_step(self, batch, batch_idx):
            self.draws.setdefault(self.current_epoch, []).extend(batch.tolist())
            return self.p * 0
        def configure_optimizers(self): return torch.optim.SGD(self.parameters(), lr=0)

    def trainer(epochs, folder):
        return pl.Trainer(accelerator="cpu", max_epochs=epochs, logger=False, enable_progress_bar=False,
            enable_model_summary=False, callbacks=[EpochSampler(), make_latest_checkpoint(folder)],
            default_root_dir=folder, accumulate_grad_batches=2)

    native = Model(); trainer(3, tmp_path / "continuous").fit(native, datamodule=Data(0))
    first = Model(); trainer(2, tmp_path / "resume").fit(first, datamodule=Data(0))
    resumed = Model(); trainer(3, tmp_path / "resume").fit(resumed, datamodule=Data(2),
        ckpt_path=tmp_path / "resume/last.ckpt", weights_only=False)
    assert native.draws[2] == resumed.draws[2]
    assert resumed.global_step == native.global_step == 15


def test_verified_entry_restores_real_lightning_counters_and_sampler(tmp_path, monkeypatch):
    """Full resume entry exercised with tiny CPU image models, not real training."""
    import sys
    import lightning.pytorch as pl
    from torch.utils.data import Dataset
    from net.model_original import AdaIR as Original
    from experiments.afr_fre import train, resume_safe
    from train_experiment import make_latest_checkpoint

    kwargs = dict(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1, heads=[1, 2, 4, 8])
    source = Original(**kwargs).state_dict()
    for i in (1, 2, 3):
        source[f"fre{i}.para1"].fill_(.1); source[f"fre{i}.para2"].fill_(.9)
    monkeypatch.setattr(train, "AdaIR", lambda **extra: AdaIR(**kwargs, **extra))
    monkeypatch.setattr(train, "OriginalAdaIR", lambda: Original(**kwargs))
    monkeypatch.setattr(train, "load_model_weights", lambda path: source)
    results, weights = tmp_path / "results", tmp_path / "weights"
    monkeypatch.setattr(train, "directories", lambda cfg: (results, weights))
    # Register originals with monkeypatch before the entry explicitly replaces them.
    monkeypatch.setattr(train, "StudyExperiment", train.StudyExperiment)
    monkeypatch.setattr(train, "StudyData", train.StudyData)
    cfg = dict(arm="full", tag="synthetic", init_ckpt="unused", seed=7, epochs=3,
        backbone_lr=5e-6, new_lr=5e-5, source_sha256="synthetic", patch_size=24,
        train_root="synthetic", lists_sha256={}, code_sha256={}, samples_per_epoch=20,
        batch_size=2, accumulate=2, num_workers=2)

    class Pairs(Dataset):
        def __init__(self, training):
            self.training = training
            self.base = SimpleNamespace(sample_ids=[{"de_type": t} for t in (1, 3, 4, 5, 6) for _ in range(4 if training else 1)])
        def __len__(self): return len(self.base.sample_ids)
        def __getitem__(self, key):
            index, seed = key if self.training else (key, key)
            image = torch.rand(3, 24, 24, generator=torch.Generator().manual_seed(seed))
            meta = [f"{index}:{seed}", self.base.sample_ids[index]["de_type"], f"val-content-{index}"]
            return meta, image, image * .8

    monkeypatch.setattr(train, "datasets", lambda cfg: (Pairs(True), Pairs(False)))

    def trainer(epochs, callbacks=()):
        return pl.Trainer(accelerator="cpu", max_epochs=epochs, logger=False, enable_progress_bar=False,
            enable_model_summary=False, num_sanity_val_steps=0, accumulate_grad_batches=2,
            callbacks=[train.EpochSampler(), make_latest_checkpoint(weights), *callbacks], default_root_dir=tmp_path)

    trainer(2).fit(train.StudyExperiment(cfg), datamodule=train.StudyData(cfg))
    path = tmp_path / "cfg.json"; path.write_text(json.dumps(cfg))
    observed = []

    class Recorder(pl.Callback):
        def on_train_batch_start(self, trainer, module, batch, batch_idx): observed.extend(batch[0][0])

    def run_native_main():
        module = train.StudyExperiment(cfg)
        trainer(3, [Recorder()]).fit(module, datamodule=train.StudyData(cfg), ckpt_path=weights / "last.ckpt", weights_only=False)
        assert module.global_step == 15

    monkeypatch.setattr(train, "main", run_native_main)
    monkeypatch.setattr(sys, "argv", ["resume_safe", "--config", str(path), "--runtime", "lean", "--resume"])
    resume_safe.main()
    sampler = SnapshotSampler(Pairs(True).base.sample_ids, 20, 7); sampler.set_epoch(2)
    assert observed == [f"{index}:{seed}" for index, seed in sampler]
    record = json.loads((results / "resume_sampler_transitions.json").read_text())[-1]
    assert record["epoch"] == 2 and record["global_step"] == 10
    saved = torch.load(weights / "last.ckpt", map_location="cpu", weights_only=False)
    assert saved["afr_fre_resume_runtime"]["version"] == 1
