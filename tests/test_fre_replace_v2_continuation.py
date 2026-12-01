import copy
import math
from pathlib import Path

import pytest
import torch

from experiments.local_band_transfer_v2 import continue_run as continuation
from utils.schedulers import LinearWarmupCosineAnnealingLR


def fixture_checkpoint():
    parameter = torch.nn.Parameter(torch.tensor(1.))
    optimizer = torch.optim.AdamW([dict(params=[parameter], lr=2e-6, name="main_backbone")])
    scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=0, max_epochs=20)
    for _ in range(6):
        parameter.grad = torch.ones_like(parameter)
        optimizer.step(); scheduler.step()
    return dict(epoch=5, global_step=2304, hyper_parameters=dict(max_epochs=20),
                optimizer_states=[optimizer.state_dict()], lr_schedulers=[scheduler.state_dict()],
                state_dict=dict(weight=parameter.detach().clone()),
                loops={"fit_loop": {"epoch_loop.batch_progress": dict(is_last_batch=True, current=dict(completed=1536))}})


OLD = dict(samples_per_epoch=3072, batch_size=2, accumulate=4, epochs=20)


def test_extension_preserves_weights_optimizer_moments_and_current_lr():
    saved = fixture_checkpoint()
    before = copy.deepcopy(saved)
    report = continuation.extend_checkpoint(saved, epochs=50, source_cfg=OLD)
    assert report["completed_epochs"] == 6 and report["global_step"] == 2304
    torch.testing.assert_close(saved["state_dict"]["weight"], before["state_dict"]["weight"], rtol=0, atol=0)
    for key, value in before["optimizer_states"][0]["state"][0].items():
        torch.testing.assert_close(saved["optimizer_states"][0]["state"][0][key], value, rtol=0, atol=0)
    assert saved["optimizer_states"][0]["param_groups"][0]["lr"] == before["optimizer_states"][0]["param_groups"][0]["lr"]
    assert saved["lr_schedulers"][0]["max_epochs"] == saved["hyper_parameters"]["max_epochs"] == 50
    assert saved["loops"] == before["loops"]


def test_extended_cosine_is_continuous_monotonic_and_reaches_floor():
    saved = fixture_checkpoint()
    initial_lr = saved["optimizer_states"][0]["param_groups"][0]["lr"]
    continuation.extend_checkpoint(saved, epochs=50, source_cfg=OLD)
    parameter = torch.nn.Parameter(torch.tensor(1.))
    optimizer = torch.optim.AdamW([dict(params=[parameter], lr=2e-6, name="main_backbone")])
    scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=0, max_epochs=50)
    optimizer.load_state_dict(saved["optimizer_states"][0])
    scheduler.load_state_dict(saved["lr_schedulers"][0])
    assert optimizer.param_groups[0]["lr"] == initial_lr
    assert scheduler._get_closed_form_lr()[0] == pytest.approx(initial_lr)
    rates = [initial_lr]
    for _ in range(44):
        optimizer.step(); scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
        assert scheduler._get_closed_form_lr()[0] == pytest.approx(rates[-1], abs=1e-15)
    assert all(a >= b >= 0 for a, b in zip(rates, rates[1:]))
    assert rates[1] / rates[0] > .98
    assert rates[-1] == pytest.approx(0., abs=1e-15)


@pytest.mark.parametrize("bad", ("partial", "updates", "scheduler", "epochs"))
def test_invalid_checkpoint_is_rejected(bad):
    saved = fixture_checkpoint()
    if bad == "partial": saved["loops"]["fit_loop"]["epoch_loop.batch_progress"]["is_last_batch"] = False
    if bad == "updates": saved["global_step"] -= 1
    if bad == "scheduler": saved["lr_schedulers"][0]["last_epoch"] = 5
    with pytest.raises(RuntimeError):
        continuation.extend_checkpoint(saved, epochs=6 if bad == "epochs" else 50, source_cfg=OLD)


def test_callback_relocation_handles_dict_keys_absolute_and_relative(tmp_path, monkeypatch):
    monkeypatch.setattr(continuation, "ROOT", tmp_path)
    old = tmp_path / "experiment_checkpoints/old"
    new = tmp_path / "experiment_checkpoints/new"
    saved = dict(callbacks=dict(best=dict(dirpath=str(old), best_model_path="experiment_checkpoints/old/best.ckpt",
                                       best_k_models={str(old / "best.ckpt"): torch.tensor(1.)})))
    continuation.relocate_callbacks(saved, old, new)
    best = saved["callbacks"]["best"]
    assert best["dirpath"] == str(new) and best["best_model_path"] == str(new / "best.ckpt")
    assert set(best["best_k_models"]) == {str(new / "best.ckpt")}


def test_native_lightning_epoch_end_resume_with_larger_microbatch(tmp_path):
    """Actual Trainer restore, not just a fabricated loop-state assertion."""
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader, TensorDataset
    from lightning.pytorch.callbacks import ModelCheckpoint

    class Toy(pl.LightningModule):
        def __init__(self, ceiling):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.))
            self.ceiling = ceiling
            self.seen = []

        def training_step(self, batch, idx):
            self.seen.append((self.current_epoch, idx, len(batch[0])))
            return (self.weight * batch[0]).square().mean()

        def configure_optimizers(self):
            opt = torch.optim.AdamW([self.weight], lr=2e-6)
            scheduler = LinearWarmupCosineAnnealingLR(opt, warmup_epochs=0, max_epochs=self.ceiling)
            return dict(optimizer=opt, lr_scheduler=scheduler)

    data = TensorDataset(torch.ones(32, 1))
    first = Toy(20)
    callback = ModelCheckpoint(dirpath=tmp_path, filename="source", save_top_k=1, every_n_epochs=1)
    trainer = pl.Trainer(max_epochs=2, accelerator="cpu", logger=False, enable_progress_bar=False,
                         enable_model_summary=False, accumulate_grad_batches=4, callbacks=[callback])
    trainer.fit(first, DataLoader(data, batch_size=2))
    saved = torch.load(callback.best_model_path, weights_only=False)
    assert saved["epoch"] == 1 and saved["global_step"] == 8
    saved["hyper_parameters"] = {}
    continuation.extend_checkpoint(saved, epochs=50, source_cfg=dict(samples_per_epoch=32, batch_size=2, accumulate=4, epochs=20))
    path = tmp_path / "prepared.ckpt"
    torch.save(saved, path)
    second = Toy(50)
    resumed = pl.Trainer(max_epochs=3, accelerator="cpu", logger=False, enable_progress_bar=False,
                         enable_model_summary=False, accumulate_grad_batches=2, enable_checkpointing=False)
    resumed.fit(second, DataLoader(data, batch_size=4), ckpt_path=path, weights_only=False)
    assert resumed.global_step == 12
    assert second.seen == [(2, i, 4) for i in range(8)]
    assert resumed.lr_scheduler_configs[0].scheduler.max_epochs == 50
