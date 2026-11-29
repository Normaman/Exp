import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.trainer.states import TrainerFn

from train_experiment import CompactCheckpointResume, build_parser, make_checkpoint_callbacks


def test_compact_default_has_only_macro_and_full_rolling_checkpoint(tmp_path):
    assert build_parser().parse_args([]).checkpoint_policy == "compact"
    callbacks = make_checkpoint_callbacks(tmp_path, model_variant="cart_ablation_frequency",
                                          validation_fraction=.1, checkpoint_every=3)
    assert len(callbacks) == 2
    best, last = callbacks
    assert isinstance(best, ModelCheckpoint) and isinstance(last, ModelCheckpoint)
    assert best.monitor == "val_score" and best.save_top_k == 1
    assert best._save_on_train_epoch_end is False
    assert last.monitor is None and last.filename == "last" and last.save_top_k == 1
    assert last._save_on_train_epoch_end is True and not last._enable_version_counter
    assert not best.save_weights_only and not last.save_weights_only


def test_no_validation_still_saves_full_last_and_legacy_is_explicit_opt_in(tmp_path):
    callbacks = make_checkpoint_callbacks(tmp_path, model_variant="original", validation_fraction=0)
    assert len(callbacks) == 1 and callbacks[0].filename == "last"
    callbacks = make_checkpoint_callbacks(tmp_path, model_variant="original", validation_fraction=.1,
                                          checkpoint_every=3, policy="legacy")
    assert len(callbacks) == 8
    assert {c.monitor for c in callbacks} == {None, "val_score", "val_delta_psnr_denoise",
        "val_delta_psnr_derain", "val_delta_psnr_dehaze", "val_delta_psnr_deblur", "val_delta_psnr_enhance"}
    with pytest.raises(ValueError, match="positive"):
        make_checkpoint_callbacks(tmp_path, model_variant="original", validation_fraction=.1, checkpoint_every=0)


def synthetic_trainer(directory, callbacks):
    class Strategy:
        def broadcast(self, value):
            return value
        def reduce_boolean_decision(self, value, all=False):
            return value
        def remove_checkpoint(self, path):
            os.unlink(path)
    trainer = SimpleNamespace(fast_dev_run=False, state=SimpleNamespace(fn=TrainerFn.FITTING),
                              sanity_checking=False, current_epoch=0, global_step=1,
                              callback_metrics={}, is_global_zero=True, loggers=[],
                              strategy=Strategy(), callbacks=callbacks, ckpt_path=None,
                              default_root_dir=str(directory))
    def save(path, weights_only):
        torch.save(dict(epoch=trainer.current_epoch, global_step=trainer.global_step,
                        state_dict={"synthetic_weight": torch.tensor([2.])},
                        optimizer_states=[{"momentum": torch.tensor([3.])}],
                        lr_schedulers=[{"last_epoch": trainer.current_epoch}],
                        callbacks={callback.state_key: callback.state_dict() for callback in callbacks}), path)
    trainer.save_checkpoint = save
    return trainer


def test_three_epoch_save_hooks_keep_two_files_and_last_has_current_best_state(tmp_path):
    callbacks = make_checkpoint_callbacks(tmp_path, model_variant="original", validation_fraction=.1)
    best, last = callbacks
    trainer = synthetic_trainer(tmp_path, callbacks)
    for epoch, score in enumerate((.1, .5, .2)):
        trainer.current_epoch, trainer.global_step = epoch, epoch+1
        trainer.callback_metrics = {"val_score": torch.tensor(score)}
        best.on_validation_end(trainer, None)
        last.on_train_epoch_end(trainer, None)
        payload = torch.load(tmp_path / "last.ckpt", weights_only=True)
        assert payload["epoch"] == epoch and payload["optimizer_states"]
        assert payload["lr_schedulers"][0]["last_epoch"] == epoch
        saved = payload["callbacks"][best.state_key]
        assert saved["best_model_score"].item() == pytest.approx(max((.1, .5, .2)[:epoch+1]))
        assert Path(saved["best_model_path"]).is_file()
        assert len(list(tmp_path.glob("best-macro-*.ckpt"))) == 1
        assert len(list(tmp_path.glob("*.ckpt"))) == 2


def test_resume_repairs_legacy_stale_macro_metadata_without_loading_earlier_weights(tmp_path):
    base_callbacks = make_checkpoint_callbacks(tmp_path, model_variant="original", validation_fraction=.1)
    best, last = base_callbacks
    trainer = synthetic_trainer(tmp_path, base_callbacks)
    trainer.callback_metrics = {"val_score": torch.tensor(.5)}
    best.on_validation_end(trainer, None)
    correct = best.state_dict()
    stale = {**correct, "best_model_path": str(tmp_path / "best-macro-previous.ckpt"),
             "best_model_score": torch.tensor(.1)}
    retired = "ModelCheckpoint{'monitor': 'val_delta_psnr_dehaze', 'mode': 'max'}"
    weight, optimizer, scheduler = {"current": torch.tensor([123.])}, [{"step": 768}], [{"last_epoch": 2}]
    checkpoint = dict(state_dict=weight, optimizer_states=optimizer, lr_schedulers=scheduler,
                      epoch=1, global_step=768,
                      callbacks={best.state_key: stale, retired: {}, "OtherCallback": {"keep": True}})
    compatibility = CompactCheckpointResume(best)
    trainer.callbacks = [compatibility, *base_callbacks]
    before = {p: p.stat().st_mtime_ns for p in tmp_path.glob("*.ckpt")}
    compatibility.on_load_checkpoint(trainer, None, checkpoint)
    assert checkpoint["state_dict"] is weight and checkpoint["optimizer_states"] is optimizer
    assert checkpoint["lr_schedulers"] is scheduler and checkpoint["global_step"] == 768
    assert retired not in checkpoint["callbacks"] and checkpoint["callbacks"]["OtherCallback"] == {"keep": True}
    best.load_state_dict(checkpoint["callbacks"][best.state_key])
    assert best.best_model_score.item() == pytest.approx(.5)
    assert Path(best.best_model_path).is_file()
    assert before == {p: p.stat().st_mtime_ns for p in tmp_path.glob("*.ckpt")}


def test_resume_does_not_guess_between_multiple_existing_macro_bests(tmp_path):
    callbacks = make_checkpoint_callbacks(tmp_path, model_variant="original", validation_fraction=.1, resume=True)
    assert isinstance(callbacks[0], CompactCheckpointResume)
    (tmp_path / "best-macro-001.ckpt").touch()
    (tmp_path / "best-macro-002.ckpt").touch()
    with pytest.raises(RuntimeError, match="Multiple best-macro"):
        callbacks[0].on_load_checkpoint(SimpleNamespace(callbacks=callbacks), None, {"callbacks": {}})
