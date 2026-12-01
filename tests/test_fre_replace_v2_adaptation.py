import copy
import json

import pytest
import torch

from experiments.local_band_transfer_v2.adaptation_last_run import (
    GROUPS, command, migrate, record_report, validate_adapted_checkpoint, parser, select_source,
)
from experiments.local_band_transfer_v2.adaptation_train import ConstantAdaptationLR
from utils.schedulers import LinearWarmupCosineAnnealingLR


def test_default_source_is_last_with_uniform_lr_and_twenty_additional_epochs(tmp_path):
    args = parser().parse_args([])
    assert args.source == "last" and args.additional_epochs == 20
    assert args.backbone_lr == args.frequency_lr == args.new_module_lr == 5e-6
    best = tmp_path / "best-macro-031-0.0026.ckpt"
    best.write_bytes(b"best weights")
    last = tmp_path / "last.ckpt"
    last.write_bytes(b"different last weights")
    assert select_source(tmp_path, "last") == (last, best)
    assert select_source(tmp_path, "best") == (best, best)
    last.unlink()
    with pytest.raises(FileNotFoundError): select_source(tmp_path, "last")


def test_completed_fifty_epoch_source_extends_to_seventy_with_uniform_lr():
    saved, cfg, _ = fixture_checkpoint()
    saved.update(epoch=49, global_step=50 * 384)
    saved["lr_schedulers"][0].update(last_epoch=50, _last_lr=[0.] * 3)
    for g in saved["optimizer_states"][0]["param_groups"]: g["lr"] = 0.
    rates = dict.fromkeys(GROUPS, 5e-6)
    transition = migrate(saved, cfg, rates, 20)
    assert transition["completed_epochs"] == 50 and transition["total_epochs"] == 70
    assert all(g["lr"] == 5e-6 for g in saved["optimizer_states"][0]["param_groups"])
    assert saved["lr_schedulers"][0]["max_epochs"] == 70


def fixture_checkpoint():
    parameters = [torch.nn.Parameter(torch.tensor([1.])) for _ in GROUPS]
    opt = torch.optim.AdamW([dict(params=[p], name=n, lr=1e-6) for p, n in zip(parameters, GROUPS)])
    scheduler = LinearWarmupCosineAnnealingLR(opt, warmup_epochs=0, max_epochs=50)
    for _ in range(32):
        sum(p.square().sum() for p in parameters).backward()
        opt.step(); opt.zero_grad(); scheduler.step()
    saved = dict(epoch=31, global_step=32 * 384,
        state_dict={f"p{i}": p.detach().clone() for i, p in enumerate(parameters)},
        optimizer_states=[opt.state_dict()], lr_schedulers=[scheduler.state_dict()],
        hyper_parameters=dict(max_epochs=50, model_variant="cart_ablation_fre_replace_v2_proposal"),
        callbacks={"historical": "keep"},
        loops={"fit_loop": {"epoch_loop.batch_progress": dict(is_last_batch=True, current=dict(completed=384))}})
    cfg = dict(epochs=50, batch_size=8, accumulate=1, source_recipe=dict(samples_per_epoch=3072))
    rates = dict(zip(GROUPS, [5e-6, 3e-5, 2e-6]))
    return saved, cfg, rates


def test_migrate_keeps_weights_moments_loop_counts_and_uses_additional_budget():
    saved, cfg, rates = fixture_checkpoint()
    before = copy.deepcopy(saved)
    transition = migrate(saved, cfg, rates, 20)
    assert transition["total_epochs"] == 52 and transition["completed_epochs"] == 32
    assert saved["global_step"] == before["global_step"]
    assert saved["loops"] == before["loops"] and saved["callbacks"] == before["callbacks"]
    for key in saved["state_dict"]:
        assert torch.equal(saved["state_dict"][key], before["state_dict"][key])
    for i, state in saved["optimizer_states"][0]["state"].items():
        for key, value in state.items():
            assert torch.equal(value, before["optimizer_states"][0]["state"][i][key])
    phase = dict(transition=transition)
    validate_adapted_checkpoint(saved, phase)
    saved["optimizer_states"][0]["param_groups"][0]["lr"] *= .5
    with pytest.raises(RuntimeError, match="learning rates"):
        validate_adapted_checkpoint(saved, phase)


def test_restored_scheduler_stays_fixed_through_ceiling_and_second_resume():
    saved, cfg, rates = fixture_checkpoint()
    migrate(saved, cfg, rates, 20)
    opt = torch.optim.AdamW([dict(params=[torch.nn.Parameter(torch.ones(1))], name=n, lr=rates[n]) for n in GROUPS])
    scheduler = ConstantAdaptationLR(opt, warmup_epochs=0, max_epochs=52)
    opt.load_state_dict(saved["optimizer_states"][0]); scheduler.load_state_dict(saved["lr_schedulers"][0])
    for i in range(20):
        opt.step(); scheduler.step()
        assert [g["lr"] for g in opt.param_groups] == [rates[n] for n in GROUPS]
        if i == 5:
            second = ConstantAdaptationLR(opt, warmup_epochs=0, max_epochs=52)
            second.load_state_dict(scheduler.state_dict()); scheduler = second
    assert scheduler.last_epoch == 52


@pytest.mark.parametrize("mutation", ["partial", "step", "scheduler", "group"])
def test_reject_invalid_sources(mutation):
    saved, cfg, rates = fixture_checkpoint()
    if mutation == "partial": saved["loops"]["fit_loop"]["epoch_loop.batch_progress"]["is_last_batch"] = False
    if mutation == "step": saved["global_step"] -= 1
    if mutation == "scheduler": saved["lr_schedulers"][0]["last_epoch"] -= 1
    if mutation == "group": saved["optimizer_states"][0]["param_groups"][0]["name"] = "unexpected"
    with pytest.raises(RuntimeError): migrate(saved, cfg, rates, 20)


def test_reporting_compares_two_windows_without_changing_recipe(tmp_path, capsys):
    path = tmp_path / "history.json"
    cfg = dict(report_path=str(path), transition=dict(completed_epochs=32, target_group_lrs=dict(main_backbone=2e-6)))
    before = copy.deepcopy(cfg)
    for epoch in range(33, 43):
        stats = {3: dict(count=20, psnr=20 * (38 + epoch / 100), base_psnr=20 * 38, ssim=19.6)}
        record_report(cfg, epoch, stats, {3: "derain"})
    output = capsys.readouterr().out.splitlines()
    assert len(output) == 2 and '"change_from_previous5"' in output[-1]
    assert len(json.loads(path.read_text())) == 10 and cfg == before
    # On resume, replace a repeated validation epoch instead of double counting.
    record_report(cfg, 42, stats, {3: "derain"})
    assert len(json.loads(path.read_text())) == 10


def test_resume_command_uses_pinned_phase_and_explicit_group_lrs(tmp_path):
    old = dict(train_root="/data/Train", lists_root="/data/lists", seed=20261201, samples_per_epoch=3072,
        sampling="uniform_restoration", tasks=["denoise_25", "derain", "dehaze", "deblur", "enhance"],
        patch_size=192, num_workers=2, precision="bf16-mixed", lr=5e-6, backbone_lr=2e-6,
        new_module_lr=3e-5, backbone_scope="decoder_latent", validation_fraction=.1, init_ckpt="/official.ckpt")
    cfg = dict(source_recipe=old, run_name="adapt", model_variant="cart_ablation_fre_replace_v2_proposal",
        epochs=52, batch_size=8, accumulate=1, checkpoint_directory=str(tmp_path),
        prepared_checkpoint=str(tmp_path / "prepared.ckpt"))
    argv = command(cfg, tmp_path / "continuation.json", resume=True)
    for option, value in [("--epochs", "52"), ("--batch-size", "8"), ("--accumulate-grad-batches", "1"),
                          ("--cart-backbone-lr", "2e-06"), ("--new-module-lr", "3e-05")]:
        assert argv[argv.index(option) + 1] == value
    assert argv[argv.index("-m") + 1].endswith("adaptation_train")
    assert argv[argv.index("--resume") + 1] == str(tmp_path / "last.ckpt")
    assert "--init-backbone" not in argv


def test_native_lightning_adaptation_keeps_adam_state_and_resumes_at_next_epoch(tmp_path):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader, TensorDataset

    rates = dict(zip(GROUPS, [5e-6, 3e-5, 2e-6]))

    class Tiny(pl.LightningModule):
        def __init__(self, fixed=False, transition=None):
            super().__init__()
            self.values = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(1)) for _ in GROUPS])
            self.fixed, self.transition = fixed, transition
            self.seen, self.seen_lrs, self.initial_moments = [], [], None
            self.save_hyperparameters(dict(max_epochs=5 if fixed else 50,
                model_variant="cart_ablation_fre_replace_v2_proposal"))

        def training_step(self, batch, index):
            return sum(v.square().sum() for v in self.values)

        def on_train_start(self):
            self.initial_moments = copy.deepcopy(self.trainer.optimizers[0].state_dict()["state"])

        def on_train_epoch_start(self):
            self.seen.append(self.current_epoch)
            self.seen_lrs.append([g["lr"] for g in self.trainer.optimizers[0].param_groups])

        def on_save_checkpoint(self, checkpoint):
            if self.transition is not None:
                checkpoint["fre_replace_v2_adaptation"] = self.transition

        def configure_optimizers(self):
            opt = torch.optim.AdamW([dict(params=[v], name=n, lr=rates[n] if self.fixed else 1e-6)
                                    for v, n in zip(self.values, GROUPS)])
            cls = ConstantAdaptationLR if self.fixed else LinearWarmupCosineAnnealingLR
            sched = cls(opt, warmup_epochs=0, max_epochs=5 if self.fixed else 50)
            return dict(optimizer=opt, lr_scheduler=dict(scheduler=sched, interval="epoch"))

    options = dict(accelerator="cpu", devices=1, logger=False,
                   enable_progress_bar=False, enable_model_summary=False, default_root_dir=str(tmp_path))
    loader = DataLoader(TensorDataset(torch.ones(16, 1)), batch_size=8)
    source = Tiny()
    callback = ModelCheckpoint(dirpath=tmp_path / "source", save_top_k=1, every_n_epochs=1)
    trainer = pl.Trainer(max_epochs=2, callbacks=[callback], **options)
    trainer.fit(source, loader)
    checkpoint = callback.best_model_path
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(epochs=50, batch_size=8, accumulate=1, source_recipe=dict(samples_per_epoch=16))
    transition = migrate(saved, cfg, rates, 3)
    expected_state = copy.deepcopy(saved["optimizer_states"][0]["state"])
    torch.save(saved, checkpoint)
    resumed = Tiny(fixed=True, transition=transition)
    callback = ModelCheckpoint(dirpath=tmp_path / "resumed", save_top_k=1, every_n_epochs=1)
    trainer = pl.Trainer(max_epochs=5, callbacks=[callback], **options)
    trainer.fit(resumed, loader, ckpt_path=checkpoint)
    assert resumed.seen == [2, 3, 4] and trainer.global_step == 10
    assert resumed.seen_lrs == [[rates[n] for n in GROUPS]] * 3
    for i, state in expected_state.items():
        for name, value in state.items():
            assert torch.equal(value, resumed.initial_moments[i][name])
    validate_adapted_checkpoint(torch.load(callback.best_model_path, map_location="cpu", weights_only=False),
                                dict(transition=transition))
