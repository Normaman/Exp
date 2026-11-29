import copy
import csv
import inspect
import json
from pathlib import Path

import pytest
import torch
import yaml

from experiments.sparse_attention import run, train
from experiments.sparse_attention.model import AdaIR, ARMS, TARGET
from experiments.sparse_attention.runtime import FREQUENCY_DEFINITION, VARIANTS
from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR

torch.set_num_threads(2)
TINY = dict(dim=8, num_blocks=[3, 1, 1, 1], num_refinement_blocks=2, heads=[1, 1, 2, 4])


def queue_args():
    args = run.parser().parse_args([])
    for key in ("study_fingerprint", "source_sha256", "training_data_sha256", "official_sha256"):
        setattr(args, key, key + "-test")
    return args


def experiment(monkeypatch, arm="tksa", **overrides):
    import train_experiment as shared
    defaults = shared.build_parser().parse_args([])
    renamed = dict(learning_rate="lr", new_module_learning_rate="new_module_lr", max_epochs="epochs",
                   cart_backbone_learning_rate="cart_backbone_lr")
    kwargs = {}
    for name, value in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name != "self" and hasattr(defaults, renamed.get(name, name)):
            kwargs[name] = getattr(defaults, renamed.get(name, name))
        elif name != "self" and value.default is inspect.Parameter.empty:
            raise AssertionError(name)
    source = FrequencyAdaIR(**TINY, configuration="original").state_dict()
    monkeypatch.setattr(shared, "load_model_weights", lambda p: source)
    monkeypatch.setattr(train, "load_model_weights", lambda p: source)
    monkeypatch.setattr(train, "FrequencyAdaIR", lambda **kw: FrequencyAdaIR(**TINY, **kw))
    monkeypatch.setattr(shared, "build_model", lambda *a, **kw: AdaIR(**TINY, configuration="sparse_attention_" + arm))
    kwargs.update(model_variant=VARIANTS[arm], init_backbone=Path("official.ckpt"),
        reference_backbone=Path("official.ckpt"), cart_backbone_scope="decoder_latent",
        cart_backbone_learning_rate=2e-6, learning_rate=5e-6, new_module_learning_rate=5e-5,
        cart_train_scope="frequency", max_epochs=15, warmup_epochs=0, warmup_start_lr=0,
        cart_task_weight=0., cart_balance_weight=0., study_fingerprint="recipe",
        source_sha256="source", training_data_sha256="data", official_sha256="weights")
    kwargs.update(overrides)
    return train.SparseAttentionExperiment(**kwargs)


@pytest.mark.parametrize("arm", ARMS)
def test_optimizer_scopes_official_metadata_and_l1(monkeypatch, tmp_path, arm):
    model = experiment(monkeypatch, arm)
    configured = model.configure_optimizers()
    groups = {g["name"]: g for g in configured["optimizer"].param_groups}
    parameters = dict(model.net.named_parameters())
    assert configured["lr_scheduler"]["interval"] == "step"
    assert groups["main_backbone"]["initial_lr"] == 2e-6
    assert groups["frequency_shared"]["initial_lr"] == 5e-6
    if arm == "dense":
        assert "new_modules" not in groups
    else:
        assert groups["new_modules"]["initial_lr"] == 5e-5
        assert {id(p) for p in groups["new_modules"]["params"]} == {
            id(p) for name, p in parameters.items() if model.net.is_adapter_parameter(name)}
        assert id(parameters[TARGET + ".qkv.weight"]) in {id(p) for p in groups["main_backbone"]["params"]}
    assert not parameters["encoder_level1.0.attn.qkv.weight"].requires_grad
    assert parameters["latent.0.attn.qkv.weight"].requires_grad
    assert parameters["refinement.1.ffn.project_in.weight"].requires_grad
    assert parameters["fre3.channel_cross_agg.q.weight"].requires_grad
    assert not any(name.startswith("_reference_net") for name in model.state_dict())
    logs = {}
    monkeypatch.setattr(model, "log", lambda k, v, **kw: logs.update({k: v}))
    image, target = torch.rand(1, 3, 24, 24), torch.rand(1, 3, 24, 24)
    loss = model.training_step(((['sample'], torch.tensor([3])), image, target), 0)
    torch.testing.assert_close(loss, torch.nn.functional.l1_loss(model.net(image).float(), target.float()))
    model.on_before_optimizer_step(configured["optimizer"])
    assert logs["lr_main_backbone"] == pytest.approx(2e-7)
    from lightning.pytorch.loggers import CSVLogger
    logger = CSVLogger(tmp_path, name=arm)
    logger.log_hyperparams(model.hparams_initial)
    logger.save()
    saved = yaml.load((Path(logger.log_dir) / "hparams.yaml").read_text(), Loader=yaml.BaseLoader)
    assert saved["frequency_definition"] == FREQUENCY_DEFINITION
    assert saved["loss"] == "final_L1_only"
    assert "official_msfn_version" not in saved
    assert "context_spatial_version" not in saved
    assert saved["sparse_attention_version"] == "1"


def test_resume_requires_same_model_recipe_data_and_weights(monkeypatch):
    model = experiment(monkeypatch)
    checkpoint = {"hyper_parameters": copy.deepcopy(dict(model.hparams)), "state_dict": model.state_dict()}
    model.on_save_checkpoint(checkpoint)
    model.on_load_checkpoint(checkpoint)
    for key in ("model_variant", "source_sha256", "training_data_sha256", "official_sha256",
                "max_epochs", "frequency_definition", "warmup_updates", "sparse_warmup_updates", "training_precision"):
        changed = copy.deepcopy(checkpoint)
        changed["hyper_parameters"][key] = "changed"
        with pytest.raises(RuntimeError, match=key):
            model.on_load_checkpoint(changed)


def test_step_schedule_ratios_and_resume_are_preserved():
    rates = [2e-6, 5e-6, 5e-5]
    def build():
        optimizer = torch.optim.AdamW([dict(params=[torch.nn.Parameter(torch.tensor(1.))], lr=lr) for lr in rates])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: train.lr_factor(step, 5760))
        return optimizer, scheduler
    optimizer, scheduler = build()
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([r * .1 for r in rates])
    for _ in range(500):
        optimizer.step()
        scheduler.step()
    resumed, resumed_schedule = build()
    resumed.load_state_dict(optimizer.state_dict())
    resumed_schedule.load_state_dict(scheduler.state_dict())
    assert resumed_schedule.last_epoch == 500
    for _ in range(10):
        optimizer.step(); scheduler.step()
        resumed.step(); resumed_schedule.step()
        assert [g["lr"] for g in resumed.param_groups] == [g["lr"] for g in optimizer.param_groups]
    assert train.lr_factor(384, 5760) == pytest.approx(1.)
    assert train.lr_factor(5760, 5760) == pytest.approx(.1)
    with pytest.raises(ValueError):
        train.lr_factor(0, 100, 384)


def test_checkpoint_score_cannot_discard_joint_gain_for_single_task_regression(monkeypatch):
    model = experiment(monkeypatch)
    captured = {}
    monkeypatch.setattr(model, "log_dict", lambda values, **kw: captured.update(values))

    def score(noise, rain, haze=0.):
        model.on_validation_epoch_start()
        for task in model._validation_stats:
            delta = noise if task in (0, 1, 2) else rain if task == 3 else haze if task == 4 else 0.
            model._validation_stats[task] = dict(count=1, psnr=30 + delta, base_psnr=30,
                                                ssim=.9, base_ssim=.9)
        model.on_validation_epoch_end()
        return dict(captured)

    acceptable = score(.02, .02)
    single_task = score(-.01, .20)
    haze_regression = score(.2, .2, -.1)
    assert single_task["val_raw_score"] > acceptable["val_raw_score"]
    assert acceptable["val_joint_feasible"] == 1
    assert acceptable["val_score"] > 0
    assert acceptable["val_score"] > single_task["val_score"]
    assert acceptable["val_score"] > haze_regression["val_score"]
    assert single_task["val_joint_feasible"] == haze_regression["val_joint_feasible"] == 0


def test_default_queue_and_resume_commands_are_matched():
    args = queue_args()
    assert args.phase == "train" and args.arms == ["tksa"]
    assert args.precision == "bf16-mixed"
    for arm in ARMS:
        command = run.train_command(args, dict(arm=arm, run_name="job"))
        option = lambda flag: command[command.index(flag) + 1]
        assert option("--init-backbone") == "ckpt/adair5d.ckpt"
        assert option("--epochs") == "15" and option("--samples-per-epoch") == "3072"
        assert option("--batch-size") == "2" and option("--accumulate-grad-batches") == "4"
        assert option("--precision") == "bf16-mixed"
        assert option("--sparse-warmup-updates") == "384"
        assert option("--cart-backbone-scope") == "decoder_latent"
        assert option("--cart-train-scope") == "frequency"
        assert option("--cart-task-weight") == option("--cart-balance-weight") == "0"
        assert float(option("--cart-backbone-lr")) == 2e-6
        assert float(option("--lr")) == 5e-6
        assert float(option("--new-module-lr")) == 5e-5
        resumed = run.train_command(args, dict(arm=arm, run_name="job"), resume=True)
        assert "--resume" in resumed and "--init-backbone" not in resumed
    with pytest.raises(SystemExit):
        run.parser().parse_args(["--precision", "16-mixed"])
    args.precision = "32-true"
    command = run.train_command(args, dict(arm="dense", run_name="job"))
    assert command[command.index("--precision") + 1] == "32-true"


def test_optimizer_posthook_tracks_real_updates_skips_and_resume(monkeypatch):
    model = experiment(monkeypatch, "tksa")
    optimizer = model.configure_optimizers()["optimizer"]
    logs = {}
    monkeypatch.setattr(model, "log", lambda name, value, **kwargs: logs.update({name: value}))
    parameter = model.net.decoder_level1[2].attn.mixture_logits

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = (parameter - .5).square().sum()
        loss.backward()
        return loss

    model.optimizer_step(0, 0, optimizer, closure)
    assert model._optimizer_attempted_steps == model._optimizer_successful_steps == 1
    assert model.net.get_sparse_progress() == pytest.approx(1 / 384)
    assert logs["optimizer_step_skipped"] == 0

    class SkipOptimizer:
        def step(self, closure):
            return closure()  # Mimic a scaler skip: the real optimizer is not called.

    model.optimizer_step(0, 1, SkipOptimizer(), closure)
    assert model._optimizer_attempted_steps == 2 and model._optimizer_successful_steps == 1
    assert model.net.get_sparse_progress() == pytest.approx(1 / 384)
    assert logs["optimizer_step_skipped"] == 1
    assert logs["optimizer_skipped_steps"] == 1
    checkpoint = dict(hyper_parameters=dict(model.hparams), global_step=2, state_dict=model.state_dict())
    model.on_save_checkpoint(checkpoint)
    model._optimizer_attempted_steps = model._optimizer_successful_steps = 0
    model.on_load_checkpoint(checkpoint)
    assert model._optimizer_attempted_steps == 2 and model._optimizer_successful_steps == 1
    checkpoint["global_step"] = 3
    with pytest.raises(RuntimeError, match="optimizer-step counters"):
        model.on_load_checkpoint(checkpoint)


def test_nonfinite_gradient_guard_stops_before_update_without_clipping(monkeypatch):
    model = experiment(monkeypatch, "tksa")
    optimizer = model.configure_optimizers()["optimizer"]
    monkeypatch.setattr(model, "log", lambda *a, **kw: None)
    parameter = model.net.decoder_level1[2].attn.mixture_logits
    parameter.grad = torch.full_like(parameter, 2.)
    model.on_before_optimizer_step(optimizer)
    assert (parameter.grad == 2.).all()
    before = parameter.detach().clone()
    parameter.grad = torch.full_like(parameter, float("inf"))
    with pytest.raises(RuntimeError, match="non-finite"):
        model.on_before_optimizer_step(optimizer)
    torch.testing.assert_close(parameter, before, atol=0, rtol=0)


def test_lightning_synthetic_cpu_checkpoint_resume_preserves_real_step_count(tmp_path, monkeypatch):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader, TensorDataset

    images = torch.rand(4, 3, 16, 16)
    loader = DataLoader(TensorDataset(torch.zeros(4), images, images * .9), batch_size=1, num_workers=0)

    def make_model():
        return experiment(monkeypatch, "tksa", max_epochs=2, updates_per_epoch=2,
                          warmup_updates=1, sparse_warmup_updates=2, training_precision="32-true")

    def trainer(epochs):
        callback = ModelCheckpoint(dirpath=tmp_path, filename="last", save_top_k=1,
            monitor=None, save_on_train_epoch_end=True, enable_version_counter=False)
        return pl.Trainer(max_epochs=epochs, accelerator="cpu", devices=1, precision="32-true",
            accumulate_grad_batches=2, callbacks=[callback], logger=False, num_sanity_val_steps=0,
            enable_model_summary=False, enable_progress_bar=False, log_every_n_steps=1)

    first_model, first_trainer = make_model(), trainer(1)
    first_trainer.fit(first_model, train_dataloaders=loader)
    checkpoint = tmp_path / "last.ckpt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 0 and saved["global_step"] == 2
    assert saved["sparse_attention_optimizer_steps"] == dict(attempted=2, successful=2)
    assert train.resume_epoch(checkpoint, 2) == 1

    resumed_model, second_trainer = make_model(), trainer(2)
    second_trainer.fit(resumed_model, train_dataloaders=loader, ckpt_path=checkpoint, weights_only=False)
    assert second_trainer.global_step == 4
    assert resumed_model._optimizer_attempted_steps == resumed_model._optimizer_successful_steps == 4
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 1 and saved["global_step"] == 4
    assert saved["sparse_attention_optimizer_steps"] == dict(attempted=4, successful=4)
    assert saved["lr_schedulers"][0]["last_epoch"] == 4


def status_files(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    args = queue_args()
    args.init_official = tmp_path / "official.ckpt"
    job = dict(arm="tksa", run_name="job")
    directory = tmp_path / "experiment_checkpoints/job"
    directory.mkdir(parents=True)
    (directory / "last.ckpt").touch()
    (directory / "best-macro-000--1.0000.ckpt").touch()
    logs = tmp_path / "experiment_logs/job/version_0"
    logs.mkdir(parents=True)
    data = run.expected_hparams(args, job)
    data.update(init_backbone=None, reference_backbone=str(args.init_official))
    path = logs / "hparams.yaml"
    path.write_text(yaml.safe_dump(data))
    return args, job, directory, path, data


def test_training_status_none_path_and_changed_recipe_fail_closed(tmp_path, monkeypatch):
    args, job, directory, path, data = status_files(tmp_path, monkeypatch)
    assert run.training_status(args, job) == "resume"
    (directory / "training_complete.json").write_text(json.dumps(dict(status="complete", requested_epochs=15,
        completed_epochs=15, global_step=15 * 384, checkpoint_policy="compact")))
    assert run.training_status(args, job) == "complete"
    data["haze_tolerance"] = None
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(RuntimeError, match="haze_tolerance"):
        run.training_status(args, job)
    assert run.recorded_path(["/", "tmp", "official.ckpt"]) == Path("/tmp/official.ckpt")
    assert run.recorded_path("null") is None


def test_evaluation_always_requests_trained_checkpoint_pngs_and_all_sample_ids(tmp_path):
    from experiments.sparse_attention.runtime import register
    register()
    args = queue_args()
    model = dict(id="tksa", variant=VARIANTS["tksa"], checkpoint=tmp_path / "negative-score-best.ckpt")
    dataset = next(dataset for dataset in common_datasets() if dataset[1] == "dehaze")
    parsed, command = run.evaluation_args(args, model, dataset, tmp_path)
    assert parsed.ckpt == model["checkpoint"]
    assert parsed.model_variant == VARIANTS["tksa"]
    assert parsed.save_images and parsed.resume_evaluation
    assert parsed.max_images == 0 and not parsed.amp
    assert parsed.data_root == tmp_path / "sample_data"
    assert command[2] == "experiments.sparse_attention.evaluate"


def common_datasets():
    return run.common.DATASETS


def test_fallback_selection_is_separate_from_trained_best(tmp_path, monkeypatch):
    args, job, directory, path, data = status_files(tmp_path, monkeypatch)
    metrics = path.parent / "metrics.csv"
    with metrics.open("w", newline="") as handle:
        fields = ["epoch", "val_score", "val_haze_feasible", "val_focus_improved"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(dict(epoch=0, val_score=-.2, val_haze_feasible=1, val_focus_improved=0))
    selected = run.selection(args, job)
    assert selected["selected_model"] == "official"
    assert selected["trained_best_score"] == -.2
    assert run.best_checkpoint(job).name == "best-macro-000--1.0000.ckpt"


def test_dry_run_does_not_write_or_launch_jobs(tmp_path, monkeypatch, capsys):
    args = queue_args()
    args.dry_run = True
    args.output_root = tmp_path / "results"
    monkeypatch.setattr(run, "configuration", lambda a: dict(source_sha256="s", training_data_sha256="d", official_sha256="w"))
    monkeypatch.setattr(run, "training_status", lambda *a: "new")
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **kw: pytest.fail("Dry-run launched a process"))
    run.run(args)
    assert not args.output_root.exists()
    assert "no writes" in capsys.readouterr().out


def test_resume_rejects_mid_epoch_checkpoint(tmp_path):
    path = tmp_path / "last.ckpt"
    torch.save(dict(epoch=2, global_step=3 * 384), path)
    assert train.resume_epoch(path, 384) == 3
    torch.save(dict(epoch=2, global_step=3 * 384 - 1), path)
    with pytest.raises(ValueError, match="completed-epoch"):
        train.resume_epoch(path, 384)


def test_sparse_schedule_validation_and_checkpoint_guard(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from experiments.sparse_attention.evaluate import require_full_sparse_checkpoint
    model = experiment(monkeypatch, sparse_warmup_updates=384)
    assert model.net.get_sparse_progress() == 0.
    assert train.sparse_progress(192, 384) == .5
    assert train.sparse_progress(1000, 384) == 1.
    assert train.sparse_progress(0, 0) == 1.
    checkpoint = dict(hyper_parameters=dict(model.hparams), global_step=0,
                      state_dict=copy.deepcopy(model.state_dict()))
    model.on_save_checkpoint(checkpoint)
    wrong = copy.deepcopy(checkpoint)
    wrong["state_dict"]["net.decoder_level1.2.attn.sparse_progress"].fill_(.5)
    with pytest.raises(RuntimeError, match="Sparse schedule"):
        model.on_load_checkpoint(wrong)
    path = tmp_path / "partial.ckpt"
    torch.save(checkpoint, path)
    with pytest.raises(RuntimeError, match="full sparse masking"):
        require_full_sparse_checkpoint(path)
    model._trainer = SimpleNamespace(sanity_checking=False)
    with pytest.raises(RuntimeError, match="complete sparse schedule"):
        model.on_validation_epoch_end()
    model._trainer = None
    checkpoint["state_dict"]["net.decoder_level1.2.attn.sparse_progress"].fill_(1.)
    torch.save(checkpoint, path)
    require_full_sparse_checkpoint(path)
    with pytest.raises(ValueError, match="first validation"):
        experiment(monkeypatch, sparse_warmup_updates=385)


def test_only_single_layer_mixture_parameters_get_new_learning_rate(monkeypatch):
    model = experiment(monkeypatch)
    optimizer = model.configure_optimizers()["optimizer"]
    new = next(group for group in optimizer.param_groups if group["name"] == "new_modules")
    names = {name for name, p in model.net.named_parameters()
             if any(p is candidate for candidate in new["params"])}
    assert names == {TARGET + ".mixture_logits"}
    assert sum(p.numel() for p in new["params"]) == 4
