import csv
import inspect
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import pytest
import torch

from net.model_original import AdaIR as Original
from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from experiments.official_msfn.model import AdaIR, ARMS
from experiments.official_msfn.data import EpochWeightedSampler, EpochDataset
from experiments.official_msfn.train import OfficialExperiment, lr_factor

KWARGS = dict(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=2, heads=[1, 1, 2, 4])


def original():
    torch.manual_seed(83)
    model = Original(**KWARGS)
    with torch.no_grad():
        for i in (1, 2, 3):
            getattr(model, f"fre{i}").para1.fill_(.1)
    return model.eval()


def tiny(arm):
    return AdaIR(**KWARGS, task_dim=8, configuration=f"official_msfn_{arm}")


@pytest.mark.parametrize("arm", ARMS)
def test_official_migration_no_rgb_and_amp_roundtrip(arm):
    source = original().state_dict()
    model = tiny(arm).eval()
    report = model.load_state_dict(source, strict=False)
    assert not report.unexpected_keys
    assert all(k.startswith(model.allowed_missing_from_original()) for k in report.missing_keys)
    assert not any(k.startswith(("state_", "task_feature.", "task_classifier.")) for k in model.state_dict())
    assert not any("experts" in k or "local_update" in k for k in model.state_dict())
    for key, value in source.items():
        if arm != "control" and key.startswith(model.replacement_prefixes):
            continue
        torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
    image = torch.rand(1, 3, 32, 40)
    if arm == "control":
        reference = FrequencyAdaIR(**KWARGS, task_dim=8, configuration="frequency_fixed").eval()
        reference.load_state_dict(source, strict=False)
        with torch.no_grad():
            torch.testing.assert_close(model(image), reference(image), rtol=0, atol=0)
    native = tiny(arm).eval()
    native.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(native(image), model(image), rtol=0, atol=0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = torch.nn.functional.l1_loss(model(image).float(), torch.rand_like(image))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_bad_rgb_cross_arm_incomplete_and_nonzero_cutoff_fail_closed():
    source = original().state_dict()
    with pytest.raises(RuntimeError, match="strict=False"):
        tiny("multi").load_state_dict(source)
    bad = source.copy()
    del bad["output.weight"]
    with pytest.raises(RuntimeError, match="complete official"):
        tiny("multi").load_state_dict(bad, strict=False)
    from experiments.restoration_state.model import AdaIR as RGB
    rgb = RGB(**KWARGS, task_dim=8, configuration="state_rgb")
    with pytest.raises(RuntimeError, match="NOT RGB"):
        tiny("multi").load_state_dict(rgb.state_dict(), strict=False)
    with pytest.raises(RuntimeError, match="different official MSFN arm"):
        tiny("multi").load_state_dict(tiny("single").state_dict(), strict=False)
    bad = tiny("multi").state_dict()
    del bad["output.weight"]
    with pytest.raises(RuntimeError, match="Incomplete native"):
        tiny("multi").load_state_dict(bad, strict=False)
    bad = tiny("multi").state_dict()
    bad["fre3.band_cutoff.2.bias"].fill_(.1)
    with pytest.raises(RuntimeError, match="learned cutoff"):
        tiny("multi").load_state_dict(bad)


def test_schedule_preserves_group_ratios_warmup_peak_and_floor():
    rates = [1e-6, 5e-5, 5e-7]
    optimizer = torch.optim.AdamW([dict(params=[torch.nn.Parameter(torch.zeros(()))], lr=lr) for lr in rates])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, 5760))
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([r * .1 for r in rates])
    for step in range(5760):
        for base, group in zip(rates, optimizer.param_groups):
            assert group["lr"] == pytest.approx(base * lr_factor(step, 5760))
        if step == 384:
            assert [g["lr"] for g in optimizer.param_groups] == pytest.approx(rates)
        optimizer.step()
        scheduler.step()
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([r * .1 for r in rates])
    with pytest.raises(ValueError):
        lr_factor(0, 100, 200)
    with pytest.raises(ValueError):
        lr_factor(0, 100, 0, 0, .1)


def test_step_schedule_resume_does_not_rewarm():
    def create():
        p = torch.nn.Parameter(torch.tensor(1.))
        optimizer = torch.optim.AdamW([dict(params=[p], lr=5e-7)])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, 30, 4))
        return p, optimizer, scheduler
    p, optimizer, scheduler = create()
    for _ in range(12):
        optimizer.zero_grad();p.square().backward();optimizer.step();scheduler.step()
    saved_optimizer, saved_scheduler = optimizer.state_dict(), scheduler.state_dict()
    q, resumed, schedule = create()
    resumed.load_state_dict(saved_optimizer)
    schedule.load_state_dict(saved_scheduler)
    assert resumed.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    assert schedule.last_epoch == 12
    for _ in range(5):
        optimizer.step();scheduler.step()
        resumed.step();schedule.step()
        assert resumed.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]


def test_sampler_resume_exact_epoch_and_draws():
    weights = [.1, .3, .2, .4]
    first = EpochWeightedSampler(weights, 80, 39)
    first.set_epoch(5)
    expected = list(first)
    resumed = EpochWeightedSampler(weights, 80, 39)
    resumed.set_epoch(5)
    assert list(resumed) == expected
    resumed.set_epoch(6)
    assert list(resumed) != expected
    assert all(isinstance(k, tuple) and len(k) == 3 and k[2] == 5 for k in expected)


def make_dataset(tmp_path):
    from train_experiment import build_parser
    directory = tmp_path / "train"
    directory.mkdir()
    lists = tmp_path / "lists/noisy"
    lists.mkdir(parents=True)
    image = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
    for i in range(4):
        Image.fromarray(np.roll(image, i, axis=0)).save(directory / f"{i}.png")
    (lists / "denoise.txt").write_text("\n".join(f"{i}.png" for i in range(4)))
    args = build_parser().parse_args([])
    args.de_type = ["denoise_50"]
    args.data_file_dir = str(tmp_path / "lists") + "/"
    args.denoise_dir = str(directory) + "/"
    args.validation_fraction = 0
    args.seed = 39
    args.patch_size = 16
    args.samples_per_epoch = 8
    args.sampling_strategy = "original_profile"
    args.dataset_split = "train"
    return EpochDataset(args)


def test_augmentation_resume_independent_of_rng_and_worker_count(tmp_path):
    from torch.utils.data import DataLoader
    dataset = make_dataset(tmp_path)
    dataset.sampler.set_epoch(3)
    key = list(dataset.sampler)[0]
    first = dataset[key]
    random.seed(900);np.random.seed(900);torch.manual_seed(900)
    second = dataset[key]
    torch.testing.assert_close(first[1], second[1], rtol=0, atol=0)
    torch.testing.assert_close(first[2], second[2], rtol=0, atol=0)
    changed = dataset[(key[0], key[1] + 1, key[2])]
    assert not torch.equal(first[1], changed[1])
    expected = list(DataLoader(dataset, sampler=dataset.sampler, batch_size=2, num_workers=0))
    actual = list(DataLoader(dataset, sampler=dataset.sampler, batch_size=2, num_workers=2))
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a[1], b[1], rtol=0, atol=0)
        torch.testing.assert_close(a[2], b[2], rtol=0, atol=0)


def experiment_kwargs(monkeypatch, arm="multi", epochs=15, **extra):
    import train_experiment as shared
    import experiments.official_msfn.train as train
    defaults = shared.build_parser().parse_args([])
    rename = dict(learning_rate="lr", new_module_learning_rate="new_module_lr", max_epochs="epochs",
                  cart_backbone_learning_rate="cart_backbone_lr")
    kwargs = {}
    for name, value in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name != "self" and hasattr(defaults, rename.get(name, name)):
            kwargs[name] = getattr(defaults, rename.get(name, name))
        elif name != "self" and value.default is inspect.Parameter.empty:
            raise AssertionError(name)
    source = original().state_dict()
    monkeypatch.setattr(shared, "load_model_weights", lambda p: source)
    monkeypatch.setattr(train, "load_model_weights", lambda p: source)
    monkeypatch.setattr(train, "FrequencyAdaIR", lambda **kw: FrequencyAdaIR(**KWARGS, task_dim=8, **kw))
    def build(*a, **kw):
        model = tiny(arm)
        model.load_state_dict(source, strict=False)
        return model
    monkeypatch.setattr(shared, "build_model", build)
    kwargs.update(model_variant=f"cart_ablation_official_msfn_{arm}", init_backbone=Path("official.ckpt"),
                  reference_backbone=Path("official.ckpt"), cart_backbone_scope="decoder_latent",
                  cart_backbone_learning_rate=5e-7, learning_rate=1e-6,
                  new_module_learning_rate=5e-5, cart_train_scope="frequency", max_epochs=epochs,
                  warmup_epochs=0, warmup_start_lr=0, cart_task_weight=0., cart_balance_weight=0.)
    kwargs.update(extra)
    return kwargs


def test_actual_optimizer_groups_l1_only_and_hparams_snapshot(monkeypatch, tmp_path):
    experiment = OfficialExperiment(**experiment_kwargs(monkeypatch))
    configured = experiment.configure_optimizers()
    assert configured["lr_scheduler"]["interval"] == "step"
    groups = {g["name"]: g for g in configured["optimizer"].param_groups}
    params = dict(experiment.net.named_parameters())
    assert groups["main_backbone"]["initial_lr"] == 5e-7
    assert groups["frequency_shared"]["initial_lr"] == 1e-6
    assert groups["new_modules"]["initial_lr"] == 5e-5
    assert {id(p) for p in groups["new_modules"]["params"]} == {
        id(p) for n, p in params.items() if experiment.net.is_adapter_parameter(n)}
    assert not params["encoder_level1.0.attn.qkv.weight"].requires_grad
    assert params["latent.0.attn.qkv.weight"].requires_grad
    assert not params["fre3.band_cutoff.2.weight"].requires_grad
    assert all(p.requires_grad for g in groups.values() for p in g["params"])
    assert not any(k.startswith("_reference_net") for k in experiment.state_dict())
    logs = {}
    monkeypatch.setattr(experiment, "log", lambda k, v, **kw: logs.update({k: v}))
    image, clean = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
    batch = ((["sample"], torch.tensor([3])), image, clean)
    loss = experiment.training_step(batch, 0)
    torch.testing.assert_close(loss, torch.nn.functional.l1_loss(experiment.net(image), clean))
    experiment.on_before_optimizer_step(configured["optimizer"])
    assert logs["lr_main_backbone"] == pytest.approx(5e-8)
    from lightning.pytorch.loggers import CSVLogger
    import yaml
    logger = CSVLogger(tmp_path, name="metadata")
    logger.log_hyperparams(experiment.hparams_initial);logger.save()
    saved = yaml.load((Path(logger.log_dir) / "hparams.yaml").read_text(), Loader=yaml.BaseLoader)
    assert saved["loss"] == "final_L1_only" and saved["official_msfn_version"] == "1"
    assert saved["frequency_definition"] == "fixed_soft_cutoff_0.12"


def test_queue_defaults_distinguish_pretrained_and_new_rates():
    from experiments.official_msfn import run
    args = run.parser().parse_args([])
    cmd = run.train_command(args, dict(arm="multi", run_name="test"))
    value = lambda key: cmd[cmd.index(key) + 1]
    assert value("--init-backbone") == "ckpt/adair5d.ckpt"
    assert float(value("--cart-backbone-lr")) == 5e-7
    assert float(value("--lr")) == 1e-6
    assert float(value("--new-module-lr")) == 5e-5
    assert value("--warmup-epochs") == "0" and value("--warmup-updates") == "384"
    assert value("--sampling-strategy") == "original_profile"
    assert int(value("--batch-size")) * int(value("--accumulate-grad-batches")) == 8
    assert value("--samples-per-epoch") == "3072"


def test_serial_suite_resumes_without_reading_any_rgb_checkpoint(monkeypatch, tmp_path):
    from experiments.official_msfn import run
    source = tmp_path / "official.ckpt"
    source.touch()
    args = run.parser().parse_args(["--init-official", str(source), "--output-root", str(tmp_path / "out"),
                                   "--tasks", "denoise", "derain"])
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "ensure_gpu_idle", lambda: None)
    monkeypatch.setattr(run, "configuration", lambda *a: {"version": 1})
    states = {arm: ("resume" if arm == "control" else "new") for arm in ARMS}
    monkeypatch.setattr(run, "training_status", lambda a, j: states[j["arm"]])
    monkeypatch.setattr(run, "validation_best", lambda j: None)
    monkeypatch.setattr(run, "best_checkpoint", lambda j: tmp_path / f"{j['arm']}.ckpt")
    def no_rgb(*a):
        raise AssertionError("Must not reuse legacy RGB results")
    monkeypatch.setattr(run.common, "reusable_reference", no_rgb)
    calls, done = [], set()
    def read(directory, parsed, dataset):
        if (parsed.model_variant, dataset[0]) in done:
            return [dict(dataset=dataset[0], input="/same/scene.png", psnr=30., ssim=.9)]
        return None
    monkeypatch.setattr(run.common, "read_piece", read)
    def execute(command, **kw):
        calls.append(command)
        variant = command[command.index("--model-variant") + 1]
        if command[2].endswith(".train"):
            states[variant.removeprefix("cart_ablation_official_msfn_")] = "complete"
        else:
            assert command[2] == "experiments.official_msfn.evaluate"
            assert "--save-images" in command
            result = command[command.index("--result-name") + 1]
            done.add((variant, result.split("--", 1)[1]))
    monkeypatch.setattr(run.subprocess, "run", execute)
    run.run(args)
    assert len(calls) == 3 + 4 * 4
    assert "--resume" in calls[0]
    assert all(c[2].endswith(".train") for c in calls[:3])
    selections = json.loads((tmp_path / "out/official-msfn-v1-b2/selection.json").read_text())
    assert all(c["selected"]["model"] == "official" for c in selections["choices"])
    calls.clear()
    run.run(args)
    assert not calls
    args.output_root = tmp_path / "dry"
    args.dry_run = True
    run.run(args)
    assert not args.output_root.exists()


def test_completed_epoch_resume_initializes_sampler_before_worker_prefetch(tmp_path):
    from experiments.official_msfn.train import resume_epoch
    path = tmp_path / "resume.ckpt"
    torch.save(dict(epoch=2, global_step=1152), path)
    assert resume_epoch(path, 384) == 3
    torch.save(dict(epoch=2, global_step=1000), path)
    with pytest.raises(ValueError, match="completed-epoch"):
        resume_epoch(path, 384)


def test_lightning_l1_step_lr_compact_checkpoints_and_epoch_resume(monkeypatch, tmp_path):
    import lightning.pytorch as pl
    import train_experiment as shared
    from torch.utils.data import DataLoader, Dataset
    kwargs = experiment_kwargs(monkeypatch, epochs=3, updates_per_epoch=2, warmup_updates=2)
    generator = torch.Generator().manual_seed(93)
    samples = [((f"synthetic{task}", task), torch.rand(3, 16, 16, generator=generator),
                torch.rand(3, 16, 16, generator=generator)) for task in range(7)]
    class Tokens(Dataset):
        def __init__(self):
            self.keys = []
        def __len__(self):
            return 1
        def __getitem__(self, key):
            self.keys.append(key)
            return samples[3]
    def trainloader(epoch=0):
        data = Tokens()
        sampler = EpochWeightedSampler([1.], 2, 93)
        sampler.set_epoch(epoch)
        return DataLoader(data, batch_size=1, sampler=sampler)
    valloader = DataLoader(samples, batch_size=1)
    directory = tmp_path / "checkpoints"
    def callbacks(resume=False):
        return shared.make_checkpoint_callbacks(directory,
            model_variant=kwargs["model_variant"], validation_fraction=.1, policy="compact", resume=resume)
    options = dict(accelerator="cpu", devices=1, logger=False, enable_progress_bar=False,
                   enable_model_summary=False, num_sanity_val_steps=0, log_every_n_steps=1)
    logger = pl.loggers.CSVLogger(str(tmp_path), name="logs")
    first = pl.Trainer(max_epochs=1, callbacks=callbacks(), **{**options, "logger": logger})
    first.fit(OfficialExperiment(**kwargs), train_dataloaders=trainloader(), val_dataloaders=valloader)
    last = directory / "last.ckpt"
    payload = torch.load(last, map_location="cpu", weights_only=False)
    assert payload["lr_schedulers"][0]["last_epoch"] == 2
    assert payload["hyper_parameters"]["loss"] == "final_L1_only"
    resumed_data = trainloader(epoch=1)
    second = pl.Trainer(max_epochs=2, callbacks=callbacks(True), **options)
    model = OfficialExperiment(**kwargs)
    second.fit(model, train_dataloaders=resumed_data, val_dataloaders=valloader,
               ckpt_path=last, weights_only=False)
    assert second.global_step == 4
    assert all(key[2] == 1 for key in resumed_data.dataset.keys)
    assert second.lr_scheduler_configs[0].scheduler.last_epoch == 4
    groups = {g["name"]: g for g in second.optimizers[0].param_groups}
    assert groups["main_backbone"]["lr"] == pytest.approx(5e-7 * lr_factor(4, 6, 2))
    weight = model.net.refinement[1].ffn.project_out.weight
    assert int(second.optimizers[0].state[weight]["step"]) == 4
    assert len(list(directory.glob("*.ckpt"))) == 2
    rows = list(csv.DictReader((Path(logger.log_dir) / "metrics.csv").open()))
    assert any(row.get("lr_main_backbone") for row in rows)


def test_native_official_evaluator_png_and_resume(monkeypatch, tmp_path):
    import sys
    import evaluate_experiment as evaluator
    from experiments.official_msfn import evaluate, run
    from experiments.official_msfn.runtime import setup
    setup()
    for field in ("input", "target"):
        folder = tmp_path / "data/derain/Rain100L" / field
        folder.mkdir(parents=True)
        Image.fromarray(np.full((32, 40, 3), 100, dtype=np.uint8)).save(folder / "1.png")
    checkpoint = tmp_path / "native.ckpt"
    model = tiny("multi").eval()
    torch.save(dict(hyper_parameters={"model_variant": "cart_ablation_official_msfn_multi"},
        state_dict={"net." + k: v for k, v in model.state_dict().items()}), checkpoint)
    monkeypatch.setattr(evaluator, "build_model", lambda *a, **kw: tiny("multi"))
    cli = ["--ckpt", str(checkpoint), "--model-variant", "cart_ablation_official_msfn_multi",
           "--data-root", str(tmp_path / "data"), "--output-root", str(tmp_path / "out"),
           "--result-name", "native", "--tasks", "derain", "--cpu", "--save-images", "--resume-evaluation"]
    monkeypatch.setattr(sys, "argv", ["evaluate", *cli])
    evaluate.main()
    parsed = evaluator.build_parser().parse_args(cli)
    folder = parsed.output_root / parsed.model_variant / "native"
    rows = run.common.read_piece(folder, parsed, run.common.DATASETS[4])
    assert len(rows) == 1 and Path(rows[0]["restored"]).is_file()
    evaluate.main()
    assert "official_msfn_source_sha256" in json.loads((folder / "evaluation_manifest.json").read_text())


def test_training_entry_point_passes_step_options_without_launching_fit(monkeypatch):
    import sys
    import train_experiment as shared
    import experiments.official_msfn.train as entry
    kwargs = experiment_kwargs(monkeypatch)
    # Register original attributes with monkeypatch so the process-local entry
    # point's assignments are restored when the test finishes.
    monkeypatch.setattr(shared, "build_parser", shared.build_parser)
    monkeypatch.setattr(shared, "AdaIRExperiment", shared.AdaIRExperiment)
    monkeypatch.setattr(shared, "AdaIRTrainDataset", shared.AdaIRTrainDataset)
    checked = []
    def no_training():
        parsed = shared.build_parser().parse_args()
        assert parsed.initial_sampler_epoch == 0
        model = shared.AdaIRExperiment(**kwargs)
        assert model.hparams.warmup_updates == 17
        assert model.hparams.lr_start_factor == .2
        assert model.hparams.lr_min_factor == .05
        assert model.hparams.updates_per_epoch == 384
        assert shared.AdaIRTrainDataset is EpochDataset
        checked.append(True)
    monkeypatch.setattr(shared, "main", no_training)
    monkeypatch.setattr(sys, "argv", ["train", "--model-variant", "cart_ablation_official_msfn_multi",
        "--samples-per-epoch", "3072", "--batch-size", "2", "--accumulate-grad-batches", "4",
        "--warmup-updates", "17", "--lr-start-factor", ".2", "--lr-min-factor", ".05"])
    entry.main()
    assert checked == [True]
