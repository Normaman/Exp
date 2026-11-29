"""Synthetic CPU tests only; no real-image training/evaluation is started."""
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from experiments.bottleneck_afem.model import AdaIR as AFEMSource
from experiments.adair_skip_matching.model import AdaIR, PREFIX, ARMS, DEFAULT_ARMS

KW = dict(dim=8, num_blocks=[3, 2, 2, 1], num_refinement_blocks=1, heads=[1, 2, 4, 8])
OPTIONS = dict(groups=2, descriptor_dim=3, kernel_size=3, row_chunk=7, center_bias=4., compatibility_weight=.5)


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def source():
    torch.manual_seed(31)
    net = AFEMSource(configuration="bottleneck_afem_rfem_afem", **KW).eval()
    with torch.no_grad():
        for i in (1, 2, 3):
            getattr(net, f"fre{i}").para1.fill_(.5)
        net.bottleneck_enhancer.afem.gain_generator.weight.normal_(std=.05)
        net.bottleneck_enhancer.afem.kernel_generator.weight.normal_(std=.01)
        net.bottleneck_enhancer.rfem.levels[0].weight.normal_(std=.01)
    return net


def make(arm="match", original=None):
    original = source() if original is None else original
    torch.manual_seed(5)
    return AdaIR(configuration=PREFIX+arm, source_state=original.state_dict(), **OPTIONS, **KW)


@pytest.mark.parametrize("shape", [(1, 3, 32, 32), (1, 3, 48, 64)])
def test_all_original_afem_tensors_and_exact_initial_outputs_preserved(shape):
    original = source()
    state = copy.deepcopy(original.state_dict())
    x = torch.rand(*shape)
    with torch.inference_mode():
        expected = original(x)
    for arm in ARMS:
        model = make(arm, original).eval()
        for key in state:
            assert torch.equal(model.state_dict()[key], state[key]), key
            assert torch.equal(original.state_dict()[key], state[key]), key
        with torch.inference_mode():
            torch.testing.assert_close(model(x), expected, atol=0, rtol=0)
        assert model.parameter_summary()["backbone"].startswith("AdaIR")
        assert hasattr(model.fre1, "frequency_refine") and hasattr(model.fre3, "fft")
        invalid = dict(state)
        invalid.pop(next(iter(invalid)))
        with pytest.raises(RuntimeError, match="complete native AdaIR"):
            model.load_afem(invalid)


def activate(model):
    with torch.no_grad():
        for selector in model.skip_selectors.values():
            selector.matcher.logits.weight.normal_(std=.05)
    model.set_migration_progress(1.)


@pytest.mark.parametrize("arm", ["local", "match"])
def test_three_scales_real_gradients_audits_current_backbone_bypass_and_roundtrip(arm):
    original = source()
    model = make(arm, original)
    assert set(model.skip_selectors) == {"level3", "level2", "level1"}
    assert [model.skip_selectors[k].n_feat for k in ("level3", "level2", "level1")] == [32, 16, 8]
    activate(model)
    for m in model.skip_selectors.values():
        m.collect_diagnostics = True
    x = torch.rand(1, 3, 32, 32)
    native = model(x)
    native.square().mean().backward()
    for n, p in model.named_parameters():
        if model.is_skip_parameter(n):
            assert p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all(), n
        elif not model.is_permanently_frozen_parameter(n):
            assert p.requires_grad, n
    assert model.skip_diagnostics()["skip_update_ratio"] > 0
    restored = make(arm, original)
    restored.load_state_dict(copy.deepcopy(model.state_dict()))
    assert restored.migration_complete
    with torch.inference_mode():
        torch.testing.assert_close(restored(x), native, atol=0, rtol=0)
        model.output.weight.mul_(1.1)
        current = {k:v for k,v in model.state_dict().items() if not model.is_added_state(k)}
        original.load_state_dict(current)
        model.set_skip_audit_mode("bypass")
        torch.testing.assert_close(model(x), original(x), atol=0, rtol=0)
        model.set_skip_audit_mode("native")
        native = model(x)
        for mode in ("uniform", "shuffle"):
            model.set_skip_audit_mode(mode)
            assert (model(x)-native).square().mean() > 0


def test_local_and_match_equal_active_capacity_and_all_four_optimizer_groups():
    from experiments.adair_skip_matching.train import optimizer_groups
    local, matched = make("local"), make("match")
    assert sum(p.numel() for p in local.parameters()) == sum(p.numel() for p in matched.parameters())
    for key in local.state_dict():
        if key != "_adair_skip_arm":
            assert torch.equal(local.state_dict()[key], matched.state_dict()[key]), key
    with pytest.raises(RuntimeError, match="arm/version"):
        matched.load_state_dict(local.state_dict())
    cfg = dict(backbone_lr=5e-6, lr=1e-5, new_module_lr=5e-5, skip_lr=5e-5)
    groups = optimizer_groups(matched, cfg)
    assert {g["name"]:g["lr"] for g in groups} == dict(main_backbone=5e-6, frequency_shared=1e-5, new_modules=5e-5, skip_selectors=5e-5)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in matched.parameters() if p.requires_grad}
    skip_ids = {id(p) for n,p in matched.named_parameters() if matched.is_skip_parameter(n)}
    assert {id(p) for p in groups[-1]["params"]} == skip_ids


def test_mixed_precision_and_bounded_chunk_inference():
    model = make()
    activate(model)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(torch.rand(1, 3, 32, 32))
    out.square().mean().backward()
    assert torch.isfinite(out).all()
    other = make()
    other.load_state_dict(model.state_dict())
    for m in other.skip_selectors.values():
        m.row_chunk = 1000
    with torch.inference_mode():
        x = torch.rand(1, 3, 48, 64)
        torch.testing.assert_close(model(x), other(x), atol=4e-7, rtol=2e-6)


def test_full_validation_reference_is_afem_not_star_or_official(tmp_path, monkeypatch):
    from experiments.adair_skip_matching import validation
    original = source()
    path = tmp_path / "afem.ckpt"
    torch.save(original.state_dict(), path)
    cfg = dict(source_checkpoint=str(path), source_checkpoint_sha256="frozen-afem",
        official_sha256="official", training_data_sha256="synthetic", report_directory=str(tmp_path/"match"))
    class Data:
        sample_ids = [dict(de_type=t, clean_id=str(t)) for t in (1, 3, 4, 5, 6)]
        def __getitem__(self, i):
            x = torch.rand(3, 32, 32, generator=torch.Generator().manual_seed(i))
            return (str(i), self.sample_ids[i]["de_type"]), x, x*.9
    created = []
    def build(configuration):
        assert configuration == "bottleneck_afem_rfem_afem"
        created.append(True)
        return AFEMSource(configuration=configuration, **KW)
    monkeypatch.setattr(validation, "AdaIR", build)
    monkeypatch.setattr(validation, "FullValidationDataset", lambda args:Data())
    monkeypatch.setattr(validation, "dataset_args", lambda *args:None)
    monkeypatch.setattr(validation, "select_indices", lambda *args:list(range(5)))
    net = make("control", original)
    first = validation.full_validation(net, original, cfg)
    assert created == [True]
    assert all(abs(d) < 1e-10 for d in first["delta_vs_source"].values())
    second = validation.full_validation(net, original, cfg)
    assert first["metrics"] == second["metrics"] and created == [True]


def test_default_cli_is_afem26_new_arms_only_and_dry_run_is_read_only(monkeypatch):
    from experiments.adair_skip_matching.run import parser, configurations, main
    from experiments.adair_skip_matching.runtime import check
    args = parser().parse_args(["--tag", "synthetic-adair-skip-dry-test"])
    jobs = configurations(args)
    assert [c["arm"] for c in jobs] == list(DEFAULT_ARMS) == ["local", "match"]
    assert parser().parse_args(["--arms", "control"]).arms == ["control"]
    assert all(c["source_afem_epoch"] == 26 and c["source_epoch"] == 91 for c in jobs)
    assert all(c["patch_size"] == 192 and c["epochs"] == 20 and c["migration_updates"] == 1536 for c in jobs)
    assert len({c["source_checkpoint_sha256"] for c in jobs}) == len({c["training_data_sha256"] for c in jobs}) == 1
    for cfg in jobs:
        check(cfg)
    monkeypatch.setattr(sys, "argv", ["run", "--dry-run", "--tag", "synthetic-adair-skip-dry-test"])
    main()
    assert not Path(jobs[0]["report_directory"]).exists()


def test_native_evaluator_full_migration_guard_and_saved_png_resume(tmp_path, monkeypatch):
    from experiments.adair_skip_matching import evaluate
    from experiments.adair_skip_matching.runtime import source_digest, hparams
    from utils.evaluation_progress import protocol_digest
    cfg = dict(version=1, arm="match", model_variant="cart_ablation_adair_skip_match",
        groups=4, descriptor_dim=8, kernel_size=3, row_chunk=16, center_bias=4., compatibility_weight=.5,
        source_sha256=source_digest(), epochs=1, samples_per_epoch=1, batch_size=1, accumulate_grad_batches=1)
    cfg["study_fingerprint"] = protocol_digest(cfg)
    model = AdaIR()
    checkpoint = tmp_path / "native.ckpt"
    def save():
        torch.save(dict(state_dict={"net."+k:v for k,v in model.state_dict().items()},
            hyper_parameters=hparams(cfg), epoch=0, global_step=1, successful_updates=1, validated_epoch=1), checkpoint)
    root = tmp_path / "data"
    for folder in ("denoise/bsd68", "derain/Rain100L/input", "derain/Rain100L/target", "enhance/lol/input",
                   "enhance/lol/target", "dehaze/input", "dehaze/target", "deblur/gopro/input", "deblur/gopro/target"):
        path = root / folder
        path.mkdir(parents=True)
        Image.fromarray(np.random.default_rng(5).integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(path/"1.png")
    monkeypatch.setattr(sys, "argv", ["evaluate", "--ckpt", str(checkpoint), "--cpu", "--data-root", str(root),
        "--output-root", str(tmp_path/"output"), "--denoise-sigmas", "25", "--save-images", "--resume-evaluation"])
    save()
    with pytest.raises(RuntimeError, match="Incomplete skip migration"):
        evaluate.main()
    model.set_migration_progress(1.)
    save()
    evaluate.main()
    evaluate.main()
    folder = tmp_path / "output/cart_ablation_adair_skip_match/native"
    with (folder/"per_image_metrics.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 5
    assert json.loads((folder/"evaluation_complete.json").read_text())["num_images"] == 5


def test_checkpoint_exists_mid_run_and_native_resume_keeps_all_optimizer_groups(tmp_path, monkeypatch):
    import lightning.pytorch as pl
    from torch.utils.data import Dataset, DataLoader, SequentialSampler
    from experiments.adair_skip_matching import train
    from experiments.adair_skip_matching.runtime import native_checkpoint
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
    from train_experiment import make_latest_checkpoint

    class Data(Dataset):
        sample_ids = [dict(de_type=t) for t in (1, 3, 4, 5, 6)]
        def __len__(self):
            return 5
        def __getitem__(self, i):
            x = torch.rand(3, 32, 32, generator=torch.Generator().manual_seed(i))
            return (str(i), self.sample_ids[i]["de_type"]), x, x*.9
    class Sampler(SequentialSampler):
        def set_epoch(self, epoch):
            self.epoch = epoch
        def __iter__(self):
            return iter(range(4))
        def __len__(self):
            return 4
    original = source()
    ref = tmp_path/"source.ckpt"
    torch.save(original.state_dict(), ref)
    monkeypatch.setattr(train, "AdaIR", lambda configuration, source_state=None, **options:
        AdaIR(configuration=configuration, source_state=source_state, **options, **KW))
    monkeypatch.setattr(train, "Official", lambda configuration:AFEMSource(configuration="bottleneck_afem_rfem_afem", **KW))
    def full(*args):
        metrics = {t:dict(psnr=30., ssim=.9, count=1) for t in ("denoise_25", "derain", "dehaze", "deblur", "enhance")}
        return dict(score=0., metrics=dict(current=metrics), delta_vs_source={t:0. for t in metrics})
    monkeypatch.setattr(train, "full_validation", full)
    cfg = dict(arm="match", model_variant="cart_ablation_adair_skip_match", epochs=6,
        lr=1e-5, backbone_lr=5e-6, new_module_lr=5e-5, skip_lr=5e-5,
        source_epoch=91, source_afem_epoch=26, migration_updates=4, report_directory=str(tmp_path),
        audit_per_task=1, full_validation_every=2, official_checkpoint=str(ref),
        samples_per_epoch=4, batch_size=2, accumulate_grad_batches=1, **OPTIONS)
    data = Data()
    training = DataLoader(data, batch_size=2, sampler=Sampler(data))
    validation = DataLoader(data, batch_size=1)
    seen = []
    class CheckDuringRun(pl.Callback):
        def on_train_epoch_start(self, trainer, module):
            if trainer.current_epoch == 1 and not seen:
                saved = torch.load(tmp_path/"last.ckpt", weights_only=False)
                assert saved["epoch"] == 0 and saved["global_step"] == 2
                assert saved["optimizer_states"][0]["state"]
                seen.append(True)
    def callbacks(resume=False):
        best = train.FullImageBest(dirpath=tmp_path, filename="best-balanced-{epoch:03d}-{val_score:.4f}",
            monitor="val_score", mode="max", save_top_k=1, save_on_train_epoch_end=False, auto_insert_metric_name=False)
        return ([BalancedCheckpointResume(best)] if resume else [])+[best, make_latest_checkpoint(tmp_path), CheckDuringRun()]
    obj = train.Experiment(cfg, source_state=original.state_dict())
    trainer = pl.Trainer(accelerator="cpu", max_epochs=5, logger=False, callbacks=callbacks(),
        enable_model_summary=False, enable_progress_bar=False, num_sanity_val_steps=-1)
    trainer.fit(obj, training, validation)
    saved, epoch = native_checkpoint(tmp_path/"last.ckpt", cfg)
    assert seen and epoch == 5 and saved["global_step"] == 10
    assert len(saved["optimizer_states"][0]["param_groups"]) == 4
    records = json.loads((tmp_path/"interventions-005.json").read_text())["records"]
    assert {r["mode"] for r in records} == {"bypass", "uniform", "shuffle", "skip_statistics"}
    assert all(r["level1_center_weight"] >= 0 for r in records if r["mode"] == "skip_statistics")
    best = next(tmp_path.glob("best-balanced-*.ckpt"))
    best_state = torch.load(best, weights_only=False)["state_dict"]
    assert all(float(best_state["net.skip_selectors."+level+".fusion_progress"]) == 1. for level in ("level1", "level2", "level3"))
    resumed = train.Experiment(cfg)
    trainer = pl.Trainer(accelerator="cpu", max_epochs=6, logger=False, callbacks=callbacks(True),
        enable_model_summary=False, enable_progress_bar=False, num_sanity_val_steps=0)
    trainer.fit(resumed, training, validation, ckpt_path=tmp_path/"last.ckpt")
    saved, epoch = native_checkpoint(tmp_path/"last.ckpt", cfg)
    assert epoch == 6 and saved["successful_updates"] == 12
    assert len(list(tmp_path.glob("best-balanced-*.ckpt"))) == 1
