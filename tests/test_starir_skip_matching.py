"""Synthetic CPU checks. These tests do not train on actual project images."""
import copy
import csv
import json
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from experiments.starir_local_frequency.model import StarIR as Reference
from experiments.starir_skip_matching.model import StarIR, ARMS, SelectiveFuse, LocalSelector

SMALL = dict(dim=8, num_blocks=[1, 1, 1], num_refinement_blocks=1)


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def make(arm="match", row_chunk=7):
    torch.manual_seed(5)
    return StarIR(arm, groups=2, descriptor_dim=3, row_chunk=row_chunk, **SMALL)


def activate(model):
    with torch.no_grad():
        for m in model.conditional_modules():
            m.matcher.logits.weight.normal_(std=.05)
    model.set_migration_progress(1.)


@pytest.mark.parametrize("shape", [(1, 3, 32, 64), (1, 3, 35, 47)])
def test_exact_official_initialization_all_keys_and_shapes(shape):
    torch.manual_seed(5)
    original = Reference("baseline", **SMALL)
    x = torch.rand(*shape)
    with torch.inference_mode():
        expected = original(x)
    for arm in ARMS:
        model = make(arm)
        for key, value in original.state_dict().items():
            assert torch.equal(model.state_dict()[key], value), key
        model.load_official(original.state_dict())
        with torch.inference_mode():
            torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
        bad = dict(original.state_dict())
        bad.pop(next(iter(bad)))
        with pytest.raises(RuntimeError, match="PURE"):
            model.load_official(bad)


def test_both_skips_only_and_equal_active_capacity():
    local, matched = make("local"), make("match")
    assert sum(p.numel() for p in local.parameters()) == sum(p.numel() for p in matched.parameters())
    assert [n for n, m in matched.named_modules() if isinstance(m, SelectiveFuse)] == ["fuse2", "fuse1"]
    for key in local.state_dict():
        if key != "_skip_matching_arm":
            assert torch.equal(local.state_dict()[key], matched.state_dict()[key]), key
    assert all(p.requires_grad for p in matched.parameters())
    assert not any("gamma" in n or "local_frequency" in n or "conditioner" in n for n, _ in matched.named_parameters())


@pytest.mark.parametrize("arm", ["local", "match"])
def test_full_replacement_gradients_interventions_and_current_backbone_bypass(arm):
    model = make(arm)
    activate(model)
    for m in model.conditional_modules():
        m.collect_diagnostics = True
    x = torch.rand(1, 3, 32, 64)
    native = model(x)
    native.square().mean().backward()
    for n, p in model.named_parameters():
        if model.is_new_parameter(n):
            assert p.grad is not None and torch.isfinite(p.grad).all(), n
    assert model.diagnostics()["skip_update_ratio"] > 0
    assert model.diagnostics()["spatial_weight_std"] > 0
    restored = make(arm)
    restored.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
    assert restored.migration_complete
    with torch.inference_mode():
        torch.testing.assert_close(restored(x), native, atol=0, rtol=0)
        model.output.weight.mul_(1.1)
        baseline = make("baseline")
        baseline.load_official({k: v for k, v in model.state_dict().items() if not model.is_added_state(k)})
        model.set_audit_mode("bypass")
        torch.testing.assert_close(model(x), baseline(x), rtol=0, atol=0)
        model.set_audit_mode("native")
        native = model(x)
        for audit in ("uniform", "shuffle"):
            model.set_audit_mode(audit)
            assert (model(x)-native).square().mean() > 0, audit


def test_query_compatibility_changes_real_aggregation_with_no_extra_parameters():
    local, matched = make("local"), make("match")
    local.set_migration_progress(1.)
    matched.set_migration_progress(1.)
    x = torch.rand(1, 3, 32, 64)
    with torch.inference_mode():
        assert (local(x)-matched(x)).square().mean() > 0
    with pytest.raises(RuntimeError, match="arm/version"):
        matched.load_state_dict(local.state_dict())


def test_magnitude_compatibility_does_not_reduce_to_cosine_only():
    selector = LocalSelector(2, groups=1, descriptor_dim=2, center_bias=0., compatibility_weight=.5)
    query = torch.ones(1, 2, 3, 3)
    key = query * 10.
    key[:, :, 1, 1] = 1.
    padded = torch.nn.functional.pad(key, (1, 1, 1, 1), mode="replicate")
    logits = torch.zeros(1, 1, 9, 3, 3)
    matched = selector.rows(query, padded, logits, 1, 2, "match")
    plain = selector.rows(query, padded, logits, 1, 2, "local")
    # All keys point in the same direction. Only the center has matching
    # magnitude; the compatibility term must distinguish it without labels.
    assert matched[0, 0, 4, 0, 1] > matched[0, 0, 0, 0, 1]
    torch.testing.assert_close(plain[0, 0, :, 0, 1], torch.ones(9)/9)


def test_chunking_matches_unchunked_outputs_and_gradients():
    a, b = make(row_chunk=7), make(row_chunk=1000)
    activate(a)
    b.load_state_dict(copy.deepcopy(a.state_dict()))
    x = torch.rand(1, 3, 32, 64)
    y1, y2 = a(x), b(x)
    torch.testing.assert_close(y1, y2, atol=2e-7, rtol=1e-6)
    y1.square().mean().backward()
    y2.square().mean().backward()
    for n, p in a.named_parameters():
        other = dict(b.named_parameters())[n]
        if p.grad is not None:
            torch.testing.assert_close(p.grad, other.grad, atol=3e-7, rtol=2e-4)


def test_finite_mixed_precision_and_constant_values_not_damaged_by_boundary_padding():
    model = make()
    activate(model)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = model(torch.rand(1, 3, 35, 47))
    y.square().mean().backward()
    assert torch.isfinite(y).all()
    m = model.fuse1
    value = torch.full((1, 8, 13, 17), .25)
    with torch.no_grad():
        # Use the exact same decoder feature in both paths.
        decoder = torch.rand_like(value)
        torch.testing.assert_close(m(decoder, value), m.conv(torch.cat((decoder, value), 1)), atol=2e-7, rtol=1e-6)


def test_recipe_dry_run_source_sealing_and_budget_guards(monkeypatch):
    from experiments.starir_skip_matching.run import parser, configurations, main
    from experiments.starir_skip_matching.runtime import check
    args = parser().parse_args(["--tag", "synthetic-skip-dry-test"])
    jobs = configurations(args)
    assert [c["arm"] for c in jobs] == ["local", "match"]
    assert len({c["data_sha256"] for c in jobs}) == 1
    assert len({c["init_sha256"] for c in jobs}) == 1
    for cfg in jobs:
        check(cfg, training=False)
        assert cfg["epochs"] == 20 and cfg["migration_updates"] == 1536
        assert cfg["fft_weight"] == 0 and cfg["updates_per_epoch"] == 384
    invalid = parser().parse_args(["--epochs", "1"])
    with pytest.raises(ValueError, match="fully migrated"):
        configurations(invalid)
    monkeypatch.setattr(sys, "argv", ["run", "--dry-run", "--tag", "synthetic-skip-dry-test"])
    main()
    from pathlib import Path
    assert not Path(jobs[0]["result_dir"]).exists()


def test_no_added_fft_pairs(monkeypatch):
    a, b = torch.fft.rfft2, torch.fft.irfft2
    counts = [0, 0]
    def rfft(*args, **kw):
        counts[0] += 1
        return a(*args, **kw)
    def irfft(*args, **kw):
        counts[1] += 1
        return b(*args, **kw)
    monkeypatch.setattr(torch.fft, "rfft2", rfft)
    monkeypatch.setattr(torch.fft, "irfft2", irfft)
    for arm in ARMS:
        counts[:] = [0, 0]
        model = make(arm)
        model.set_migration_progress(1.)
        with torch.inference_mode():
            model(torch.rand(1, 3, 32, 32))
        assert counts == [14, 14]


def test_native_standard_evaluation_png_resume_and_partial_bridge_refusal(tmp_path, monkeypatch):
    from experiments.starir_skip_matching import evaluate
    from experiments.starir_skip_matching.runtime import source_digest, seal
    cfg = seal(dict(arm="match", groups=4, descriptor_dim=8, kernel_size=3, row_chunk=16,
                    center_bias=4., compatibility_weight=.5, source_sha256=source_digest()))
    model = StarIR()
    checkpoint = tmp_path / "native.ckpt"
    def save():
        torch.save(dict(state_dict={"net."+k: v for k, v in model.state_dict().items()},
            hyper_parameters=dict(configuration=cfg, model_variant="starir_skip_match")), checkpoint)
    root = tmp_path / "data"
    for folder in ("denoise/bsd68", "derain/Rain100L/input", "derain/Rain100L/target",
                   "enhance/lol/input", "enhance/lol/target", "dehaze/input", "dehaze/target",
                   "deblur/gopro/input", "deblur/gopro/target"):
        path = root / folder
        path.mkdir(parents=True)
        Image.fromarray(np.random.default_rng(5).integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(path / "1.png")
    monkeypatch.setattr(sys, "argv", ["evaluate", "--ckpt", str(checkpoint), "--cpu", "--data-root", str(root),
        "--output-root", str(tmp_path / "output"), "--denoise-sigmas", "25", "--save-images", "--resume-evaluation"])
    save()
    with pytest.raises(RuntimeError, match="Incomplete skip migration"):
        evaluate.main()
    model.set_migration_progress(1.)
    save()
    evaluate.main()
    evaluate.main()
    folder = tmp_path / "output/starir_skip_match/native"
    with (folder / "per_image_metrics.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 5
    assert json.loads((folder / "evaluation_complete.json").read_text())["num_images"] == 5


def test_legacy_sources_unchanged():
    from experiments.starir_local_frequency.runtime import source_digest
    assert source_digest() == "5522183f3a1768de9cd858ab6e7c3ea52d4cb91e63e27ce283e112c1ef7085b6"


def test_last_checkpoint_exists_during_training_and_native_resume(tmp_path):
    """Catch the previous save-last bug before Trainer.fit ends, using CPU fixtures."""
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader, Sampler
    from experiments.starir_skip_matching.train import Experiment, checkpoint_callbacks

    class EpochSampler(Sampler):
        def __iter__(self):
            return iter([0])

        def __len__(self):
            return 1

        def set_epoch(self, epoch):
            self.epoch = epoch

    samples = [([str(t), t], torch.rand(3, 32, 32), torch.rand(3, 32, 32)) for t in (1, 3, 4, 5, 6)]
    train = DataLoader(samples, batch_size=1, sampler=EpochSampler())
    validation = DataLoader(samples, batch_size=1)
    cfg = dict(arm="match", groups=2, descriptor_dim=3, kernel_size=3, row_chunk=7,
               center_bias=4., compatibility_weight=.5, lr=2e-5, new_lr=1e-4,
               migration_updates=4, warmup_updates=1, fft_weight=0., epochs=5,
               result_dir=str(tmp_path / "results"))
    seen = []

    class CheckWhileRunning(pl.Callback):
        def on_train_epoch_start(self, trainer, module):
            if trainer.current_epoch == 1 and not seen:
                payload = torch.load(tmp_path / "ckpt/last.ckpt", weights_only=False)
                assert payload["epoch"] == 0 and payload["global_step"] == 1
                assert payload["optimizer_states"][0]["state"]
                torch.save(payload, tmp_path / "epoch1-for-resume.ckpt")
                seen.append(True)

    def module():
        obj = Experiment(cfg)
        obj.net = make()

        class Full:
            sample_ids = [dict(clean_id=str(t), de_type=t) for t in (1, 3, 4, 5, 6)]

            def __getitem__(self, index):
                return samples[index]

        obj.full_dataset, obj.full_indices = Full(), list(range(5))
        return obj

    def trainer(epochs, directory):
        best, last = checkpoint_callbacks(directory)
        return pl.Trainer(accelerator="cpu", max_epochs=epochs, logger=False,
            callbacks=[best, last, CheckWhileRunning()], num_sanity_val_steps=0,
            enable_progress_bar=False, enable_model_summary=False)

    # The assertion fires before the first fit ends; full replacement ends at update4.
    first = trainer(5, tmp_path / "ckpt")
    continuous = module()
    first.fit(continuous, train, validation)
    assert seen
    assert len(list((tmp_path / "ckpt").glob("*.ckpt"))) == 2
    expected_state = copy.deepcopy(continuous.net.state_dict())
    # Isolate the replay from already-written future checkpoints of the full run.
    second = trainer(5, tmp_path / "resumed-ckpt")
    resumed = module()
    second.fit(resumed, train, validation, ckpt_path=tmp_path / "epoch1-for-resume.ckpt")
    assert seen and second.global_step == 5
    assert len(list((tmp_path / "resumed-ckpt").glob("*.ckpt"))) == 2
    assert (tmp_path / "results/full-validation-005.json").exists()
    saved = torch.load(tmp_path / "resumed-ckpt/last.ckpt", weights_only=False)
    assert saved["epoch"] == 4 and saved["global_step"] == 5
    assert len(saved["optimizer_states"][0]["param_groups"]) == 2
    for name, value in expected_state.items():
        torch.testing.assert_close(resumed.net.state_dict()[name], value, rtol=0, atol=0)

    audit = json.loads((tmp_path / "results/skip-interventions-005.json").read_text())
    assert len(audit["records"]) == 6
    assert resumed.net.migration_complete
    assert (tmp_path / "results/skip-region-errors-005.json").exists()
