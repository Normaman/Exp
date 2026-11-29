"""CPU synthetic checks only: never start real training or consume test images."""
import copy
import csv
import json
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from experiments.starir_local_frequency.model import StarIR as Reference
from experiments.starir_conditional_filter.model import StarIR as SixReference, ConditionalStarModule
from experiments.starir_filter_scope.model import StarIR, ARMS, ConditionalDFFN, DualHeadStarModule

SMALL = dict(dim=8, num_blocks=[1, 1, 1], num_refinement_blocks=1)


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make(arm="joint"):
    torch.manual_seed(5)
    return StarIR(arm, groups=2, hidden=8, **SMALL)


@pytest.mark.parametrize("shape", [(1, 3, 32, 64), (1, 3, 35, 47)])
def test_all_arms_preserve_official_state_and_exact_initial_outputs(shape):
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
        invalid = dict(original.state_dict())
        invalid.pop(next(iter(invalid)))
        with pytest.raises(RuntimeError, match="PURE official"):
            model.load_official(invalid)


def test_six_is_exact_existing_model_and_decoder_covers_17_blocks():
    torch.manual_seed(5)
    old = SixReference("dynamic", groups=2, hidden=8, **SMALL)
    new = make("six")
    for key in old.state_dict():
        assert torch.equal(new.state_dict()[key], old.state_dict()[key])
    counts = {"baseline": (0, 0), "six": (6, 0), "decoder": (17, 0), "joint_shared": (17, 17), "joint": (17, 17)}
    for arm, (a, f) in counts.items():
        model = StarIR(arm)
        assert model.coverage()["star_filters"] == a
        assert model.coverage()["dffn_filters"] == f
        paths = [n for n, m in model.named_modules() if isinstance(m, (ConditionalStarModule, ConditionalDFFN))]
        assert not any(n.startswith(("encoder", "fuse")) for n in paths)
        assert all(p.requires_grad for p in model.parameters())
        assert not any("local_frequency" in n for n, _ in model.named_parameters())


def test_shared_and_local_joint_have_equal_capacity_and_initial_parameters():
    shared, local = make("joint_shared"), make("joint")
    assert shared.state_dict().keys() == local.state_dict().keys()
    for key in shared.state_dict():
        assert torch.equal(shared.state_dict()[key], local.state_dict()[key]), key


def activate(model):
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, ConditionalStarModule):
                module.conditioner.body[-1].weight.normal_(std=.05)


@pytest.mark.parametrize("arm", ["six", "decoder", "joint_shared", "joint"])
def test_gradients_roundtrip_audits_and_current_backbone_bypass(arm):
    model = make(arm)
    activate(model)
    for m in model.conditional_modules():
        m.collect_diagnostics = True
    x = torch.rand(1, 3, 32, 64)
    native = model(x)
    native.square().mean().backward()
    for name, p in model.named_parameters():
        if model.is_new_parameter(name):
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert model.diagnostics()["relative_spectral_update"] > 0
    restored = make(arm)
    restored.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
    with torch.inference_mode():
        torch.testing.assert_close(restored(x), native, atol=0, rtol=0)
        # Bypass must retain the CURRENT backbone, not secretly load official weights.
        with torch.no_grad():
            model.output.weight.mul_(1.1)
        baseline = make("baseline")
        baseline.load_official({n: v for n, v in model.state_dict().items() if not model.is_new_parameter(n)})
        model.set_audit_mode("bypass")
        torch.testing.assert_close(model(x), baseline(x), rtol=0, atol=0)
        model.set_audit_mode("native")
        native = model(x)
        for audit in ("uniform", "shuffle"):
            model.set_audit_mode(audit)
            output = model(x)
            if arm == "joint_shared":
                torch.testing.assert_close(output, native, atol=2e-7, rtol=1e-6)
            else:
                assert (output - native).square().mean() > 0


def test_dffn_head_has_a_real_effect_without_touching_star_head():
    model = make()
    x = torch.rand(1, 3, 32, 64)
    with torch.no_grad():
        original = model(x)
        for m in model.modules():
            if isinstance(m, DualHeadStarModule):
                g = m.conditioner.groups
                m.conditioner.body[-1].weight[g:].normal_(std=.1)
                assert m.conditioner.body[-1].weight[:g].count_nonzero() == 0
        assert (model(x) - original).square().mean() > 0


def test_no_extra_fft_pairs(monkeypatch):
    rfft, irfft = torch.fft.rfft2, torch.fft.irfft2
    counts = [0, 0]

    def a(*args, **kwargs):
        counts[0] += 1
        return rfft(*args, **kwargs)

    def b(*args, **kwargs):
        counts[1] += 1
        return irfft(*args, **kwargs)

    monkeypatch.setattr(torch.fft, "rfft2", a)
    monkeypatch.setattr(torch.fft, "irfft2", b)
    for arm in ARMS:
        counts[:] = [0, 0]
        with torch.inference_mode():
            make(arm)(torch.rand(1, 3, 32, 32))
        assert counts == [14, 14], (arm, counts)


def test_mixed_precision_is_finite_and_no_forward_cache():
    model = make()
    activate(model)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(torch.rand(1, 3, 32, 64))
    output.square().mean().backward()
    assert torch.isfinite(output).all()
    with torch.inference_mode():
        assert model(torch.rand(2, 3, 35, 47)).shape == (2, 3, 35, 47)


def test_recipe_defaults_seal_and_no_prepare_on_dry_run(tmp_path, monkeypatch):
    from experiments.starir_filter_scope.run import parser, configurations, main
    from experiments.starir_filter_scope.runtime import check
    args = parser().parse_args(["--tag", "synthetic-scope-dry-test"])
    configs = configurations(args)
    assert [c["arm"] for c in configs] == ["six", "decoder", "joint_shared", "joint"]
    assert len({c["data_sha256"] for c in configs}) == 1
    assert len({c["init_sha256"] for c in configs}) == 1
    for cfg in configs:
        check(cfg, training=False)
        assert cfg["epochs"] == 20 and cfg["updates_per_epoch"] == 384
        assert cfg["lr"] == 2e-5 and cfg["new_lr"] == 1e-4 and cfg["fft_weight"] == 0
    monkeypatch.setattr(sys, "argv", ["run", "--dry-run", "--tag", "synthetic-scope-dry-test"])
    main()
    from pathlib import Path
    assert not Path(configs[0]["result_dir"]).exists()


def test_new_native_standard_evaluator_five_task_png_resume(tmp_path, monkeypatch):
    from experiments.starir_filter_scope import evaluate
    from experiments.starir_filter_scope.runtime import source_digest, seal
    cfg = seal(dict(arm="joint", groups=8, hidden=24, response_limit=.5, source_sha256=source_digest()))
    checkpoint = tmp_path / "native.ckpt"
    torch.save(dict(state_dict={"net." + n: v for n, v in StarIR().state_dict().items()},
                    hyper_parameters=dict(configuration=cfg, model_variant="starir_scope_joint")), checkpoint)
    root = tmp_path / "data"
    for folder in ("denoise/bsd68", "derain/Rain100L/input", "derain/Rain100L/target",
                   "enhance/lol/input", "enhance/lol/target", "dehaze/input", "dehaze/target",
                   "deblur/gopro/input", "deblur/gopro/target"):
        p = root / folder
        p.mkdir(parents=True)
        Image.fromarray(np.random.default_rng(5).integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(p / "1.png")
    monkeypatch.setattr(sys, "argv", ["evaluate", "--ckpt", str(checkpoint), "--cpu", "--data-root", str(root),
        "--output-root", str(tmp_path / "output"), "--denoise-sigmas", "25", "--save-images", "--resume-evaluation"])
    evaluate.main()
    evaluate.main()
    folder = tmp_path / "output/starir_scope_joint/native"
    with (folder / "per_image_metrics.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 5
    assert json.loads((folder / "evaluation_complete.json").read_text())["num_images"] == 5


def test_old_six_and_legacy_sources_are_unchanged():
    from experiments.starir_local_frequency.runtime import source_digest
    assert source_digest() == "5522183f3a1768de9cd858ab6e7c3ea52d4cb91e63e27ce283e112c1ef7085b6"


def test_last_checkpoint_exists_during_training_and_native_resume(tmp_path):
    """Catch the previous save-last bug before Trainer.fit ends, using CPU fixtures."""
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader, Sampler
    from experiments.starir_filter_scope.train import Experiment, checkpoint_callbacks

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
    cfg = dict(arm="joint", groups=2, hidden=8, response_limit=.5, lr=2e-5, new_lr=1e-4,
               warmup_updates=1, fft_weight=0., epochs=2, result_dir=str(tmp_path / "results"))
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

    # max_epochs=2 is essential: the assertion fires before the first fit ends.
    first = trainer(2, tmp_path / "ckpt")
    continuous = module()
    first.fit(continuous, train, validation)
    assert seen
    assert len(list((tmp_path / "ckpt").glob("*.ckpt"))) == 2
    expected_state = copy.deepcopy(continuous.net.state_dict())
    # Isolate the replay from already-written future checkpoints of the full run.
    second = trainer(2, tmp_path / "resumed-ckpt")
    resumed = module()
    second.fit(resumed, train, validation, ckpt_path=tmp_path / "epoch1-for-resume.ckpt")
    assert seen and second.global_step == 2
    assert len(list((tmp_path / "resumed-ckpt").glob("*.ckpt"))) == 2
    assert (tmp_path / "results/full-validation-002.json").exists()
    saved = torch.load(tmp_path / "resumed-ckpt/last.ckpt", weights_only=False)
    assert saved["epoch"] == 1 and saved["global_step"] == 2
    assert len(saved["optimizer_states"][0]["param_groups"]) == 2
    for name, value in expected_state.items():
        torch.testing.assert_close(resumed.net.state_dict()[name], value, rtol=0, atol=0)
