import copy
import csv
import json
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from experiments.starir_local_frequency.model import StarIR as Reference
from experiments.starir_conditional_filter.model import StarIR, ConditionalStarModule


SMALL = dict(dim=8, num_blocks=[1, 1, 1], num_refinement_blocks=1)


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make(arm="dynamic"):
    torch.manual_seed(5)
    return StarIR(arm, groups=2, hidden=8, **SMALL)


@pytest.mark.parametrize("shape", [(1, 3, 32, 64), (1, 3, 35, 47)])
def test_zero_initialization_matches_original_and_preserves_all_backbone_keys(shape):
    torch.manual_seed(5)
    original = Reference("baseline", **SMALL)
    for arm in ("baseline", "shared", "dynamic"):
        changed = make(arm)
        for key, value in original.state_dict().items():
            assert torch.equal(changed.state_dict()[key], value)
        x = torch.rand(*shape)
        with torch.inference_mode():
            torch.testing.assert_close(original(x), changed(x), rtol=0, atol=0)
        changed.load_official(original.state_dict())
        bad = dict(original.state_dict())
        bad.pop(next(iter(bad)))
        with pytest.raises(RuntimeError, match="PURE official"):
            changed.load_official(bad)


def test_exactly_six_modules_changed_and_controls_have_equal_capacity():
    torch.manual_seed(1)
    dynamic = StarIR("dynamic")
    torch.manual_seed(1)
    shared = StarIR("shared")
    paths = [name for name, module in dynamic.named_modules() if isinstance(module, ConditionalStarModule)]
    assert paths == [f"decoder_level{s}.{i}.attn" for s in (2, 1) for i in range(3)]
    assert sum(p.numel() for p in dynamic.parameters()) == sum(p.numel() for p in shared.parameters())
    assert not any("local_frequency" in name for name, _ in dynamic.named_parameters())
    for key in dynamic.state_dict():
        assert torch.equal(dynamic.state_dict()[key], shared.state_dict()[key])


def test_no_extra_fft_pair(monkeypatch):
    original_rfft, original_irfft = torch.fft.rfft2, torch.fft.irfft2
    counts = [0, 0]

    def rfft(*a, **kw):
        counts[0] += 1
        return original_rfft(*a, **kw)

    def irfft(*a, **kw):
        counts[1] += 1
        return original_irfft(*a, **kw)

    monkeypatch.setattr(torch.fft, "rfft2", rfft)
    monkeypatch.setattr(torch.fft, "irfft2", irfft)
    with torch.inference_mode():
        make("baseline")(torch.rand(1, 3, 32, 32))
        reference_counts = counts[:]
        counts[:] = [0, 0]
        make("dynamic")(torch.rand(1, 3, 32, 32))
    assert counts == reference_counts and counts[0] == counts[1]


def activate(model):
    with torch.no_grad():
        for module in model.conditional_modules():
            module.conditioner.body[-1].weight.normal_(std=.05)


def test_active_response_has_gradients_and_interventions_change_output():
    model = make()
    activate(model)
    for module in model.conditional_modules():
        module.collect_diagnostics = True
    x = torch.rand(1, 3, 32, 64)
    native = model(x)
    native.square().mean().backward()
    for name, parameter in model.named_parameters():
        if model.is_new_parameter(name):
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    assert model.diagnostics()["relative_spectral_update"] > 0
    assert model.diagnostics()["local_response_std"] > 0
    with torch.inference_mode():
        model.set_audit_mode("bypass")
        baseline = make("baseline")
        torch.testing.assert_close(model(x), baseline(x), atol=0, rtol=0)
        for mode in ("bypass", "uniform", "shuffle"):
            model.set_audit_mode(mode)
            assert (model(x) - native).square().mean() > 0, mode


def test_shared_response_is_identical_across_windows():
    model = make("shared")
    activate(model)
    for module in model.conditional_modules():
        module.collect_diagnostics = True
    with torch.inference_mode():
        model(torch.rand(1, 3, 32, 64))
    assert model.diagnostics()["response_rms"] > 0
    assert model.diagnostics()["local_response_std"] == 0


def test_response_and_fft_remain_finite_under_cpu_mixed_precision():
    model = make()
    activate(model)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(torch.rand(1, 3, 32, 32))
    output.square().mean().backward()
    assert torch.isfinite(output).all()


def test_strict_native_state_roundtrip():
    model = make()
    activate(model)
    restored = make()
    restored.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
    with torch.inference_mode():
        x = torch.rand(1, 3, 32, 32)
        torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)


def configuration(tmp_path):
    return dict(arm="dynamic", groups=2, hidden=8, response_limit=.5, lr=2e-5, new_lr=1e-4,
                warmup_updates=1, fft_weight=0., epochs=2, result_dir=str(tmp_path / "results"))


def test_optimizer_groups_preserve_original_lr(tmp_path):
    from experiments.starir_conditional_filter.train import Experiment
    cfg = configuration(tmp_path)
    module = Experiment(cfg)
    module.net = make()
    groups = module.configure_optimizers()["optimizer"].param_groups
    assert [(g["group_name"], g["lr"]) for g in groups] == [("backbone", 2e-5), ("conditional_filter", 1e-4)]
    assert len({id(p) for g in groups for p in g["params"]}) == len(list(module.net.parameters()))


def test_last_checkpoint_exists_during_training_and_native_resume(tmp_path):
    """Catch the previous save-last bug before Trainer.fit ends, using CPU fixtures."""
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader, Sampler
    from experiments.starir_conditional_filter.train import Experiment, checkpoint_callbacks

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
    cfg = configuration(tmp_path)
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


def test_native_cpu_standard_evaluation_and_resume(tmp_path, monkeypatch):
    from experiments.starir_conditional_filter import evaluate
    from experiments.starir_conditional_filter.runtime import source_digest, seal
    cfg = seal(dict(arm="dynamic", groups=8, hidden=24, response_limit=.5, source_sha256=source_digest()))
    state = StarIR().state_dict()
    checkpoint = tmp_path / "native.ckpt"
    torch.save(dict(state_dict={"net." + k: v for k, v in state.items()},
                    hyper_parameters=dict(configuration=cfg, model_variant="starir_cf_dynamic")), checkpoint)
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
    folder = tmp_path / "output/starir_cf_dynamic/native"
    with (folder / "per_image_metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5
    assert json.loads((folder / "evaluation_complete.json").read_text())["num_images"] == 5


def test_legacy_study_source_was_not_modified():
    from experiments.starir_local_frequency.runtime import source_digest
    assert source_digest() == "5522183f3a1768de9cd858ab6e7c3ea52d4cb91e63e27ce283e112c1ef7085b6"
