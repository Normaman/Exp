import copy
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import train_experiment as shared
from experiments.local_band_transfer_v2 import cached_validation as cache
from experiments.local_band_transfer_v2 import batch8_run

torch.set_num_threads(2)


def test_content_identity_includes_actual_input_target_shape_and_dtype():
    x, y = torch.rand(3, 16, 16), torch.rand(3, 16, 16)
    key = cache.content_identity(x, y)
    assert key == cache.content_identity(x.clone(), y.clone())
    assert key != cache.content_identity(x + .01, y)
    assert key != cache.content_identity(x, y + .01)
    assert key != cache.content_identity(x.double(), y)
    assert key != cache.content_identity(x.reshape(3, 8, 32), y.reshape(3, 8, 32))


def test_persistent_cache_protocol_invalidation_and_reject_corruption(tmp_path):
    a = cache.ReferenceMetricCache(tmp_path, dict(reference="one", patch=192))
    a.records["1:abc"] = dict(psnr=31.25, ssim=.9123); a.dirty = True; a.flush()
    b = cache.ReferenceMetricCache(tmp_path, a.protocol)
    assert b.get(1, "abc") == a.get(1, "abc")
    c = cache.ReferenceMetricCache(tmp_path, dict(reference="two", patch=192))
    assert c.path != a.path and not c.records
    payload = json.loads(a.path.read_text())
    payload["records"]["1:abc"]["psnr"] = float("nan")
    a.path.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError, match="nonfinite"):
        cache.ReferenceMetricCache(tmp_path, a.protocol)


class TinyNet(nn.Module):
    latest_task_logits = None

    def __init__(self):
        super().__init__(); self.calls = 0; self.offset = 0.

    def forward(self, x):
        self.calls += 1
        return .9 * x + self.offset

    def adapter_diagnostics(self):
        return {}


class Plain:
    on_validation_epoch_start = shared.AdaIRExperiment.on_validation_epoch_start
    on_validation_epoch_end = shared.AdaIRExperiment.on_validation_epoch_end
    validation_step = shared.AdaIRExperiment.validation_step

    def __init__(self, settings=None):
        self.net = TinyNet()
        self._reference_net = nn.Identity()
        self.hparams = SimpleNamespace(model_variant="cart_ablation_fre_replace_v2_proposal", validation_regression_penalty=0.)
        self.reference_calls = 0
        self.device = torch.device("cpu")
        self.reference_cache_settings = settings
        self.log = lambda *a, **kw: None
        self.log_dict = lambda *a, **kw: None

    def _reference_prediction(self, x):
        self.reference_calls += 1
        return .8 * x + .1


class Cached(cache.CachedValidationMixin, Plain):
    pass


def test_native_cold_warm_metrics_exact_and_current_model_never_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "runtime_protocol", lambda settings, device: dict(test="same"))
    torch.manual_seed(12)
    batches = []
    for task in (1, 3, 4, 5, 6):
        x, y = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
        batches.append(((["image"], torch.tensor([task]), [cache.content_identity(x[0], y[0])]), x, y))

    def run(module):
        module.on_validation_epoch_start()
        for i, batch in enumerate(batches): module.validation_step(batch, i)
        module.on_validation_epoch_end()
        return copy.deepcopy(module._validation_stats)

    expected = run(Plain())
    module = Cached(dict(directory=tmp_path))
    assert run(module) == expected
    assert module.reference_calls == 5 and module.reference_cache_misses == 5
    assert run(module) == expected
    assert module.reference_calls == 5 and module.reference_cache_hits == 5
    assert module.net.calls == 10
    module.net.offset = .01
    assert run(module) != expected
    assert module.reference_calls == 5 and module.net.calls == 15


def test_tagging_never_changes_training_metadata_or_tensor_values():
    class Data:
        def __init__(self, training): self.is_training = training
        def __getitem__(self, index): return ["name", 1], torch.ones(3, 16, 16), torch.zeros(3, 16, 16)
    tagged = cache.tagged_dataset(Data)
    assert len(tagged(True)[0][0]) == 2
    metadata, x, y = tagged(False)[0]
    assert len(metadata) == 3 and metadata[2] == cache.content_identity(x, y)


def test_batch8_migration_does_not_reanchor_or_change_any_checkpoint_state():
    saved = dict(epoch=7, global_step=3072, lr_schedulers=[dict(max_epochs=50, last_epoch=8)],
                 optimizer_states=[dict(param_groups=[dict(lr=1.5e-6)])],
                 loops={"fit_loop": {"epoch_loop.batch_progress": dict(is_last_batch=True, current=dict(completed=768))}})
    before = copy.deepcopy(saved)
    cfg = dict(source_recipe=dict(samples_per_epoch=3072), batch_size=4, accumulate=2, epochs=50)
    assert batch8_run.migrate(saved, cfg)["completed_epochs"] == 8
    assert saved == before


def test_cache_entrypoint_and_batch8_native_resume_command(tmp_path):
    old = dict(train_root="/data/Train", lists_root="/data/lists", seed=12, samples_per_epoch=3072,
               sampling="uniform_restoration", tasks=["denoise_25", "derain", "dehaze", "deblur", "enhance"],
               patch_size=192, num_workers=2, precision="bf16-mixed", lr=5e-6, backbone_lr=2e-6,
               new_module_lr=5e-5, backbone_scope="decoder_latent", validation_fraction=.1, init_ckpt="/official.ckpt")
    cfg = dict(source_recipe=old, run_name="b8", model_variant="cart_ablation_fre_replace_v2_proposal", epochs=50,
               batch_size=8, accumulate=1, checkpoint_directory=str(tmp_path), prepared_checkpoint=str(tmp_path / "prepared.ckpt"))
    argv = batch8_run.cached_command(cfg, tmp_path / "config.json", resume=True)
    assert argv[argv.index("-m") + 1].endswith("cached_train")
    assert argv[argv.index("--batch-size") + 1] == "8"
    assert argv[argv.index("--accumulate-grad-batches") + 1] == "1"
    assert argv[argv.index("--resume") + 1].endswith("last.ckpt")
    assert "--init-backbone" not in argv
