"""Content-addressed fixed-reference METRIC cache; current model is never cached."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import torch
from .continue_run import file_hash
from .run import ROOT


def content_identity(image, clean):
    """CPU worker, before device transfer/autocast; detects actual data changes."""
    h = hashlib.sha256()
    for value in (image, clean):
        if value.device.type != "cpu":
            raise ValueError("Compute identities on CPU, not via GPU readback")
        h.update(str((tuple(value.shape), str(value.dtype))).encode())
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def tagged_dataset(base):
    class TaggedDataset(base):
        def __getitem__(self, index):
            metadata, image, clean = super().__getitem__(index)
            if not self.is_training:
                metadata = [*metadata, content_identity(image, clean)]
            return metadata, image, clean
    return TaggedDataset


class ReferenceMetricCache:
    VERSION = 1

    def __init__(self, directory, protocol):
        self.protocol = protocol
        self.fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        self.path = Path(directory) / f"reference-{self.fingerprint}.json"
        self.records = {}
        self.dirty = False
        if self.path.is_file():
            saved = json.loads(self.path.read_text())
            if (saved.get("version") != self.VERSION or saved.get("protocol") != protocol
                    or saved.get("fingerprint") != self.fingerprint):
                raise RuntimeError(f"Invalid reference-cache metadata: {self.path}")
            self.records = saved["records"]
            for record in self.records.values():
                self._validate(record)

    @staticmethod
    def _validate(record):
        if set(record) != {"psnr", "ssim"} or not all(math.isfinite(v) for v in record.values()):
            raise RuntimeError("Invalid/nonfinite cached reference metric")

    def get(self, task, identity):
        return self.records.get(f"{task}:{identity}")

    def put(self, task, identity, values):
        self._validate(values)
        self.records[f"{task}:{identity}"] = values
        self.dirty = True

    def flush(self):
        if not self.dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(self.path.name + ".tmp")
        temp.write_text(json.dumps(dict(version=self.VERSION, protocol=self.protocol,
            fingerprint=self.fingerprint, records=self.records), indent=2, allow_nan=False) + "\n")
        temp.replace(self.path)
        self.dirty = False


def runtime_protocol(settings, device):
    return dict(version=1, settings=settings["protocol"],
                reference_sha256=file_hash(settings["reference"]),
                implementation_sha256={name: file_hash(ROOT / name) for name in (
                    "train_experiment.py", "net/model_original.py", "net/model_original_runtime.py",
                    "utils/model_factory.py", "utils/dataset_utils.py", "utils/degradation_utils.py",
                    "utils/image_utils.py", "experiments/local_band_transfer_v2/cached_validation.py")},
                torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                device_type=device.type, device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                autocast_enabled=torch.is_autocast_enabled(device.type),
                autocast_dtype=str(torch.get_autocast_dtype(device.type)),
                matmul_precision=torch.get_float32_matmul_precision(),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                allow_tf32_cudnn=torch.backends.cudnn.allow_tf32)


class CachedValidationMixin:
    """Cache only the reference. Keep native metric/selection formulas."""

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self.reference_cache_hits = self.reference_cache_misses = 0

    def validation_step(self, batch, batch_idx):
        from train_experiment import batch_ssim
        del batch_idx
        metadata, degraded, clean = batch
        if (degraded.shape[0] != 1 or len(metadata) != 3 or self._reference_net is None
                or self.hparams.model_variant != "cart_ablation_fre_replace_v2_proposal"):
            raise RuntimeError("Cache requires exact proposal, tagged samples, fixed reference, validation batch1")
        if not hasattr(self, "_reference_metric_cache"):
            settings = self.reference_cache_settings
            self._reference_metric_cache = ReferenceMetricCache(settings["directory"], runtime_protocol(settings, degraded.device))
        cache = self._reference_metric_cache
        task = int(metadata[1][0])
        identity = metadata[2][0]
        baseline = cache.get(task, identity)
        if baseline is None:
            base = self._reference_prediction(degraded).float().clamp(0, 1)
            mse = (base - clean.float()).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
            baseline = dict(psnr=float((-10 * torch.log10(mse))[0]), ssim=float(batch_ssim(base, clean.float())[0]))
            cache.put(task, identity, baseline)
            self.reference_cache_misses += 1
        else:
            self.reference_cache_hits += 1
        restored = self.net(degraded).float().clamp(0, 1)
        diagnostics = self.net.adapter_diagnostics()
        if diagnostics:
            self.log_dict({f"val_{key}": value for key, value in diagnostics.items()},
                          on_step=False, on_epoch=True, batch_size=1)
        mse = (restored - clean.float()).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        row = self._validation_stats[task]
        row["count"] += 1
        row["psnr"] += float((-10 * torch.log10(mse))[0])
        row["ssim"] += float(batch_ssim(restored, clean.float())[0])
        row["base_psnr"] += baseline["psnr"]
        row["base_ssim"] += baseline["ssim"]

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        if hasattr(self, "_reference_metric_cache"):
            self._reference_metric_cache.flush()
        # No reference weights are needed on GPU during warm-cache epochs.
        if self._reference_net is not None:
            self._reference_net.cpu()
        print(f"Fixed-reference cache: hits={self.reference_cache_hits}, misses={self.reference_cache_misses}; "
              "current model still validated on ALL samples.", flush=True)
