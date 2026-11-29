"""L1 continuation from official AdaIR, with matched data and step schedules.

Candidate peak rates: backbone 2e-6 / frequency 5e-6 / new attention 5e-5.
These are pilot settings, not an empirically optimal recipe. Existing integer
frequency masks and GDFNs are retained. No expert/RGB/auxiliary loss is used.
Run through the study queue, which pins source, weights, data and recipe.
"""

import math

import torch

from train_experiment import AdaIRExperiment as BaseExperiment, load_model_weights
from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from utils.cart_backbone_scope import is_cart_main_backbone_parameter
from utils.dataset_utils import TASK_NAMES
from experiments.official_msfn.data import EpochDataset
from .runtime import (FREQUENCY_DEFINITION, VERSION, VARIANTS, register,
                      source_digest, training_data_digest)


def lr_factor(step, total_updates, warmup_updates=384, start_factor=.1, min_factor=.1):
    if total_updates <= warmup_updates or warmup_updates < 0:
        raise ValueError("Total updates must exceed nonnegative warmup updates")
    if not 0 < start_factor <= 1 or not 0 < min_factor <= 1:
        raise ValueError("LR factors must lie in (0,1]")
    if step < warmup_updates:
        return start_factor + (1 - start_factor) * step / max(warmup_updates, 1)
    progress = min(max((step - warmup_updates) / (total_updates - warmup_updates), 0.), 1.)
    return min_factor + (1 - min_factor) * .5 * (1 + math.cos(math.pi * progress))


def resume_epoch(path, updates_per_epoch):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    epoch = int(checkpoint["epoch"]) + 1
    if checkpoint["global_step"] != epoch * updates_per_epoch:
        raise ValueError("Only completed-epoch checkpoints can restore this deterministic data stream")
    return epoch


def sparse_progress(successful_updates, warmup_updates):
    if successful_updates < 0 or warmup_updates < 0:
        raise ValueError("Sparse schedule counts must be nonnegative")
    return min(1., successful_updates / warmup_updates) if warmup_updates else 1.


class SparseAttentionExperiment(BaseExperiment):
    def __init__(self, *args, reference_backbone=None, updates_per_epoch=384,
                 warmup_updates=384, lr_start_factor=.1, lr_min_factor=.1,
                 sparse_warmup_updates=384,
                 study_fingerprint=None, source_sha256=None, training_data_sha256=None,
                 official_sha256=None, training_precision="bf16-mixed", **kwargs):
        if reference_backbone is None:
            raise ValueError("A fixed official reference is required")
        if training_precision not in {"bf16-mixed", "32-true"}:
            raise ValueError("This study requires bf16-mixed or 32-true; FP16 failed gradient preflight")
        super().__init__(*args, reference_backbone=None, **kwargs)
        if not 0 <= sparse_warmup_updates <= updates_per_epoch:
            raise ValueError("Sparse warmup must finish by the first validation")
        self._optimizer_attempted_steps = 0
        self._optimizer_successful_steps = 0
        self.net.set_sparse_progress(1. if sparse_warmup_updates == 0 else 0.)
        reference = FrequencyAdaIR(configuration="original")
        reference.load_state_dict(load_model_weights(reference_backbone), strict=True)
        reference.eval().requires_grad_(False)
        object.__setattr__(self, "_reference_net", reference)
        lr_factor(0, self.hparams.max_epochs * updates_per_epoch, warmup_updates,
                  lr_start_factor, lr_min_factor)
        self.save_hyperparameters(dict(reference_backbone=reference_backbone,
            sparse_attention_version=VERSION, updates_per_epoch=updates_per_epoch,
            sparse_warmup_updates=sparse_warmup_updates,
            warmup_updates=warmup_updates, lr_start_factor=lr_start_factor,
            lr_min_factor=lr_min_factor, loss="final_L1_only",
            frequency_definition=FREQUENCY_DEFINITION, haze_tolerance=.02,
            data_stream_version=1, lr_schedule="groupwise_step_warmup_cosine",
            selection_rule="positive_noise_and_rain_haze_guard_then_focus_penalty",
            study_fingerprint=study_fingerprint, source_sha256=source_sha256,
            training_data_sha256=training_data_sha256, official_sha256=official_sha256,
            training_precision=training_precision))

    def training_step(self, batch, batch_idx):
        _, degraded, clean = batch
        loss = torch.nn.functional.l1_loss(self.net(degraded).float(), clean.float())
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True,
                 batch_size=len(degraded))
        return loss

    def configure_optimizers(self):
        groups = {"frequency_shared": [], "new_modules": [], "main_backbone": []}
        for name, parameter in self.net.named_parameters():
            if parameter.requires_grad:
                group = ("new_modules" if self.net.is_adapter_parameter(name) else
                         "main_backbone" if is_cart_main_backbone_parameter(name) else "frequency_shared")
                groups[group].append(parameter)
        rates = dict(frequency_shared=self.hparams.learning_rate,
                     new_modules=self.hparams.new_module_learning_rate,
                     main_backbone=self.hparams.cart_backbone_learning_rate)
        optimizer = torch.optim.AdamW([dict(params=p, lr=rates[name], name=name)
                                      for name, p in groups.items() if p], weight_decay=.01)
        # This hook is only called for a real optimizer.step(), unlike
        # Lightning's global_step, which also advances after a GradScaler skip.
        optimizer.register_step_post_hook(self._record_optimizer_update)
        total = self.hparams.max_epochs * self.hparams.updates_per_epoch
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(
            step, total, self.hparams.warmup_updates, self.hparams.lr_start_factor,
            self.hparams.lr_min_factor))
        return dict(optimizer=optimizer,
                    lr_scheduler=dict(scheduler=scheduler, interval="step", frequency=1))

    def _record_optimizer_update(self, optimizer, args, kwargs):
        self._optimizer_successful_steps += 1
        self.net.set_sparse_progress(sparse_progress(
            self._optimizer_successful_steps, self.hparams.sparse_warmup_updates))

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        before = self._optimizer_successful_steps
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        self._optimizer_attempted_steps += 1
        skipped = self._optimizer_successful_steps == before
        self.log("optimizer_step_skipped", float(skipped), on_step=True, on_epoch=True, batch_size=1)
        self.log("optimizer_successful_steps", float(self._optimizer_successful_steps),
                 on_step=True, on_epoch=False)
        self.log("optimizer_skipped_steps",
                 float(self._optimizer_attempted_steps - self._optimizer_successful_steps),
                 on_step=True, on_epoch=False)

    def on_before_optimizer_step(self, optimizer):
        # Aggregate once on device; max_norm=inf preserves finite gradients.
        # BF16/FP32 do not silently skip nonfinite updates, so fail before any
        # parameter mutation rather than saving a corrupted continuation.
        norm = torch.nn.utils.clip_grad_norm_(
            [p for group in optimizer.param_groups for p in group["params"]],
            max_norm=float("inf"), error_if_nonfinite=True)
        self.log("gradient_norm", norm, on_step=True, on_epoch=False)
        for group in optimizer.param_groups:
            self.log(f"lr_{group['name']}", group["lr"], on_step=True, on_epoch=False)

    def on_train_epoch_start(self):
        self._configure_cart_trainability()
        sampler = self.trainer.train_dataloader.sampler
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(self.current_epoch)
        print(f"{self.hparams.model_variant.upper()} epoch {self.current_epoch}; "
              "decoder+latent+frequency unfrozen; original integer frequency masks; L1 only")

    def on_validation_epoch_end(self):
        if (self.net.sparse_arm == "tksa" and self._trainer is not None
                and not self.trainer.sanity_checking
                and self.net.get_sparse_progress() < 1. - 1e-7):
            raise RuntimeError("Formal validation requires the complete sparse schedule")
        values, metrics = {}, {}
        for task, name in TASK_NAMES.items():
            stats = self._validation_stats[task]
            count = stats["count"]
            if not count:
                raise RuntimeError(f"No validation samples for {name}")
            values[task] = (stats["psnr"] - stats["base_psnr"]) / count
            metrics.update({f"val_psnr_{name}": stats["psnr"] / count,
                f"val_delta_psnr_{name}": values[task], f"val_ssim_{name}": stats["ssim"] / count,
                f"val_delta_ssim_{name}": (stats["ssim"] - stats["base_ssim"]) / count})
        families = dict(denoise=sum(values[t] for t in (0, 1, 2)) / 3,
                        derain=values[3], dehaze=values[4], deblur=values[5], enhance=values[6])
        focus = (families["denoise"] + families["derain"]) / 2
        penalty = sum(max(-v, 0) for v in values.values()) / 7
        feasible = families["dehaze"] >= -.02
        focus_improved = families["denoise"] > 0 and families["derain"] > 0
        joint_feasible = feasible and focus_improved
        raw_score = focus - 2 * penalty
        # The compact best checkpoint and the final acceptance decision use
        # the SAME constraints. Otherwise a single-task regression with a high
        # average score could delete an earlier genuinely acceptable best.
        shortfall = (min(families["dehaze"] + .02, 0.)
                     + min(families["denoise"], 0.) + min(families["derain"], 0.))
        score = raw_score if joint_feasible else -1000 + min(raw_score, 0.) + shortfall
        metrics.update({f"val_delta_psnr_{k}": v for k, v in families.items()})
        metrics.update(val_score=score, val_focus_delta_psnr=focus,
            val_haze_feasible=float(feasible),
            val_focus_improved=float(focus_improved), val_joint_feasible=float(joint_feasible),
            val_raw_score=raw_score,
            val_regression_penalty=penalty, val_macro_delta_psnr=sum(families.values()) / 5)
        metrics.update({f"adapter_{key}": value for key, value in self.net.adapter_diagnostics().items()})
        self.log_dict(metrics, on_epoch=True)

    def on_load_checkpoint(self, checkpoint):
        saved = checkpoint.get("hyper_parameters", {})
        keys = ("model_variant", "max_epochs", "learning_rate", "new_module_learning_rate",
                "cart_backbone_learning_rate", "cart_backbone_scope", "cart_train_scope",
                "updates_per_epoch", "warmup_updates", "sparse_warmup_updates", "lr_start_factor", "lr_min_factor",
                "frequency_definition", "sparse_attention_version", "selection_rule", "study_fingerprint",
                "source_sha256", "training_data_sha256", "official_sha256", "training_precision")
        for key in keys:
            if saved.get(key) != self.hparams.get(key):
                raise RuntimeError(f"Resume configuration/provenance changed: {key}")
        counts = checkpoint.get("sparse_attention_optimizer_steps", {})
        attempted, successful = counts.get("attempted"), counts.get("successful")
        if (type(attempted) is not int or type(successful) is not int
                or not 0 <= successful <= attempted
                or ("global_step" in checkpoint and checkpoint["global_step"] != attempted)):
            raise RuntimeError("Missing/inconsistent actual optimizer-step counters in checkpoint")
        self._optimizer_attempted_steps, self._optimizer_successful_steps = attempted, successful
        expected = sparse_progress(successful, self.hparams.sparse_warmup_updates)
        if self.net.sparse_arm == "tksa":
            saved_progress = checkpoint.get("state_dict", {}).get("net.decoder_level1.2.attn.sparse_progress")
            if saved_progress is None or not math.isclose(float(saved_progress), expected, abs_tol=1e-6):
                raise RuntimeError("Sparse schedule does not match real optimizer-step counters")

    def on_save_checkpoint(self, checkpoint):
        checkpoint["sparse_attention_optimizer_steps"] = dict(
            attempted=self._optimizer_attempted_steps, successful=self._optimizer_successful_steps)


def main():
    import train_experiment as shared
    from utils.evaluation_progress import file_digest
    torch.set_float32_matmul_precision("high")
    register()
    original_parser = shared.build_parser
    initial_epoch = 0

    def parser():
        result = original_parser()
        for action in result._actions:
            if action.dest == "precision":
                action.choices = ("bf16-mixed", "32-true")
        result.set_defaults(precision="bf16-mixed")
        result.add_argument("--warmup-updates", type=int, default=384)
        result.add_argument("--sparse-warmup-updates", type=int, default=384)
        result.add_argument("--lr-start-factor", type=float, default=.1)
        result.add_argument("--lr-min-factor", type=float, default=.1)
        for flag in ("study-fingerprint", "source-sha256", "training-data-sha256", "official-sha256"):
            result.add_argument("--" + flag, required=True)
        result.set_defaults(initial_sampler_epoch=initial_epoch)
        return result

    args = parser().parse_args()
    if args.model_variant not in VARIANTS.values():
        raise ValueError("This entry point accepts only sparse-attention study arms")
    if args.precision not in {"bf16-mixed", "32-true"}:
        raise ValueError("Use bf16-mixed or 32-true; FP16 failed the official-mask gradient preflight")
    if args.precision == "bf16-mixed" and args.accelerator in {"gpu", "auto"}:
        if args.accelerator == "gpu" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for the requested BF16 GPU training")
        if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support BF16; rerun the entire study with --precision 32-true")
    effective_batch = args.batch_size * args.accumulate_grad_batches
    if args.samples_per_epoch <= 0 or args.samples_per_epoch % effective_batch:
        raise ValueError("samples-per-epoch must be divisible by effective batch")
    if args.source_sha256 != source_digest() or args.training_data_sha256 != training_data_digest():
        raise RuntimeError("Source/data changed after the queue prepared this job")
    if args.reference_backbone is None or file_digest(args.reference_backbone) != args.official_sha256:
        raise RuntimeError("Official reference checkpoint changed")
    if args.init_backbone is not None and file_digest(args.init_backbone) != args.official_sha256:
        raise RuntimeError("Initial weights must match the fixed official reference")
    updates = args.samples_per_epoch // effective_batch
    if args.resume is not None:
        initial_epoch = resume_epoch(args.resume, updates)

    class ConfiguredExperiment(SparseAttentionExperiment):
        def __init__(self, *a, **kw):
            super().__init__(*a, updates_per_epoch=updates, warmup_updates=args.warmup_updates,
                sparse_warmup_updates=args.sparse_warmup_updates,
                lr_start_factor=args.lr_start_factor, lr_min_factor=args.lr_min_factor,
                study_fingerprint=args.study_fingerprint, source_sha256=args.source_sha256,
                training_data_sha256=args.training_data_sha256,
                official_sha256=args.official_sha256, training_precision=args.precision, **kw)

    # The common CLI owns the dataloaders and Lightning launcher. Restore its
    # bindings even on errors so importing/calling this entry point is isolated.
    previous = (shared.build_parser, shared.AdaIRExperiment, shared.AdaIRTrainDataset)
    try:
        shared.build_parser = parser
        shared.AdaIRExperiment = ConfiguredExperiment
        shared.AdaIRTrainDataset = EpochDataset
        shared.main()
    finally:
        shared.build_parser, shared.AdaIRExperiment, shared.AdaIRTrainDataset = previous


if __name__ == "__main__":
    main()
