"""L1-only official initialization with conservative groupwise step scheduling.

Peak rates: pretrained backbone 5e-7, frequency 1e-6, new FFNs 5e-5.
One epoch (384 updates) proportional warmup from 10%, then cosine decay to
10%. These are conservative pilot settings, not experimentally optimal LRs.
All arms reset AdamW at OFFICIAL initialization; --resume restores the entire
optimizer/scheduler and epoch-addressed data stream instead of warming again.
"""

import math

import torch

from train_experiment import AdaIRExperiment as BaseExperiment, load_model_weights
from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from utils.cart_backbone_scope import is_cart_main_backbone_parameter
from utils.dataset_utils import TASK_NAMES
from .data import EpochDataset
from .runtime import register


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
        raise ValueError("Only completed-epoch checkpoints can restore this epoch-addressed data stream")
    return epoch


class OfficialExperiment(BaseExperiment):
    def __init__(self, *args, reference_backbone=None, updates_per_epoch=384,
                 warmup_updates=384, lr_start_factor=.1, lr_min_factor=.1, **kwargs):
        if reference_backbone is None:
            raise ValueError("A fixed official reference is required")
        super().__init__(*args, reference_backbone=None, **kwargs)
        # FP32 FFT makes the native original masks safe for AMP192 validation.
        reference = FrequencyAdaIR(configuration="original")
        reference.load_state_dict(load_model_weights(reference_backbone), strict=True)
        reference.eval().requires_grad_(False)
        object.__setattr__(self, "_reference_net", reference)
        lr_factor(0, self.hparams.max_epochs * updates_per_epoch, warmup_updates,
                  lr_start_factor, lr_min_factor)
        self.save_hyperparameters(dict(reference_backbone=reference_backbone, official_msfn_version=1,
            updates_per_epoch=updates_per_epoch, warmup_updates=warmup_updates,
            lr_start_factor=lr_start_factor, lr_min_factor=lr_min_factor,
            loss="final_L1_only", frequency_definition="fixed_soft_cutoff_0.12", haze_tolerance=.02,
            data_stream_version=1, lr_schedule="groupwise_step_warmup_cosine"))

    def training_step(self, batch, batch_idx):
        _, degraded, clean = batch
        loss = torch.nn.functional.l1_loss(self.net(degraded).float(), clean.float())
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True,
                 batch_size=len(degraded))
        return loss

    def configure_optimizers(self):
        groups = {"frequency_shared": [], "new_modules": [], "main_backbone": []}
        for name, parameter in self.net.named_parameters():
            if not parameter.requires_grad:
                continue
            group = ("new_modules" if self.net.is_adapter_parameter(name) else
                     "main_backbone" if is_cart_main_backbone_parameter(name) else "frequency_shared")
            groups[group].append(parameter)
        rates = dict(frequency_shared=self.hparams.learning_rate,
                     new_modules=self.hparams.new_module_learning_rate,
                     main_backbone=self.hparams.cart_backbone_learning_rate)
        optimizer = torch.optim.AdamW([dict(params=p, lr=rates[name], name=name)
                                      for name, p in groups.items()], weight_decay=.01)
        total = self.hparams.max_epochs * self.hparams.updates_per_epoch
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(
            step, total, self.hparams.warmup_updates, self.hparams.lr_start_factor, self.hparams.lr_min_factor))
        return dict(optimizer=optimizer, lr_scheduler=dict(scheduler=scheduler, interval="step", frequency=1))

    def on_before_optimizer_step(self, optimizer):
        for group in optimizer.param_groups:
            self.log(f"lr_{group['name']}", group["lr"], on_step=True, on_epoch=False)

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        sampler = self.trainer.train_dataloader.sampler
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(self.current_epoch)

    def on_validation_epoch_end(self):
        values, ssim_values, metrics = {}, {}, {}
        for task, name in TASK_NAMES.items():
            stats = self._validation_stats[task]
            if not stats["count"]:
                raise RuntimeError(f"No validation samples for {name}")
            count = stats["count"]
            values[task] = (stats["psnr"] - stats["base_psnr"]) / count
            ssim_values[task] = (stats["ssim"] - stats["base_ssim"]) / count
            metrics.update({f"val_psnr_{name}": stats["psnr"] / count,
                            f"val_delta_psnr_{name}": values[task],
                            f"val_ssim_{name}": stats["ssim"] / count,
                            f"val_delta_ssim_{name}": ssim_values[task]})
        families = dict(denoise=sum(values[t] for t in (0, 1, 2)) / 3, derain=values[3],
                        dehaze=values[4], deblur=values[5], enhance=values[6])
        focus = (families["denoise"] + families["derain"]) / 2
        penalty = sum(max(-v, 0) for v in values.values()) / 7
        feasible = families["dehaze"] >= -.02
        score = focus - 2 * penalty if feasible else -1000 + families["dehaze"] + .02
        metrics.update({f"val_delta_psnr_{k}": v for k, v in families.items()})
        metrics.update(val_score=score, val_focus_delta_psnr=focus, val_haze_feasible=float(feasible),
                       val_focus_improved=float(families["denoise"] > 0 and families["derain"] > 0),
                       val_regression_penalty=penalty, val_macro_delta_psnr=sum(families.values()) / 5)
        self.log_dict(metrics, on_epoch=True)


def main():
    import train_experiment as shared
    torch.set_float32_matmul_precision("high")
    register()
    original_parser = shared.build_parser
    initial_epoch = 0

    def parser():
        result = original_parser()
        result.add_argument("--warmup-updates", type=int, default=384)
        result.add_argument("--lr-start-factor", type=float, default=.1)
        result.add_argument("--lr-min-factor", type=float, default=.1)
        result.set_defaults(initial_sampler_epoch=initial_epoch)
        return result

    args = parser().parse_args()
    effective_batch = args.batch_size * args.accumulate_grad_batches
    if args.samples_per_epoch <= 0 or args.samples_per_epoch % effective_batch:
        raise ValueError("samples-per-epoch must be divisible by effective batch")
    updates = args.samples_per_epoch // effective_batch
    if args.resume is not None:
        initial_epoch = resume_epoch(args.resume, updates)

    class ConfiguredExperiment(OfficialExperiment):
        def __init__(self, *a, **kw):
            super().__init__(*a, updates_per_epoch=updates, warmup_updates=args.warmup_updates,
                             lr_start_factor=args.lr_start_factor, lr_min_factor=args.lr_min_factor, **kw)

    shared.build_parser = parser
    shared.AdaIRExperiment = ConfiguredExperiment
    shared.AdaIRTrainDataset = EpochDataset
    shared.main()


if __name__ == "__main__":
    main()
