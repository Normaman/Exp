"""Final L1 only; complete epoch resume and proportional groupwise warmup."""

import math

import torch

from train_experiment import AdaIRExperiment as BaseExperiment, load_model_weights
from utils.cart_backbone_scope import is_cart_main_backbone_parameter
from experiments.official_msfn.data import EpochDataset
from .model import AdaIR
from .runtime import register


def lr_factor(step, total, warmup=384):
    if total <= warmup:
        raise ValueError("Training budget must exceed the 384-update warmup")
    if step < warmup:
        return .1 + .9 * step / warmup
    progress = min(max((step - warmup) / (total - warmup), 0.), 1.)
    return .1 + .9 * .5 * (1 + math.cos(math.pi * progress))


def resume_epoch(path, updates):
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    epoch, remainder = divmod(int(saved["global_step"]), updates)
    # Lightning's epoch field can denote the last processed epoch inside a
    # ModelCheckpoint callback, or the next epoch after fit() returns. The
    # completed update budget is unambiguous in either case.
    progress = saved.get("loops", {}).get("fit_loop", {}).get("epoch_loop.batch_progress", {})
    if (epoch < 1 or remainder or int(saved["epoch"]) not in {epoch-1, epoch}
            or progress.get("is_last_batch") is False):
        raise ValueError("Resume requires a completed-epoch checkpoint for the deterministic data stream")
    return epoch


class BandExperiment(BaseExperiment):
    def __init__(self, *args, reference_backbone=None, updates_per_epoch=384, **kwargs):
        if reference_backbone is None:
            raise ValueError("Provide the common fixed-baseline reference checkpoint")
        super().__init__(*args, reference_backbone=None, **kwargs)
        reference = AdaIR(configuration="band_residual_baseline")
        reference.load_state_dict(load_model_weights(reference_backbone), strict=False)
        reference.eval().requires_grad_(False)
        object.__setattr__(self, "_reference_net", reference)
        self.save_hyperparameters(dict(reference_backbone=reference_backbone,
            band_residual_version=1, loss="final_L1_only", updates_per_epoch=updates_per_epoch,
            lr_schedule="proportional_step_warmup_cosine_0.1", data_stream_version=1))

    def training_step(self, batch, batch_idx):
        _, degraded, clean = batch
        loss = torch.nn.functional.l1_loss(self.net(degraded).float(), clean.float())
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True,
                 batch_size=len(degraded))
        self.log_dict(self.net.adapter_diagnostics(), on_step=False, on_epoch=True,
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
                                      for name, p in groups.items()], weight_decay=.01)
        total = self.hparams.max_epochs * self.hparams.updates_per_epoch
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, total))
        return dict(optimizer=optimizer, lr_scheduler=dict(scheduler=scheduler, interval="step", frequency=1))

    def on_before_optimizer_step(self, optimizer):
        for group in optimizer.param_groups:
            self.log(f"lr_{group['name']}", group["lr"], on_step=True, on_epoch=False)

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        sampler = self.trainer.train_dataloader.sampler
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(self.current_epoch)


def main():
    import train_experiment as shared
    torch.set_float32_matmul_precision("high")
    register()
    original_parser = shared.build_parser
    args = original_parser().parse_args()
    effective = args.batch_size * args.accumulate_grad_batches
    if args.samples_per_epoch <= 0 or args.samples_per_epoch % effective:
        raise ValueError("samples-per-epoch must divide by effective batch")
    updates = args.samples_per_epoch // effective
    initial_epoch = resume_epoch(args.resume, updates) if args.resume else 0

    def parser():
        result = original_parser()
        result.set_defaults(initial_sampler_epoch=initial_epoch)
        return result

    class ConfiguredExperiment(BandExperiment):
        def __init__(self, *a, **kw):
            super().__init__(*a, updates_per_epoch=updates, **kw)

    shared.build_parser = parser
    shared.AdaIRExperiment = ConfiguredExperiment
    shared.AdaIRTrainDataset = EpochDataset
    shared.main()


if __name__ == "__main__":
    main()
