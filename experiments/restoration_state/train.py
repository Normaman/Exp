"""Offline trainer using the existing data split, optimizer and checkpoint policy."""

from .runtime import register
from .objective import objective, stage_metrics
from train_experiment import AdaIRExperiment as BaseExperiment
from utils.dataset_utils import TASK_NAMES


class StateExperiment(BaseExperiment):
    def training_step(self, batch, batch_idx):
        _, degraded, clean = batch
        output, stages = self.net.forward_with_stages(degraded)
        loss, metrics = objective(output, stages, clean, self.net.state_arm)
        self.log_dict(metrics, on_step=False, on_epoch=True, batch_size=len(degraded))
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True,
                 batch_size=len(degraded))
        return loss

    def validation_step(self, batch, batch_idx):
        self.net.capture_stages = True
        try:
            # Reuse the exact native final-output score and checkpoint selection.
            super().validation_step(batch, batch_idx)
            metadata, degraded, clean = batch
            values = stage_metrics(self.net.latest_stages, clean)
            ids = metadata[1].to(clean.device)
            for task_id, task in TASK_NAMES.items():
                mask = ids == task_id
                if mask.any():
                    self.log_dict({f"val_state_{key}_{task}": value[mask].mean()
                                   for key, value in values.items()},
                                  on_step=False, on_epoch=True, batch_size=int(mask.sum()))
        finally:
            self.net.capture_stages = False
            self.net.latest_stages = None


def main():
    import torch
    # Match the shared script's __main__ setup, which a module wrapper bypasses.
    torch.set_float32_matmul_precision("high")
    register()
    import train_experiment
    train_experiment.AdaIRExperiment = StateExperiment
    train_experiment.main()


if __name__ == "__main__":
    main()
