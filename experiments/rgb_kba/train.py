"""Offline RGB continuation with a fixed RGB validation reference."""

import torch

from experiments.restoration_state.model import AdaIR as RGBAdaIR
from experiments.restoration_state.train import StateExperiment
from train_experiment import load_model_weights
from utils.dataset_utils import TASK_NAMES
from .runtime import register


# Validation-crop tolerance relative to the frozen INITIAL RGB model. This is
# a checkpoint-selection constraint, not a promise of test-set preservation.
HAZE_TOLERANCE = .02


def selection_metrics(task_deltas):
    if set(task_deltas) != set(TASK_NAMES):
        raise RuntimeError("RGB KBA selection requires all seven validation conditions")
    families = dict(denoise=sum(task_deltas[i] for i in (0, 1, 2)) / 3,
                    derain=task_deltas[3], dehaze=task_deltas[4],
                    deblur=task_deltas[5], enhance=task_deltas[6])
    focus = (families["denoise"] + families["derain"]) / 2
    regression = sum(max(-value, 0.) for value in task_deltas.values()) / 7
    feasible = families["dehaze"] >= -HAZE_TOLERANCE
    score = focus - 2 * regression if feasible else -1000 + families["dehaze"] + HAZE_TOLERANCE
    return families, dict(val_score=score, val_focus_delta_psnr=focus,
                          val_regression_penalty=regression,
                          val_haze_feasible=float(feasible),
                          val_focus_improved=float(families["denoise"] > 0 and families["derain"] > 0),
                          val_macro_delta_psnr=sum(families.values()) / 5)


class KBAExperiment(StateExperiment):
    def _configure_cart_trainability(self):
        super()._configure_cart_trainability()
        # These are pretrained RGB parameters in the shared low-LR group.
        # The shared trainer would otherwise freeze non-adapter state heads.
        for name, parameter in self.net.named_parameters():
            if name.startswith(("state_proposals.", "state_updates.", "state_feedback.", "state_carry")):
                parameter.requires_grad_(True)

    def __init__(self, *args, reference_backbone=None, **kwargs):
        if reference_backbone is None:
            raise ValueError("--reference-backbone must point to the initial RGB checkpoint")
        super().__init__(*args, reference_backbone=None, **kwargs)
        reference = RGBAdaIR(configuration="state_rgb")
        reference.load_state_dict(load_model_weights(reference_backbone), strict=True)
        reference.eval().requires_grad_(False)
        object.__setattr__(self, "_reference_net", reference)
        # CSVLogger serializes hparams_initial, while checkpoints serialize
        # hparams. Refresh BOTH via Lightning's public API; mutating hparams
        # alone leaves the YAML snapshot missing these study-specific fields.
        self.save_hyperparameters(dict(reference_backbone=reference_backbone,
                                       kba_haze_tolerance=HAZE_TOLERANCE,
                                       kba_selection_version=1))

    def training_step(self, batch, batch_idx):
        loss = super().training_step(batch, batch_idx)
        self.log_dict({f"train_{key}": value for key, value in self.net.adapter_diagnostics().items()
                       if key.startswith("local_")}, on_step=False, on_epoch=True,
                      batch_size=len(batch[1]))
        return loss

    def on_validation_epoch_end(self):
        deltas = {}
        ssim_deltas = {}
        metrics = {}
        for task_id, name in TASK_NAMES.items():
            stats = self._validation_stats[task_id]
            count = stats["count"]
            if not count:
                raise RuntimeError(f"Validation has no samples for {name}")
            psnr, ssim = stats["psnr"] / count, stats["ssim"] / count
            deltas[task_id] = psnr - stats["base_psnr"] / count
            ssim_deltas[task_id] = ssim - stats["base_ssim"] / count
            metrics.update({f"val_psnr_{name}": psnr, f"val_ssim_{name}": ssim,
                            f"val_delta_psnr_{name}": deltas[task_id],
                            f"val_delta_ssim_{name}": ssim_deltas[task_id]})
        families, selection = selection_metrics(deltas)
        metrics.update({f"val_delta_psnr_{name}": value for name, value in families.items()})
        metrics.update(selection)
        self.log_dict(metrics, on_epoch=True)
        self.log("val_macro_delta_ssim", (sum(ssim_deltas[i] for i in (0, 1, 2)) / 3 +
                                         sum(ssim_deltas[i] for i in (3, 4, 5, 6))) / 5,
                 on_epoch=True)


def main():
    torch.set_float32_matmul_precision("high")
    register()
    import train_experiment
    train_experiment.AdaIRExperiment = KBAExperiment
    train_experiment.main()


if __name__ == "__main__":
    main()
