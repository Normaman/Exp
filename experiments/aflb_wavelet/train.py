"""L1-only trainer with the existing calibrated pilot schedule and epoch data.

No claim that conservative pilot LRs are optimal. No changes to the running
official_msfn study. Official weights initialize shared layers; removed AFLB
weights are deliberately NOT transplanted into the new block.
"""

import torch

from experiments.official_msfn.train import OfficialExperiment, resume_epoch
from experiments.official_msfn.data import EpochDataset
from .runtime import register


class WaveletExperiment(OfficialExperiment):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.save_hyperparameters(dict(aflb_wavelet_version=1,
            aflb_scope=self.net.wavelet_scope, aflb_arm=self.net.wavelet_arm,
            frequency_definition=("fixed_soft_cutoff_0.12" if self.net.wavelet_arm == "control" else
                f"{self.net.wavelet_arm}@{self.net.wavelet_scope};unreplaced_scales_fixed_soft0.12"),
            replacement_initialization="identity_not_pretrained_AFLB", loss="final_L1_only"))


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
    batch = args.batch_size * args.accumulate_grad_batches
    if args.samples_per_epoch <= 0 or args.samples_per_epoch % batch:
        raise ValueError("Samples per epoch must divide by effective batch")
    updates = args.samples_per_epoch // batch
    if args.resume:
        initial_epoch = resume_epoch(args.resume, updates)

    class ConfiguredExperiment(WaveletExperiment):
        def __init__(self, *a, **kw):
            super().__init__(*a, updates_per_epoch=updates, warmup_updates=args.warmup_updates,
                             lr_start_factor=args.lr_start_factor, lr_min_factor=args.lr_min_factor, **kw)

    shared.build_parser = parser
    shared.AdaIRExperiment = ConfiguredExperiment
    shared.AdaIRTrainDataset = EpochDataset
    shared.main()


if __name__ == "__main__":
    main()
