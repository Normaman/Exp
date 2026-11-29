"""Offline, same-budget RGB continuation; reference and loss match across arms."""

from experiments.rgb_kba.train import KBAExperiment
from .runtime import register


class MSFNExperiment(KBAExperiment):
    """Reuse the tested frozen-RGB reference, focus score and RGB supervision.

No KBA model or operator is built. The inherited helper only implements
RGB-head trainability and validation selection (noise/rain focus, haze guard).
New FFNs are identified BEFORE the backbone group and get the new-module LR.
"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.save_hyperparameters(dict(msfn_study_version=1,
                                      msfn_replaced_indices=list(self.net.replaced_indices),
                                      msfn_initialization="RGB common weights; random replacement FFNs"))


def main():
    import torch
    import train_experiment
    torch.set_float32_matmul_precision("high")
    register()
    train_experiment.AdaIRExperiment = MSFNExperiment
    train_experiment.main()


if __name__ == "__main__":
    main()
