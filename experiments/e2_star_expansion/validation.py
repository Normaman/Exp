"""Reuse the identical holdout, replacing only the donor architecture loader."""
from experiments.star_encoder import validation as shared
from experiments.star_encoder_transfer.model import AdaIR as SelectedEncoder


def full_validation(net, official, cfg):
    old = shared.Source
    # The reference cache fingerprint already includes the selected checkpoint
    # SHA. Do not accidentally load it into the former soft-TKSA-only model.
    shared.Source = lambda **_: SelectedEncoder(configuration='star_encoder_transfer_l2_joint')
    try:
        return shared.full_validation(net, official, cfg)
    finally:
        shared.Source = old
