"""Stage-trained counterfactual restoration-utility routing."""

from __future__ import annotations

import torch.nn as nn

from net.model_crur import AdaIR as CRURAdaIR


class AdaIR(CRURAdaIR):
    """CRUR with symmetry-breaking router initialization for staged training."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Zero initialization made every pixel start at exactly [0.25] * 4.
        # A tiny perturbation preserves the near-uniform prior while allowing
        # expert-specific supervision to break symmetry immediately.
        nn.init.normal_(self.utility_router.router[-1].weight, std=1e-3)
        nn.init.zeros_(self.utility_router.router[-1].bias)
