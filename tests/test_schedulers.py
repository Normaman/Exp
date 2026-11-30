import math

import torch

from utils.schedulers import LinearWarmupCosineAnnealingLR


def test_zero_warmup_starts_each_group_at_its_base_lr():
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.AdamW([
        {"params": [parameter], "lr": 5e-6},
        {"params": [torch.nn.Parameter(torch.ones(()))], "lr": 2e-6},
    ])
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer, warmup_epochs=0, max_epochs=20, warmup_start_lr=0.0
    )

    assert [group["lr"] for group in optimizer.param_groups] == [5e-6, 2e-6]

    optimizer.step()
    scheduler.step()
    factor = 0.5 * (1 + math.cos(math.pi / 20))
    assert math.isclose(optimizer.param_groups[0]["lr"], 5e-6 * factor, rel_tol=1e-12)
    assert math.isclose(optimizer.param_groups[1]["lr"], 2e-6 * factor, rel_tol=1e-12)
