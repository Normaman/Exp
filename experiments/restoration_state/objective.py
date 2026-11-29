"""Shared supervision and image-grounded, per-sample stage measurements."""

import torch
from torch.nn import functional as F

from .model import analysis, resize

STAGE_WEIGHT = .1
CORRECTION_WEIGHT = .05


def remaining_target(before, clean):
    return analysis(resize(clean, before.shape[-2:]) - before.detach())


def objective(output, stages, clean, arm):
    final = F.l1_loss(output.float(), clean.float())
    zero = final.new_zeros(())
    if not stages:
        return final, dict(state_final_l1=final, state_deep_l1=zero, state_correction_l1=zero)
    # Same image supervision in all five progressive arms. All three "before"
    # estimates are anchored independently; the final "after" is supervised above.
    pre = torch.stack([F.l1_loss(s["before"], resize(clean, s["before"].shape[-2:]))
                       for s in stages]).mean()
    post = torch.stack([F.l1_loss(s["after"], resize(clean, s["after"].shape[-2:]))
                        for s in stages[:-1]]).mean()
    deep = (pre + post) / 2
    # Same Haar-domain target for RGB and band arms: loss choice is controlled.
    correction = torch.stack([F.l1_loss(analysis(s["correction"]),
                                        remaining_target(s["before"], clean)) for s in stages]).mean()
    weight = 0. if arm == "no_aux" else CORRECTION_WEIGHT
    loss = final + STAGE_WEIGHT * deep + weight * correction
    return loss, dict(state_final_l1=final, state_deep_l1=deep,
                      state_correction_l1=correction,
                      state_weighted_correction_l1=weight * correction)


@torch.no_grad()
def stage_metrics(stages, clean):
    """Vectors of per-image measurements; no pseudoreplication over pixels.

    Before/after comparisons are within one scale. Cross-stage comparisons
    first downsample every estimate to the first stage's common resolution.
    """
    result = {}
    if not stages:
        return result
    common_size = stages[0]["after"].shape[-2:]
    common_target = resize(clean.float(), common_size)
    previous = None
    for index, stage in enumerate(stages):
        before, after, correction = (stage[key].float() for key in ("before", "after", "correction"))
        target = resize(clean.float(), before.shape[-2:])
        remaining = target - before
        pred = analysis(correction).reshape(clean.shape[0], 3, 4, -1)
        truth = analysis(remaining).reshape(clean.shape[0], 3, 4, -1)
        prefix = f"stage{index + 1}"
        dot = (pred * truth).sum((1, 3))
        denominator = pred.square().sum((1, 3)).sqrt() * truth.square().sum((1, 3)).sqrt()
        cosine = dot / denominator.clamp_min(1e-12)
        for band, name in enumerate(("ll", "lh", "hl", "hh")):
            # Undefined direction for a zero vector is represented as 0 with
            # an explicit valid fraction, never evidence of disagreement.
            result[f"{prefix}_{name}_cosine"] = cosine[:, band]
            result[f"{prefix}_{name}_cosine_valid"] = (denominator[:, band] > 1e-12).float()
            result[f"{prefix}_{name}_remaining_mse"] = truth[:, :, band].square().mean((1, 2))
        mse_before = (before - target).square().mean((1, 2, 3))
        mse_after = (after - target).square().mean((1, 2, 3))
        result[f"{prefix}_update_mse_gain"] = mse_before - mse_after
        result[f"{prefix}_psnr"] = -10 * (after.clamp(0, 1) - target).square().mean((1, 2, 3)).clamp_min(1e-12).log10()
        # Exact un-clipped MSE identity: gain = (2<r,d>-||d||²)/N.
        result[f"{prefix}_update_energy"] = correction.square().mean((1, 2, 3))
        common = resize(after, common_size)
        error = (common - common_target).square().mean(1, keepdim=True)
        result[f"{prefix}_common_mse"] = error.mean((1, 2, 3))
        if previous is not None:
            pool = lambda x: F.avg_pool2d(x, min(4, *common_size))
            old, new = pool(previous), pool(error)
            result[f"{prefix}_common_worsened_cell_fraction"] = (new > old + 1e-10).float().mean((1, 2, 3))
            # Threshold fixed before looking at results, normalized RGB MSE.
            good = old < (2 / 255) ** 2
            damaged = good & (new > old + (1 / 255) ** 2)
            result[f"{prefix}_common_good_cell_fraction"] = good.float().mean((1, 2, 3))
            result[f"{prefix}_common_damaged_good_fraction"] = damaged.sum((1, 2, 3)) / good.sum((1, 2, 3)).clamp_min(1)
        previous = error
    return result
