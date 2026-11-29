"""Read-only, end-to-end counterfactual audit for single-fre2 Top-2 experts.

Cache the common prefix and four expert responses, but run the actual remaining
decoder for every mixture. Intermediate feature distance is not image quality.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import torch
import torch.nn.functional as F


EXPERT_PAIRS = tuple(combinations(range(4), 2))
PAIR_NAMES = tuple(f"pair_{a}_{b}" for a, b in EXPERT_PAIRS)
TASK_FAMILIES = {
    "denoise_15": "denoise", "denoise_25": "denoise", "denoise_50": "denoise",
    "derain": "derain", "dehaze": "dehaze", "deblur": "deblur", "enhance": "enhance",
}


def top2_pair_weights(logits: torch.Tensor):
    """Same conditional probabilities for all six possible expert sets.

    A 'fixed pair' fixes expert identities, not their within-pair coefficients:
    coefficients remain the checkpoint router probabilities, renormalized over
    that pair. This makes the deployed Top-2 an exact member of the candidates.
    """
    if logits.ndim != 2 or logits.shape[1] != 4 or not torch.isfinite(logits).all():
        raise ValueError("Expected finite [batch, 4] expert logits")
    probabilities = logits.float().softmax(dim=1)
    selected = logits.float().topk(2, dim=1).indices.sort(dim=1).values
    weights = {}
    for name, pair in zip(PAIR_NAMES, EXPERT_PAIRS):
        mask = torch.zeros_like(probabilities)
        mask[:, list(pair)] = 1
        value = probabilities * mask
        weights[name] = value / value.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return weights, selected, probabilities


@torch.inference_mode()
def collect_top2_counterfactuals(model, image: torch.Tensor):
    """Return six restored images, current selection and uniform-four baseline.

    Restricted to the native single-fre2 homogeneous CART Top-2 architecture.
    Does not monkeypatch forwards, alter parameters, use GT, or update BN/dropout.
    """
    if model.training:
        raise ValueError("Audit requires model.eval()")
    fusion = model.fre2.frequency_refine
    if fusion.num_experts != 4 or fusion.top_k != 2:
        raise ValueError("Audit requires exactly four experts and Top-2 selection")
    if any(hasattr(module.frequency_refine, "experts") for module in (model.fre1, model.fre3)):
        raise ValueError("Only single-fre2 expert routing is supported")
    if image.ndim != 4 or image.shape[1] != 3 or any(n % 8 for n in image.shape[-2:]):
        raise ValueError("Expected RGB [batch, 3, height, width], dimensions divisible by 8")

    # Match net.model_cart.AdaIR.forward and ExpertFreModule.forward exactly.
    enc1 = model.encoder_level1(model.patch_embed(image))
    enc2 = model.encoder_level2(model.down1_2(enc1))
    enc3 = model.encoder_level3(model.down2_3(enc2))
    latent = model.latent(model.down3_4(enc3))
    task = model.task_feature(latent)
    model.latest_task_feature = task
    model.latest_task_logits = model.task_classifier(task)
    latent = model.fre1(image, latent, task)
    dec3 = model.decoder_level3(
        model.reduce_chan_level3(torch.cat((model.up4_3(latent), enc3), dim=1))
    )
    fre = model.fre2
    guidance = F.interpolate(image, dec3.shape[-2:], mode="bilinear", align_corners=False)
    high, low = fre.fft(guidance)
    high = fre.channel_cross_l(high, dec3)
    low = fre.channel_cross_h(low, dec3)
    logits = fusion._router_logits(low, high, task)
    weights, selected, probabilities = top2_pair_weights(logits)
    responses = [expert(low, high) for expert in fusion.experts]

    def decode(mixture_weights):
        aggregate = torch.zeros_like(low)
        for index, response in enumerate(responses):
            scale = mixture_weights[:, index].to(response.dtype)[:, None, None, None]
            aggregate.add_(response * scale)
        feature = fre.channel_cross_agg(dec3, aggregate) * fre.para1 + dec3 * fre.para2
        dec2 = model.decoder_level2(
            model.reduce_chan_level2(torch.cat((model.up3_2(feature), enc2), dim=1))
        )
        dec2 = model.fre3(image, dec2, task)
        dec1 = model.decoder_level1(torch.cat((model.up2_1(dec2), enc1), dim=1))
        return model.output(model.refinement(dec1)) + image

    outputs = {name: decode(value) for name, value in weights.items()}
    outputs["uniform4"] = decode(torch.full_like(probabilities, 0.25))
    selected_names = [f"pair_{a}_{b}" for a, b in selected.tolist()]
    outputs["current"] = torch.cat([
        outputs[name][index:index + 1] for index, name in enumerate(selected_names)
    ], dim=0)
    return outputs, selected_names, probabilities


def image_psnr(prediction: torch.Tensor, target: torch.Tensor):
    """Same clamping/MSE definition as the project's held-out validation."""
    mse = (prediction.float().clamp(0, 1) - target.float()).square().mean((1, 2, 3))
    return -10 * mse.clamp_min(1e-12).log10()


def summarize_audit(rows: list[dict]):
    """Task, family and five-family-balanced summaries, all on held-out crops.

    Fixed-pair and oracle choices both use this audit set's GT: diagnostic only.
    Denoise family averages sigma-specific means rather than pooling counts.
    """
    if not rows:
        return []
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["task"]].append(row)
    metrics = ("current", "uniform4", "oracle", *PAIR_NAMES)

    def means(records):
        return {m: sum(float(r[f"psnr_{m}"]) for r in records) / len(records) for m in metrics}

    def combine(groups):
        return {m: sum(group[m] for group in groups) / len(groups) for m in metrics}

    def summary(scope, name, scores, count):
        pair = max(PAIR_NAMES, key=lambda p: scores[p])
        return dict(
            scope=scope, name=name, num_crops=count,
            psnr_current=scores["current"], psnr_uniform4=scores["uniform4"],
            best_fixed_pair=pair, psnr_best_fixed=scores[pair], psnr_oracle=scores["oracle"],
            oracle_minus_current=scores["oracle"] - scores["current"],
            oracle_minus_best_fixed=scores["oracle"] - scores[pair],
            best_fixed_minus_current=scores[pair] - scores["current"],
            uniform4_minus_current=scores["uniform4"] - scores["current"],
            **{f"psnr_{p}": scores[p] for p in PAIR_NAMES},
        )

    result, family_scores, family_counts = [], defaultdict(list), defaultdict(int)
    for task in TASK_FAMILIES:
        if task not in tasks:
            continue
        records, family = tasks[task], TASK_FAMILIES[task]
        scores = means(records)
        result.append(summary("task", task, scores, len(records)))
        family_scores[family].append(scores)
        family_counts[family] += len(records)
    balanced = []
    for family, scores in family_scores.items():
        mean = combine(scores)
        balanced.append(mean)
        result.append(summary("family", family, mean, family_counts[family]))
    result.append(summary("macro", "five_family_average" if len(balanced) == 5 else "available_family_average",
                          combine(balanced), len(rows)))
    return result
