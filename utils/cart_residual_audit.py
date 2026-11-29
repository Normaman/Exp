"""Counterfactual RGB diagnostics for the NEW residual bank, not old experts."""

from collections import defaultdict
from itertools import combinations

import torch

from utils.cart_expert_audit import TASK_FAMILIES


@torch.inference_mode()
def collect_residual_counterfactuals(model, image):
    if model.training:
        raise ValueError("Residual audit requires model.eval()")
    context = model.encode_context(image)
    bank = model.residual_bank
    responses = [bank.scale * expert(context.low, context.high) for expert in bank.experts]
    responses = [torch.zeros_like(context.low), *responses]
    outputs = {"base": model.decode_context(context, responses[0])}
    outputs.update({f"expert_{i}": model.decode_context(context, response)
                    for i, response in enumerate(responses[1:])})
    factored = hasattr(model, "factor_weights")
    if factored:
        weights, ungated, expert_logits, benefit_logits = model.factor_weights(context)
        full_weights = weights
        logits = torch.cat((torch.zeros_like(benefit_logits[:, None]), expert_logits.float()), dim=1)
        benefit = benefit_logits.float().sigmoid()
    else:
        weights = bank.weights(context.low, context.high, context.task)
    if not factored and bank.router is None:
        full_weights = torch.cat((torch.zeros_like(weights[:, :1]), weights), dim=1)
        logits = torch.zeros_like(full_weights, dtype=torch.float32)
    elif not factored:
        full_weights = weights
        logits = bank.logits(context.low, context.high, context.task).float()

    def mix(coefficients):
        delta = torch.zeros_like(context.low)
        for index, response in enumerate(responses):
            delta = delta + response * coefficients[:, index].to(delta.dtype)[:, None, None, None]
        return model.decode_context(context, delta)

    for first, second in combinations(range(len(responses)), 2):
        coefficients = torch.zeros_like(logits)
        if factored and first == 0:
            # V2 has no fifth-class expert logit. Bypass/expert counterfactual
            # uses its separate continuous benefit probability as attenuation.
            coefficients[:, 0] = 1 - benefit
            coefficients[:, second] = benefit
        else:
            coefficients[:, [first, second]] = logits[:, [first, second]].softmax(dim=1)
        outputs[f"pair_{first}_{second}"] = mix(coefficients)
    coefficients = torch.zeros_like(logits)
    coefficients[:, 1:] = 1 / len(bank.experts)
    outputs["uniform"] = mix(coefficients)
    if factored:
        outputs["ungated"] = mix(torch.cat((torch.zeros_like(ungated[:, :1]), ungated), dim=1))
    # Use identical native sparse accumulation order, not a numerically
    # different sum that includes explicit zeros.
    delta = bank.correction(context.low, context.high, weights)
    outputs["current"] = model.decode_context(context, delta)
    return outputs, full_weights


def summarize_residual_audit(rows):
    if not rows:
        return []
    names = [key.removeprefix("psnr_") for key in rows[0]
             if key.startswith("psnr_") and key not in {"psnr_oracle"}]
    fixed = [name for name in names if name not in {"current", "ungated"}]
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["task"]].append(row)

    def average(records):
        return {name: sum(record[f"psnr_{name}"] for record in records) / len(records)
                for name in (*names, "oracle")}

    def combine(values):
        return {key: sum(value[key] for value in values) / len(values) for key in values[0]}

    def pack(scope, name, means, count):
        best = max(fixed, key=means.get)
        return dict(scope=scope, name=name, num_crops=count, best_fixed=best,
                    **{f"psnr_{key}": value for key, value in means.items()},
                    current_minus_base=means["current"] - means["base"],
                    oracle_minus_base=means["oracle"] - means["base"],
                    oracle_minus_current=means["oracle"] - means["current"],
                    oracle_minus_best_fixed=means["oracle"] - means[best])

    result, families, counts = [], defaultdict(list), defaultdict(int)
    for task in TASK_FAMILIES:
        if task in tasks:
            values = average(tasks[task])
            result.append(pack("task", task, values, len(tasks[task])))
            family = TASK_FAMILIES[task]
            families[family].append(values)
            counts[family] += len(tasks[task])
    macro = []
    for family, values in families.items():
        means = combine(values)
        macro.append(means)
        result.append(pack("family", family, means, counts[family]))
    result.append(pack("macro", "five_family_average" if len(macro) == 5 else "available_family_average",
                       combine(macro), len(rows)))
    return result
