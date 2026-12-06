"""Independent all-task reconstruction losses and sampled gradient-budget calibration."""
import math

import torch
from torch.nn import functional as F


def reconstruction_terms(prediction,target,auxiliary,weights):
    if set(weights) != {"background","residual","closure"} or not auxiliary:
        raise ValueError("Three auxiliary weights and nonempty stage outputs required")
    if not all(math.isfinite(v) and v >= 0 for v in weights.values()):
        raise ValueError("Finite nonnegative auxiliary weights required")
    with torch.autocast(device_type=prediction.device.type,enabled=False):
        terms = dict(main=(prediction.float()-target.float()).abs().mean())
        grouped = {key:[] for key in weights}
        for stage in auxiliary.values():
            background,residual,observed = (stage[k].float() for k in ("background","residual","observation"))
            clean = F.interpolate(target.float(),size=background.shape[-2:],mode="bilinear",align_corners=False)
            if background.shape != residual.shape or background.shape != observed.shape or background.shape != clean.shape:
                raise ValueError("Mismatched reconstruction outputs")
            grouped["background"].append((background-clean).abs().mean())
            grouped["residual"].append((residual-(observed-clean)).abs().mean())
            grouped["closure"].append((background+residual-observed).abs().mean())
        terms.update({key:torch.stack(values).mean() for key,values in grouped.items()})
        terms["auxiliary"] = sum(weights[key]*terms[key] for key in weights)
    if not all(torch.isfinite(value).all() for value in terms.values()):
        raise RuntimeError("Nonfinite reconstruction loss")
    return terms


class GradientBudget:
    """Occasionally cap auxiliary/main gradient ratio on named probe tensors.

    Sampling is NOT an every-step, every-layer guarantee; scale is held between
    probes. No LR changes, no loss inflation, no early stopping. Probe tensors
    include B/D readouts (cold-start signal) and B/R stems (shared candidates)
    at ALL three scales. autograd.grad does not accumulate parameter .grad.
    """
    def __init__(self,ratio=.2,interval=25):
        if not math.isfinite(ratio) or ratio <= 0 or interval < 1:
            raise ValueError("Positive finite gradient ratio and probe interval required")
        self.ratio,self.interval = ratio,interval
        self.scale,self.last_step = 1.,-1

    def state(self):
        return dict(scale=self.scale,last_step=self.last_step,ratio=self.ratio,interval=self.interval)

    def load(self,state):
        if (state.get("ratio") != self.ratio or state.get("interval") != self.interval or
                not math.isfinite(state.get("scale",float("nan"))) or not 0 <= state["scale"] <= 1 or
                not isinstance(state.get("last_step"),int) or state["last_step"] < -1):
            raise RuntimeError("Invalid auxiliary gradient-budget resume state")
        self.scale,self.last_step = state["scale"],state["last_step"]

    def calibrate(self,main,auxiliary,parameters,step):
        if self.last_step >= 0 and (step == self.last_step or step % self.interval):
            return None
        params = list(parameters)
        if not params:
            raise ValueError("Nonempty gradient probe required")
        gradients = [torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True) for loss in (main,auxiliary)]
        flat = [[torch.zeros_like(p).float() if g is None else g.detach().float()
                 for p,g in zip(params,values)] for values in gradients]
        norms = [sum(g.square().sum() for g in values).sqrt() for values in flat]
        main_norm,aux_norm = (float(x) for x in norms)
        if not all(math.isfinite(x) for x in (main_norm,aux_norm)):
            raise RuntimeError("Nonfinite auxiliary gradient probe")
        self.scale = min(1.,self.ratio*main_norm/aux_norm) if aux_norm > 1e-12 else 1.
        self.last_step = int(step)
        cosine = float(sum(a.mul(b).sum() for a,b in zip(*flat))/(norms[0]*norms[1]).clamp_min(1e-12))
        return dict(global_step=int(step),main_probe_norm=main_norm,aux_probe_norm=aux_norm,
            scale=self.scale,cosine=cosine,budget_ratio=self.ratio,
            scaled_probe_ratio=self.scale*aux_norm/max(main_norm,1e-12))
