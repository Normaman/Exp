"""Temporary teacher scaffolding, never registered in the student state dict."""
from contextlib import AbstractContextManager
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Progress:
    mix: float
    feature_weight: float
    phase: str


def progress(cfg, update):
    """Optimizer-update schedule, independent of batch accumulation and resume."""
    if update < 0:
        raise ValueError('Nonnegative optimizer update required')
    total = cfg['transition_epochs'] * cfg['updates_per_epoch']
    if total == 0 or update >= total:
        return Progress(1., 0., 'pure_new')
    fraction = min(update / max(total - 1, 1), 1.)
    return Progress(cfg['mix_start'] + (1. - cfg['mix_start']) * fraction,
                    cfg['feature_weight'] * (1. - fraction), 'transition')


class Takeover(AbstractContextManager):
    """Evaluate OLD and NEW on the SAME actual student input at each scale.

    Old parameters are frozen, but the old computation is NOT detached from
    the input of the mixed path. Detaching it would attenuate backbone
    gradients at small mix. Only the feature-matching TARGET is detached.
    Hooks and teacher are temporary Python references, not student modules.
    """
    def __init__(self, student, teacher, mix, collect_feature=True):
        if not math.isfinite(mix) or not 0 <= mix <= 1:
            raise ValueError('Finite mix in [0,1] required')
        if any(p.requires_grad for p in teacher.parameters()):
            raise ValueError('Teacher parameters must be frozen')
        self.student, self.teacher = student, teacher
        self.mix, self.collect_feature = float(mix), collect_feature
        self.handles, self.features, self.calls = [], [], []

    def __enter__(self):
        if getattr(self.student, '_takeover_active', False):
            raise RuntimeError('Nested takeover contexts are forbidden')
        self.student._takeover_active = True
        try:
            for level in (1, 2, 3):
                self.handles.append(getattr(self.student, f'fre{level}').register_forward_hook(self._hook(level)))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _hook(self, level):
        def hook(module, inputs, new):
            self.calls.append(level)
            if self.mix == 1. and not self.collect_feature:
                return new  # Exact native path; no teacher computation.
            old = getattr(self.teacher, f'fre{level}')(*inputs)
            if old.shape != new.shape:
                raise RuntimeError('Teacher/student Fre interface mismatch')
            if self.collect_feature:
                target = old.detach().float()
                self.features.append((new.float() - target).abs().mean() /
                                     target.abs().mean().clamp_min(.01))
            if self.mix == 1.:
                return new
            if self.mix == 0.:
                return old
            return (1. - self.mix) * old + self.mix * new
        return hook

    def feature_loss(self):
        if self.calls != [1, 2, 3] or len(self.features) != 3:
            raise RuntimeError('Expected one full student chain and three feature targets')
        return torch.stack(self.features).mean()

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.student._takeover_active = False
        return False
