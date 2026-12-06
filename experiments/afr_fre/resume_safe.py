"""Prime epoch BEFORE DataLoader prefetch; immutable per-iterator draw seeds.

Separate opt-in entry so original pinned sources and old runtime fingerprints
are not rewritten. Supports explicit migration from existing native/lean saves.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

from experiments.coherent_band_recovery.training import PairedSampler
from utils.evaluation_progress import atomic_json, file_digest
from . import train
from .fast_train import experiment_class


class SnapshotSampler(PairedSampler):
    def __iter__(self):
        epoch = int(self.epoch)
        self.last_iterator_epoch = epoch
        generator = torch.Generator().manual_seed(self.seed + epoch)
        indices = torch.multinomial(self.weights, self.count, replacement=True, generator=generator).tolist()
        for draw, index in enumerate(indices):
            yield index, self.seed + epoch * self.count + draw + 1


class PrimedStudyData(train.StudyData):
    def __init__(self, cfg, start_epoch):
        super().__init__(cfg)
        self.start_epoch = start_epoch

    def setup(self, stage=None):
        super().setup(stage)
        if not hasattr(self, "_sampler_primed"):
            self.sampler = SnapshotSampler(self.trainset.base.sample_ids, self.cfg["samples_per_epoch"], self.cfg["seed"])
            self.sampler.set_epoch(self.start_epoch)
            self._sampler_primed = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runtime", choices=("lean", "grouped"), default="lean")
    parser.add_argument("--resume", action="store_true", required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    results, checkpoints = train.directories(cfg)
    saved = torch.load(checkpoints / "last.ckpt", map_location="cpu", weights_only=False, mmap=True)
    if saved.get("afr_fre_recipe_sha256") != train.identity(cfg):
        raise RuntimeError("Resume recipe mismatch")
    start_epoch = int(saved["epoch"]) + 1
    expected_steps = start_epoch * cfg["samples_per_epoch"] // (cfg["batch_size"] * cfg["accumulate"])
    if int(saved["global_step"]) != expected_steps:
        raise RuntimeError("Only complete-epoch resume is supported")
    metadata = dict(version=1, source_sha256=file_digest(__file__), sampling="primed-before-prefetch; snapshot epoch/seeds")
    recorded = saved.get("afr_fre_resume_runtime")
    if recorded is not None and recorded != metadata:
        raise RuntimeError("Resume sampler implementation changed")
    del saved
    base = experiment_class(args.runtime)

    class SafeExperiment(base):
        def on_save_checkpoint(self, checkpoint):
            super().on_save_checkpoint(checkpoint)
            checkpoint["afr_fre_resume_runtime"] = metadata

        def on_train_start(self):
            sampler = self.trainer.datamodule.sampler
            if hasattr(sampler, "last_iterator_epoch") and sampler.last_iterator_epoch != start_epoch:
                raise RuntimeError("Prefetched the wrong epoch")
            record = dict(runtime=metadata, epoch=int(self.current_epoch), global_step=int(self.global_step),
                expected_epoch=start_epoch, expected_global_step=expected_steps,
                migration="existing checkpoint" if recorded is None else "same safe runtime")
            if record["epoch"] != start_epoch or record["global_step"] != expected_steps:
                raise RuntimeError("Trainer did not restore epoch/optimizer counters")
            path = results / "resume_sampler_transitions.json"
            history = json.loads(path.read_text()) if path.exists() else []
            atomic_json(path, history + [record])
            print("VERIFIED SAMPLER RESUME: " + json.dumps(record), flush=True)

    train.StudyExperiment = SafeExperiment
    train.StudyData = lambda cfg: PrimedStudyData(cfg, start_epoch)
    sys.argv = [sys.argv[0], "--config", str(args.config), "--resume"]
    train.main()


if __name__ == "__main__":
    main()
