"""Epoch-addressable weighted sampling and per-draw deterministic augmentation.

Training keys carry (sample index, draw position, epoch). Repeated draws still
get different crops/noise, but reconstructing an epoch after resume produces
the same draws AND augmentations. No shared dataset code is modified.
Validation uses the existing deterministic center crop/noise unchanged.
"""

import hashlib
import random

import numpy as np
import torch
from torch.utils.data import Sampler

from utils.dataset_utils import AdaIRTrainDataset as BaseDataset


class EpochWeightedSampler(Sampler):
    def __init__(self, weights, num_samples, seed):
        self.weights = torch.as_tensor(weights, dtype=torch.double).clone()
        self.num_samples, self.seed, self.epoch = int(num_samples), int(seed), 0
        if self.num_samples < 1 or self.weights.ndim != 1 or not len(self.weights):
            raise ValueError("Invalid epoch sampler")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        epoch = self.epoch
        generator = torch.Generator().manual_seed((self.seed + 1000003 * epoch) % (2**63 - 1))
        indices = torch.multinomial(self.weights, self.num_samples, replacement=True, generator=generator)
        return iter((int(index), position, epoch) for position, index in enumerate(indices.tolist()))

    def __len__(self):
        return self.num_samples


class EpochDataset(BaseDataset):
    def __init__(self, args):
        super().__init__(args)
        if self.is_training:
            previous = self._sampler
            records = sorted(zip(self.sample_ids, previous.weights.tolist()),
                             key=lambda pair: (pair[0]["de_type"], str(pair[0]["clean_id"])))
            self.sample_ids = [sample for sample, _ in records]
            self._sampler = EpochWeightedSampler([weight for _, weight in records],
                                                 previous.num_samples, args.seed)
            # Lightning may create/prefetch its iterator before the first
            # on_train_epoch_start hook. Seed the resumed epoch BEFORE that.
            self._sampler.set_epoch(getattr(args, "initial_sampler_epoch", 0))

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            return super().__getitem__(key)
        index, position, epoch = key
        digest = hashlib.sha256(f"{self.args.seed}:{epoch}:{position}:{index}".encode()).digest()
        seed = int.from_bytes(digest[:8], "little") % (2**63 - 1)
        python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
        try:
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.random.default_generator.manual_seed(seed)
            return super().__getitem__(index)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
