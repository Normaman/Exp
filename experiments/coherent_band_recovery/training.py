"""Training utilities isolated from all historical experiment entry points."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .model import AdaIR
from .local_audit import load_source
from experiments.local_band_transfer_v2.cached_validation import content_identity
from utils.dataset_utils import task_sampling_probabilities

ARMS = ("v2", "polyphase", "haar")


def identity(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def build_arm(source, arm, row_chunk=8):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "v2":
        import copy
        return copy.deepcopy(source)
    return AdaIR(source, basis=arm, row_chunk=row_chunk)


def optimizer_groups(net, base_lr, new_lr):
    """Unfreeze active paths; never optimize fixed cutoff or unused legacy heads."""
    groups = {"pretrained": [], "new_spatial": []}
    frozen = []
    for name, parameter in net.named_parameters():
        parts = name.split(".")
        is_fre = any(part in ("fre1", "fre2", "fre3") for part in parts)
        inactive = is_fre and any(part in ("band_cutoff", "rate_conv", "score_gen", "conv") for part in parts)
        parameter.requires_grad_(not inactive)
        if inactive:
            frozen.append(name)
        else:
            groups["new_spatial" if ".spatial." in name else "pretrained"].append(parameter)
    result = [dict(name=name, params=values, lr=new_lr if name=="new_spatial" else base_lr)
              for name,values in groups.items() if values]
    allocated = [id(p) for group in result for p in group["params"]]
    if len(allocated)!=len(set(allocated)) or set(allocated)!={id(p) for p in net.parameters() if p.requires_grad}:
        raise RuntimeError("Optimizer coverage error")
    report = dict(groups={g["name"]:dict(parameters=sum(p.numel() for p in g["params"]), lr=g["lr"]) for g in result},
                  frozen_names=frozen, frozen_parameters=sum(p.numel() for p in net.parameters() if not p.requires_grad))
    return result, report


@contextmanager
def sample_rng(seed):
    """CPU augmentation/noise RNG independent of arm, workers and resume order."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            random.seed(seed); np.random.seed(seed % 2**32)
            yield
    finally:
        random.setstate(python_state); np.random.set_state(numpy_state)


class PairedSamples(Dataset):
    def __init__(self, base, training):
        self.base, self.training = base, training

    def __len__(self):
        return len(self.base.sample_ids)

    def __getitem__(self, key):
        if self.training:
            index, seed = key
            with sample_rng(seed):
                return self.base[index]
        meta, image, clean = self.base[key]
        return [*meta, content_identity(image,clean)], image, clean


class PairedSampler(Sampler):
    """Epoch-addressable draws and augmentation seeds; same across all arms."""
    def __init__(self, samples, count, seed):
        counts = Counter(s["de_type"] for s in samples)
        probabilities = task_sampling_probabilities(counts,"uniform_restoration")
        self.weights = torch.tensor([probabilities[s["de_type"]]/counts[s["de_type"]] for s in samples],dtype=torch.double)
        self.count, self.seed, self.epoch = count, seed, 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.count

    def __iter__(self):
        generator=torch.Generator().manual_seed(self.seed+self.epoch)
        indices=torch.multinomial(self.weights,self.count,replacement=True,generator=generator).tolist()
        for draw,index in enumerate(indices):
            yield index, self.seed+self.epoch*self.count+draw+1


def datasets(cfg):
    from train_experiment import build_parser
    from utils.dataset_utils import AdaIRTrainDataset
    opts=build_parser().parse_args([])
    opts.seed=cfg["seed"]; opts.patch_size=cfg["patch_size"]
    opts.validation_fraction=.1
    opts.samples_per_epoch=cfg["samples_per_epoch"]
    opts.sampling_strategy="uniform_restoration"
    opts.de_type=["denoise_25","derain","dehaze","deblur","enhance"]
    opts.data_file_dir=cfg["lists_root"].rstrip("/")+"/"
    for field,folder in (("denoise","Denoise"),("derain","Derain"),("dehaze","Dehaze"),("gopro","Deblur"),("enhance","Enhance")):
        setattr(opts,field+"_dir",str(Path(cfg["train_root"])/folder)+"/")
    results=[]
    for split in ("train","validation"):
        opts.dataset_split=split
        # Dataset retains args: each split needs its own namespace.
        import copy
        base=AdaIRTrainDataset(copy.deepcopy(opts))
        if {s["de_type"] for s in base.sample_ids}!={1,3,4,5,6}:
            raise RuntimeError("Expected exactly sigma25 + four other restoration tasks")
        results.append(PairedSamples(base,split=="train"))
    return tuple(results)


def load_arm(cfg):
    source, meta=load_source(Path(cfg["init_ckpt"]))
    torch.manual_seed(cfg["seed"])
    return build_arm(source,cfg["arm"],cfg["row_chunk"]), source, meta
