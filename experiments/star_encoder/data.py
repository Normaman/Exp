import copy
import hashlib
from collections import defaultdict
from pathlib import Path
from experiments.multiscale_tksa.data import FiveTaskDataset, TASKS, TASK_IDS
from utils.dataset_utils import validation_group_key

FULL_LIMITS = {1: 100, 3: 20, 4: 32, 5: 8, 6: 48}


def dataset_args(cfg, split, patch=192):
    from train_experiment import build_parser
    args = build_parser().parse_args([])
    args.de_type = list(TASKS)
    args.seed = cfg['seed']
    args.dataset_split = split
    args.validation_fraction = .1
    args.patch_size = patch
    args.samples_per_epoch = 3072
    args.five_task_profile = 'uniform_five'
    args.sampling_strategy = 'uniform_restoration'
    args.initial_sampler_epoch = cfg['source_epoch']
    return args


class FullValidationDataset(FiveTaskDataset):
    def _center_crop_pair(self, a, b):
        h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
        return a[:h, :w], b[:h, :w]

    def _deterministic_noise(self, clean, de_id, key):
        from evaluate_experiment import deterministic_noise
        return deterministic_noise(clean, (15, 25, 50)[de_id], Path(key).name, 0)


def select_indices(dataset, limits, prefix):
    """Spread fixed samples over scene groups before taking repeated scenes."""
    selected = []
    for task in TASK_IDS:
        groups = defaultdict(list)
        for i, record in enumerate(dataset.sample_ids):
            if record['de_type'] == task:
                groups[validation_group_key(record)].append(i)
        ranked = sorted(groups, key=lambda k: hashlib.sha256(f'{prefix}:{task}:{k}'.encode()).digest())
        for key in ranked:
            groups[key].sort(key=lambda i: hashlib.sha256(str(dataset.sample_ids[i]['clean_id']).encode()).digest())
        count = min(limits[task], sum(map(len, groups.values())))
        for j in range(max(map(len, groups.values()), default=0)):
            for key in ranked:
                if j < len(groups[key]) and count:
                    selected.append(groups[key][j])
                    count -= 1
    return selected
