import os
import random
import hashlib
from collections import Counter
from pathlib import Path
from PIL import Image
import numpy as np

from torch.utils.data import Dataset
from torch.utils.data import WeightedRandomSampler
from torchvision.transforms import ToPILImage, Compose, RandomCrop, ToTensor
import torch

from utils.image_utils import random_augmentation, crop_img
from utils.degradation_utils import Degradation


TASK_NAMES = {
    0: "denoise_15",
    1: "denoise_25",
    2: "denoise_50",
    3: "derain",
    4: "dehaze",
    5: "deblur",
    6: "enhance",
}


def validation_group_key(sample):
    """Return a scene-level key so related pairs never cross train/validation."""
    task = sample["de_type"]
    path = Path(sample["clean_id"])
    stem = path.stem
    if task == 3:
        # Rain datasets may contain several rainy realizations of one clean ID.
        stem = stem.split("rain-")[-1]
    elif task == 4:
        # All synthetic haze strengths sharing one clear image stay together.
        stem = stem.split("_")[0]
    elif task == 5:
        # Keep frames from a GoPro sequence in the same split.
        stem = stem.rsplit("_", 1)[0]
    return stem


def split_sample_ids(samples, validation_fraction, seed, split):
    """Deterministically split samples by task and scene group."""
    if split not in {"train", "validation", "all"}:
        raise ValueError("dataset_split must be train, validation or all")
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    if split == "all" or validation_fraction == 0:
        return list(samples)

    validation_groups = set()
    tasks = sorted({sample["de_type"] for sample in samples})
    for task in tasks:
        groups = sorted(
            {validation_group_key(sample) for sample in samples if sample["de_type"] == task}
        )
        if not groups:
            continue
        count = max(1, round(len(groups) * validation_fraction))
        if len(groups) > 1:
            count = min(count, len(groups) - 1)
        ranked = sorted(
            groups,
            key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).digest(),
        )
        validation_groups.update((task, key) for key in ranked[:count])

    selected = []
    for sample in samples:
        is_validation = (
            sample["de_type"], validation_group_key(sample)
        ) in validation_groups
        if (split == "validation") == is_validation:
            selected.append(sample)
    return selected

# Effective task masses used by the original AdaIR input pipeline. The
# reference counts come from the complete training set and the repeat factors
# come from dataset_utils_original.py. Keeping these masses fixed prevents an
# unevenly reduced dataset from silently changing the multi-task objective.
ORIGINAL_REFERENCE_COUNTS = {
    0: 5144,
    1: 5144,
    2: 5144,
    3: 200,
    4: 16396,
    5: 2103,
    6: 485,
}
ORIGINAL_REPEAT_FACTORS = {
    0: 3,
    1: 3,
    2: 3,
    3: 120,
    4: 1,
    5: 5,
    6: 20,
}


def task_sampling_probabilities(counts, strategy="original_profile"):
    """Return normalized task probabilities for the active degradation IDs."""
    active = {task: count for task, count in counts.items() if count > 0}
    if not active:
        raise ValueError("training dataset contains no active tasks")

    if strategy == "original_profile":
        masses = {
            task: ORIGINAL_REFERENCE_COUNTS[task] * ORIGINAL_REPEAT_FACTORS[task]
            for task in active
        }
    elif strategy == "sqrt_balanced":
        masses = {task: count ** 0.5 for task, count in active.items()}
    elif strategy == "uniform_task":
        masses = {task: 1.0 for task in active}
    elif strategy == "uniform_restoration":
        denoise_tasks = [task for task in (0, 1, 2) if task in active]
        families = []
        if denoise_tasks:
            families.append(denoise_tasks)
        families.extend([[task] for task in (3, 4, 5, 6) if task in active])
        family_mass = 1.0 / len(families)
        masses = {
            task: family_mass / len(family)
            for family in families
            for task in family
        }
    elif strategy == "rain_focused":
        # A short fine-tuning profile that raises deraining from the original
        # 22.4% mass to 40%, while retaining the relative AdaIR proportions of
        # every other active task to limit catastrophic forgetting.
        if 3 not in active or len(active) == 1:
            masses = {
                task: ORIGINAL_REFERENCE_COUNTS[task] * ORIGINAL_REPEAT_FACTORS[task]
                for task in active
            }
        else:
            non_rain = {
                task: ORIGINAL_REFERENCE_COUNTS[task] * ORIGINAL_REPEAT_FACTORS[task]
                for task in active
                if task != 3
            }
            non_rain_total = float(sum(non_rain.values()))
            masses = {
                task: 0.6 * mass / non_rain_total
                for task, mass in non_rain.items()
            }
            masses[3] = 0.4
    elif strategy == "weak_restoration":
        # Equal family mass for the three weak CRUR experts. Other active
        # tasks deliberately receive zero probability in focused training.
        weak_families = []
        denoise_tasks = [task for task in (0, 1, 2) if task in active]
        if denoise_tasks:
            weak_families.append(denoise_tasks)
        weak_families.extend([[task] for task in (3, 5) if task in active])
        if not weak_families:
            raise ValueError(
                "weak_restoration requires denoise, derain or deblur samples"
            )
        family_mass = 1.0 / len(weak_families)
        masses = {task: 0.0 for task in active}
        for family in weak_families:
            for task in family:
                masses[task] = family_mass / len(family)
    else:
        raise ValueError(f"unknown sampling strategy: {strategy}")

    total = float(sum(masses.values()))
    return {task: mass / total for task, mass in masses.items()}


class AdaIRTrainDataset(Dataset):
    def __init__(self, args):
        super(AdaIRTrainDataset, self).__init__()
        self.args = args
        self.rs_ids = []
        self.hazy_ids = []
        self.D = Degradation(args)
        self.de_temp = 0
        self.de_type = list(self.args.de_type)
        self.dataset_split = getattr(args, "dataset_split", "train")
        self.is_training = self.dataset_split == "train"
        print(self.de_type)

        self.de_dict = {'denoise_15': 0, 'denoise_25': 1, 'denoise_50': 2, 'derain': 3, 'dehaze': 4, 'deblur' : 5, 'enhance' : 6}

        self._init_ids()
        self._merge_ids()

        self.crop_transform = Compose([
            ToPILImage(),
            RandomCrop(args.patch_size),
        ])

        self.toTensor = ToTensor()

    def _init_ids(self):
        if 'denoise_15' in self.de_type or 'denoise_25' in self.de_type or 'denoise_50' in self.de_type:
            self._init_clean_ids()
        if 'derain' in self.de_type:
            self._init_rs_ids()
        if 'dehaze' in self.de_type:
            self._init_hazy_ids()
        if 'deblur' in self.de_type:
            self._init_deblur_ids()
        if 'enhance' in self.de_type:
            self._init_enhance_ids()

        random.shuffle(self.de_type)

    def _init_clean_ids(self):
        ref_file = self.args.data_file_dir + "noisy/denoise.txt"
        temp_ids = []
        temp_ids+= [id_.strip() for id_ in open(ref_file)]
        clean_ids = []
        name_list = os.listdir(self.args.denoise_dir)
        clean_ids += [self.args.denoise_dir + id_ for id_ in name_list if id_.strip() in temp_ids]

        if 'denoise_15' in self.de_type:
            self.s15_ids = [{"clean_id": x,"de_type":0} for x in clean_ids]
        if 'denoise_25' in self.de_type:
            self.s25_ids = [{"clean_id": x,"de_type":1} for x in clean_ids]
        if 'denoise_50' in self.de_type:
            self.s50_ids = [{"clean_id": x,"de_type":2} for x in clean_ids]

        self.num_clean = len(clean_ids)
        print("Total Denoise Ids : {}".format(self.num_clean))

    def _init_hazy_ids(self):
        temp_ids = []
        hazy = self.args.data_file_dir + "hazy/hazy_outside.txt"
        temp_ids+= [self.args.dehaze_dir + id_.strip() for id_ in open(hazy)]
        self.hazy_ids = [{"clean_id" : x,"de_type":4} for x in temp_ids]

        self.hazy_counter = 0

        self.num_hazy = len(self.hazy_ids)
        print("Total Hazy Ids : {}".format(self.num_hazy))

    def _init_deblur_ids(self):
        temp_ids = []

        image_list = os.listdir(os.path.join(self.args.gopro_dir, 'blur/'))
        temp_ids = image_list
        self.deblur_ids = [{"clean_id" : x,"de_type":5} for x in temp_ids]
        self.deblur_counter = 0
        self.num_deblur = len(self.deblur_ids)
        print('Total Blur Ids : {}'.format(self.num_deblur))

    def _init_enhance_ids(self):
        temp_ids = []
        image_list = os.listdir(os.path.join(self.args.enhance_dir, 'low/'))
        temp_ids = image_list
        self.enhance_ids= [{"clean_id" : x,"de_type":6} for x in temp_ids]
        self.num_enhance = len(self.enhance_ids)
        print('Total enhance Ids : {}'.format(self.num_enhance))

    def _init_rs_ids(self):
        temp_ids = []
        rs = self.args.data_file_dir + "rainy/rainTrain.txt"
        temp_ids+= [self.args.derain_dir + id_.strip() for id_ in open(rs)]
        self.rs_ids = [{"clean_id":x,"de_type":3} for x in temp_ids]

        self.rl_counter = 0
        self.num_rl = len(self.rs_ids)
        print("Total Rainy Ids : {}".format(self.num_rl))

    def _crop_patch(self, img_1, img_2, candidates=1):
        H = img_1.shape[0]
        W = img_1.shape[1]
        if int(candidates) <= 1:
            ind_H = random.randint(0, H - self.args.patch_size)
            ind_W = random.randint(0, W - self.args.patch_size)
            return (
                img_1[
                    ind_H:ind_H + self.args.patch_size,
                    ind_W:ind_W + self.args.patch_size,
                ],
                img_2[
                    ind_H:ind_H + self.args.patch_size,
                    ind_W:ind_W + self.args.patch_size,
                ],
            )
        best = None
        for _ in range(int(candidates)):
            ind_H = random.randint(0, H - self.args.patch_size)
            ind_W = random.randint(0, W - self.args.patch_size)
            patch_1 = img_1[
                ind_H:ind_H + self.args.patch_size,
                ind_W:ind_W + self.args.patch_size,
            ]
            patch_2 = img_2[
                ind_H:ind_H + self.args.patch_size,
                ind_W:ind_W + self.args.patch_size,
            ]
            difference = np.abs(
                patch_1.astype(np.float32) - patch_2.astype(np.float32)
            )
            threshold = getattr(self.args, "rain_mask_threshold", 5.0 / 255.0)
            changed_fraction = (
                difference.max(axis=2) > float(threshold) * 255.0
            ).mean()
            # Prioritize rain coverage, then residual strength for ties.
            score = (float(changed_fraction), float(difference.mean()))
            if best is None or score > best[0]:
                best = score, patch_1, patch_2
        return best[1], best[2]

    def _get_gt_name(self, rainy_name):
        gt_name = rainy_name.split("rainy")[0] + 'gt/norain-' + rainy_name.split('rain-')[-1]
        return gt_name


    def _get_deblur_name(self, deblur_name):
        gt_name = deblur_name.replace("blur", "sharp")
        return gt_name
    

    def _get_enhance_name(self, enhance_name):
        gt_name = enhance_name.replace("low", "gt")
        return gt_name


    def _get_nonhazy_name(self, hazy_name):
        dir_name = hazy_name.split("synthetic")[0] + 'original/'
        name = hazy_name.split('/')[-1].split('_')[0]
        suffix = '.' + hazy_name.split('.')[-1]
        nonhazy_name = dir_name + name + suffix
        return nonhazy_name

    def _merge_ids(self):
        self.sample_ids = []
        self._task_ids = {}  # task -> list of sample indices
        if "denoise_15" in self.de_type:
            self.sample_ids += self.s15_ids
        if "denoise_25" in self.de_type:
            self.sample_ids += self.s25_ids
        if "denoise_50" in self.de_type:
            self.sample_ids += self.s50_ids
        if "derain" in self.de_type:
            self._task_ids[3] = len(self.sample_ids)
            self.sample_ids += self.rs_ids
            self._task_ids[3] = list(range(self._task_ids[3], len(self.sample_ids)))
        if "dehaze" in self.de_type:
            self._task_ids[4] = len(self.sample_ids)
            self.sample_ids += self.hazy_ids
            self._task_ids[4] = list(range(self._task_ids[4], len(self.sample_ids)))
        if "deblur" in self.de_type:
            self._task_ids[5] = len(self.sample_ids)
            self.sample_ids += self.deblur_ids
            self._task_ids[5] = list(range(self._task_ids[5], len(self.sample_ids)))
        if "enhance" in self.de_type:
            self._task_ids[6] = len(self.sample_ids)
            self.sample_ids += self.enhance_ids
            self._task_ids[6] = list(range(self._task_ids[6], len(self.sample_ids)))

        validation_fraction = getattr(self.args, "validation_fraction", 0.0)
        self.sample_ids = split_sample_ids(
            self.sample_ids,
            validation_fraction,
            getattr(self.args, "seed", 0),
            self.dataset_split,
        )
        if not self.sample_ids:
            raise ValueError(f"{self.dataset_split} split contains no samples")

        if not self.is_training:
            counts = Counter(sample["de_type"] for sample in self.sample_ids)
            summary = ", ".join(
                f"{TASK_NAMES[task]}={count}" for task, count in sorted(counts.items())
            )
            print(
                f"Validation split: {len(self.sample_ids)} samples ({summary})"
            )
            return

        # Draw a fixed-size epoch while preserving the selected task profile.
        # A task probability is divided equally among that task's unique pairs.
        counts = Counter(s['de_type'] for s in self.sample_ids)
        sampling_strategy = getattr(self.args, "sampling_strategy", "original_profile")
        task_probabilities = task_sampling_probabilities(counts, sampling_strategy)
        weight_per_sample = [
            task_probabilities[s['de_type']] / counts[s['de_type']]
            for s in self.sample_ids
        ]
        max_count = max(counts.values())
        default_epoch_size = int(max_count * len(counts) * 0.375)
        configured_epoch_size = getattr(self.args, "samples_per_epoch", 0)
        epoch_size = configured_epoch_size or default_epoch_size
        if epoch_size <= 0:
            raise ValueError("samples_per_epoch must be a positive integer")
        # Keep sampling independent from model initialization so architecture
        # ablations see the same examples in the same order for a fixed seed.
        sampler_generator = torch.Generator()
        sampler_generator.manual_seed(getattr(self.args, "seed", 0))
        self._sampler = WeightedRandomSampler(
            weight_per_sample,
            num_samples=epoch_size,
            replacement=True,
            generator=sampler_generator,
        )

        expected = ", ".join(
            "{}={:.1f}% (~{:.0f})".format(
                TASK_NAMES[task], probability * 100, probability * epoch_size
            )
            for task, probability in sorted(task_probabilities.items())
        )
        print("{} unique samples — {} epoch = {} samples".format(
            sum(counts.values()), sampling_strategy, epoch_size))
        print("Expected task mix: {}".format(expected))

    @property
    def sampler(self):
        return getattr(self, "_sampler", None)

    def _center_crop_pair(self, image_1, image_2):
        patch = self.args.patch_size
        height = min(image_1.shape[0], image_2.shape[0])
        width = min(image_1.shape[1], image_2.shape[1])
        if height < patch or width < patch:
            raise ValueError(
                f"validation image {height}x{width} is smaller than patch {patch}"
            )
        top = (height - patch) // 2
        left = (width - patch) // 2
        return (
            image_1[top : top + patch, left : left + patch],
            image_2[top : top + patch, left : left + patch],
        )

    def _deterministic_noise(self, clean_patch, de_id, key):
        sigma = (15, 25, 50)[de_id]
        digest = hashlib.sha256(
            f"{getattr(self.args, 'seed', 0)}:{de_id}:{key}".encode()
        ).digest()
        generator = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        noisy = clean_patch.astype(np.float32) + generator.standard_normal(
            clean_patch.shape
        ) * sigma
        return np.clip(noisy, 0, 255).astype(np.uint8)

    def __getitem__(self, idx):
        sample = self.sample_ids[idx]
        de_id = sample["de_type"]
        if de_id < 3:
            if de_id == 0:
                clean_id = sample["clean_id"]
            elif de_id == 1:
                clean_id = sample["clean_id"]
            elif de_id == 2:
                clean_id = sample["clean_id"]

            clean_img = crop_img(np.array(Image.open(clean_id).convert('RGB')), base=16)
            clean_name = clean_id.split("/")[-1].split('.')[0]
            if self.is_training:
                clean_patch = np.array(self.crop_transform(clean_img))
                clean_patch = random_augmentation(clean_patch)[0]
                degrad_patch = self.D.single_degrade(clean_patch, de_id)
            else:
                clean_patch, _ = self._center_crop_pair(clean_img, clean_img)
                degrad_patch = self._deterministic_noise(
                    clean_patch, de_id, clean_id
                )
        else:
            if de_id == 3:
                # Rain Streak Removal
                degrad_img = crop_img(np.array(Image.open(sample["clean_id"]).convert('RGB')), base=16)
                clean_name = self._get_gt_name(sample["clean_id"])
                clean_img = crop_img(np.array(Image.open(clean_name).convert('RGB')), base=16)
            elif de_id == 4:
                # Dehazing with SOTS outdoor training set
                degrad_img = crop_img(np.array(Image.open(sample["clean_id"]).convert('RGB')), base=16)
                clean_name = self._get_nonhazy_name(sample["clean_id"])
                clean_img = crop_img(np.array(Image.open(clean_name).convert('RGB')), base=16)
            elif de_id == 5:
                # Deblur with Gopro set
                degrad_img = crop_img(np.array(Image.open(os.path.join(self.args.gopro_dir, 'blur/', sample["clean_id"])).convert('RGB')), base=16)
                clean_img = crop_img(np.array(Image.open(os.path.join(self.args.gopro_dir, 'sharp/', sample["clean_id"])).convert('RGB')), base=16)
                clean_name = self._get_deblur_name(sample["clean_id"])
            elif de_id == 6:
                # Enhancement with LOL training set
                degrad_img = crop_img(np.array(Image.open(os.path.join(self.args.enhance_dir, 'low/', sample["clean_id"])).convert('RGB')), base=16)
                clean_img = crop_img(np.array(Image.open(os.path.join(self.args.enhance_dir, 'gt/', sample["clean_id"])).convert('RGB')), base=16)
                clean_name = self._get_enhance_name(sample["clean_id"])

            if self.is_training:
                crop_candidates = (
                    getattr(self.args, "rain_crop_candidates", 1) if de_id == 3 else 1
                )
                degrad_patch, clean_patch = random_augmentation(
                    *self._crop_patch(degrad_img, clean_img, crop_candidates)
                )
            else:
                degrad_patch, clean_patch = self._center_crop_pair(
                    degrad_img, clean_img
                )

        clean_patch = self.toTensor(clean_patch)
        degrad_patch = self.toTensor(degrad_patch)


        return [clean_name, de_id], degrad_patch, clean_patch

    def __len__(self):
        return self._sampler.num_samples if hasattr(self, '_sampler') else len(self.sample_ids)


class DenoiseTestDataset(Dataset):
    def __init__(self, args):
        super(DenoiseTestDataset, self).__init__()
        self.args = args
        self.clean_ids = []
        self.sigma = 15

        self._init_clean_ids()

        self.toTensor = ToTensor()

    def _init_clean_ids(self):
        name_list = os.listdir(self.args.denoise_path)
        self.clean_ids += [self.args.denoise_path + id_ for id_ in name_list]

        self.num_clean = len(self.clean_ids)

    def _add_gaussian_noise(self, clean_patch):
        noise = np.random.randn(*clean_patch.shape)
        noisy_patch = np.clip(clean_patch + noise * self.sigma, 0, 255).astype(np.uint8)
        return noisy_patch, clean_patch

    def set_sigma(self, sigma):
        self.sigma = sigma

    def __getitem__(self, clean_id):
        clean_img = crop_img(np.array(Image.open(self.clean_ids[clean_id]).convert('RGB')), base=16)
        clean_name = self.clean_ids[clean_id].split("/")[-1].split('.')[0]

        noisy_img, _ = self._add_gaussian_noise(clean_img)
        clean_img, noisy_img = self.toTensor(clean_img), self.toTensor(noisy_img)

        return [clean_name], noisy_img, clean_img
    def tile_degrad(input_,tile=128,tile_overlap =0):
        sigma_dict = {0:0,1:15,2:25,3:50}
        b, c, h, w = input_.shape
        tile = min(tile, h, w)
        assert tile % 8 == 0, "tile size should be multiple of 8"

        stride = tile - tile_overlap
        h_idx_list = list(range(0, h-tile, stride)) + [h-tile]
        w_idx_list = list(range(0, w-tile, stride)) + [w-tile]
        E = torch.zeros(b, c, h, w).type_as(input_)
        W = torch.zeros_like(E)
        s = 0
        for h_idx in h_idx_list:
            for w_idx in w_idx_list:
                in_patch = input_[..., h_idx:h_idx+tile, w_idx:w_idx+tile]
                out_patch = in_patch
                out_patch_mask = torch.ones_like(in_patch)

                E[..., h_idx:(h_idx+tile), w_idx:(w_idx+tile)].add_(out_patch)
                W[..., h_idx:(h_idx+tile), w_idx:(w_idx+tile)].add_(out_patch_mask)

        restored = torch.clamp(restored, 0, 1)
        return restored
    def __len__(self):
        return self.num_clean


class DerainDehazeDataset(Dataset):
    def __init__(self, args, task="derain",addnoise = False,sigma = None):
        super(DerainDehazeDataset, self).__init__()
        self.ids = []
        self.task_idx = 0
        self.args = args

        self.task_dict = {'derain': 0, 'dehaze': 1, 'deblur': 2, 'enhance': 3}
        self.toTensor = ToTensor()
        self.addnoise = addnoise
        self.sigma = sigma

        self.set_dataset(task)
    def _add_gaussian_noise(self, clean_patch):
        noise = np.random.randn(*clean_patch.shape)
        noisy_patch = np.clip(clean_patch + noise * self.sigma, 0, 255).astype(np.uint8)
        return noisy_patch, clean_patch

    def _init_input_ids(self):
        if self.task_idx == 0:
            self.ids = []
            name_list = os.listdir(self.args.derain_path + 'input/')
            self.ids += [self.args.derain_path + 'input/' + id_ for id_ in name_list]
        elif self.task_idx == 1:
            self.ids = []
            name_list = os.listdir(self.args.dehaze_path + 'input/')
            self.ids += [self.args.dehaze_path + 'input/' + id_ for id_ in name_list]
        elif self.task_idx == 2:
            self.ids = []
            name_list = os.listdir(self.args.gopro_path +'input/')
            self.ids += [self.args.gopro_path + 'input/' + id_ for id_ in name_list]
        elif self.task_idx == 3:
            self.ids = []
            name_list = os.listdir(self.args.enhance_path + 'input/')
            self.ids += [self.args.enhance_path + 'input/' + id_ for id_ in name_list]


        self.length = len(self.ids)

    def _get_gt_path(self, degraded_name):
        if self.task_idx == 0:
            gt_name = degraded_name.replace("input", "target")
        elif self.task_idx == 1:
            dir_name = degraded_name.split("input")[0] + 'target/'
            name = degraded_name.split('/')[-1].split('_')[0] + '.png'
            gt_name = dir_name + name
        elif self.task_idx == 2:
            gt_name = degraded_name.replace("input", "target")

        elif self.task_idx == 3:
            gt_name = degraded_name.replace("input", "target")

        return gt_name

    def set_dataset(self, task):
        self.task_idx = self.task_dict[task]
        self._init_input_ids()

    def __getitem__(self, idx):
        degraded_path = self.ids[idx]
        clean_path = self._get_gt_path(degraded_path)

        degraded_img = crop_img(np.array(Image.open(degraded_path).convert('RGB')), base=16)
        if self.addnoise:
            degraded_img,_ = self._add_gaussian_noise(degraded_img)
        clean_img = crop_img(np.array(Image.open(clean_path).convert('RGB')), base=16)

        clean_img, degraded_img = self.toTensor(clean_img), self.toTensor(degraded_img)
        degraded_name = degraded_path.split('/')[-1][:-4]

        return [degraded_name], degraded_img, clean_img

    def __len__(self):
        return self.length


class TestSpecificDataset(Dataset):
    def __init__(self, args):
        super(TestSpecificDataset, self).__init__()
        self.args = args
        self.degraded_ids = []
        self._init_clean_ids(args.test_path)

        self.toTensor = ToTensor()

    def _init_clean_ids(self, root):
        extensions = ['jpg', 'JPG', 'png', 'PNG', 'jpeg', 'JPEG', 'bmp', 'BMP']
        if os.path.isdir(root):
            name_list = []
            for image_file in os.listdir(root):
                if any([image_file.endswith(ext) for ext in extensions]):
                    name_list.append(image_file)
            if len(name_list) == 0:
                raise Exception('The input directory does not contain any image files')
            self.degraded_ids += [root + id_ for id_ in name_list]
        else:
            if any([root.endswith(ext) for ext in extensions]):
                name_list = [root]
            else:
                raise Exception('Please pass an Image file')
            self.degraded_ids = name_list
        print("Total Images : {}".format(name_list))

        self.num_img = len(self.degraded_ids)

    def __getitem__(self, idx):
        degraded_img = crop_img(np.array(Image.open(self.degraded_ids[idx]).convert('RGB')), base=16)
        name = self.degraded_ids[idx].split('/')[-1][:-4]

        degraded_img = self.toTensor(degraded_img)

        return [name], degraded_img

    def __len__(self):
        return self.num_img
    
