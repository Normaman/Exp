"""Existing scene-disjoint split and epoch-addressable five-family sampling."""
from pathlib import Path
from types import SimpleNamespace
from experiments.multiscale_tksa.data import FiveTaskDataset, TASKS
from experiments.star_encoder.data import FullValidationDataset, select_indices, FULL_LIMITS


def arguments(cfg, split, epoch=0):
    root, lists = Path(cfg['train_root']),Path(cfg['list_root'])
    return SimpleNamespace(de_type=list(TASKS),dataset_split=split,seed=cfg['seed'],
        patch_size=cfg['patch_size'],validation_fraction=.1,samples_per_epoch=cfg['samples_per_epoch'],
        five_task_profile='uniform_five',sampling_strategy='uniform_restoration',initial_sampler_epoch=epoch,
        data_file_dir=str(lists)+'/',denoise_dir=str(root/'Denoise')+'/',
        derain_dir=str(root/'Derain')+'/',dehaze_dir=str(root/'Dehaze')+'/',
        gopro_dir=str(root/'Deblur')+'/',enhance_dir=str(root/'Enhance')+'/',rain_crop_candidates=1)


def datasets(cfg, epoch=0):
    train=FiveTaskDataset(arguments(cfg,'train',epoch))
    crops=FiveTaskDataset(arguments(cfg,'validation'))
    full=FullValidationDataset(arguments(cfg,'validation'))
    indices=select_indices(full,FULL_LIMITS,'star-encoder-full-v1')
    # Assert the reused split really excludes all held-out scene groups.
    from utils.dataset_utils import validation_group_key
    a={(s['de_type'],validation_group_key(s)) for s in train.sample_ids}
    b={(s['de_type'],validation_group_key(s)) for s in crops.sample_ids}
    if a & b:raise RuntimeError('Training/validation scene leakage')
    return train,crops,full,indices
