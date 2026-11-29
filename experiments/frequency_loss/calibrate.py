"""Fixed training-only calibration shared by every loss arm; no model updates."""
import json
import math
from pathlib import Path
import statistics
import torch
from evaluate_experiment import clean_state_dict
from experiments.multiscale_tksa.data import FiveTaskDataset
from experiments.star_encoder.data import dataset_args
from experiments.star_encoder_transfer.model import AdaIR
from utils.evaluation_progress import atomic_json,file_digest,protocol_digest
from .losses import output_gradient_statistics


def recipe(cfg):
    return dict(version=1,source_sha256=cfg['source_checkpoint_sha256'],
        code_sha256=cfg['source_sha256'],data_sha256=cfg['training_data_sha256'],
        epoch=cfg['source_epoch'],per_task=cfg['calibration_per_task'],patch_size=192,
        target_ratio=cfg['frequency_gradient_ratio'],maximum_weight=cfg['maximum_frequency_weight'],
        seed=cfg['seed'],spectrum='full complex FFT, ortho, FP32, no output clamp',
        selection='first training sampler draws with four noise25 and four rain by default; no validation/test targets')


def load_calibration(cfg):
    path = Path(cfg['calibration_path'])
    data = json.loads(path.read_text())
    if (data['recipe'] != recipe(cfg) or data['fingerprint'] != protocol_digest(recipe(cfg))
            or data['integrity'] != protocol_digest({k:v for k,v in data.items() if k != 'integrity'})):
        raise RuntimeError('Spectral calibration recipe/content changed')
    for arm in ('fft','focal'):
        value = data['weights'][arm]
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError('Invalid calibrated frequency coefficient')
    return data


def calibrate(cfg,device='cpu'):
    path = Path(cfg['calibration_path'])
    if path.exists():
        return load_calibration(cfg)
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256']:
        raise RuntimeError('Source checkpoint changed')
    device = torch.device(device)
    torch.manual_seed(cfg['seed'])
    net = AdaIR(configuration='star_encoder_transfer_l2_joint').to(device).eval().requires_grad_(False)
    net.load_state_dict(clean_state_dict(torch.load(cfg['source_checkpoint'],map_location='cpu',weights_only=False,mmap=True)))
    dataset = FiveTaskDataset(dataset_args(cfg,'train'))
    if not dataset.is_training:
        raise RuntimeError('Calibration must use training split only')
    dataset.sampler.set_epoch(cfg['source_epoch'])
    counts,records = {1:0,3:0},[]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        for key in dataset.sampler:
            index = key[0]; task = dataset.sample_ids[index]['de_type']
            if task not in counts or counts[task] >= cfg['calibration_per_task']:
                continue
            meta,image,target = dataset[key]
            image,target = image[None].to(device),target[None].to(device)
            with torch.no_grad(),torch.autocast(device_type=device.type,enabled=False):
                prediction = net(image.float())
            stats = output_gradient_statistics(prediction,target)
            records.append(dict(task=int(task),image=str(meta[0]),draw=list(key),**stats))
            counts[task] += 1
            print(f'Frequency calibration {len(records)}/{2*cfg["calibration_per_task"]}: '
                  f'task{task}, FFT gradient ratio {stats["fft"]["gradient_ratio"]:.4g}, '
                  f'focal ratio {stats["focal"]["gradient_ratio"]:.4g}',flush=True)
            if all(n == cfg['calibration_per_task'] for n in counts.values()):
                break
    finally:
        torch.set_float32_matmul_precision(previous)
    if any(n != cfg['calibration_per_task'] for n in counts.values()):
        raise RuntimeError('Could not collect enough training calibration samples')
    weights,ratios = {},{}
    for kind in ('fft','focal'):
        median = statistics.median(r[kind]['gradient_ratio'] for r in records)
        if not math.isfinite(median) or median <= 1e-12:
            raise RuntimeError('Degenerate output gradient; inspect calibration samples')
        weights[kind] = min(cfg['frequency_gradient_ratio']/median,cfg['maximum_frequency_weight'])
        ratios[kind] = weights[kind]*median
    data = dict(recipe=recipe(cfg),fingerprint=protocol_digest(recipe(cfg)),records=records,
                weights=weights,achieved_median_output_gradient_ratio=ratios,
                note='Fixed scalar per arm, calibrated once from source predictions on training crops. '
                     'Output gradient norms do not guarantee equal parameter-gradient influence.')
    data['integrity'] = protocol_digest(data)
    atomic_json(path,data)
    print('Fixed spectral coefficients: '+json.dumps(weights),flush=True)
    return data
