"""Shared FP32/RGB float metrics and fixed, training-side full-image validation."""
from contextlib import contextmanager
from pathlib import Path
import json
import torch
from evaluate_experiment import metrics, restore, clean_state_dict
from experiments.soft_tksa.model import AdaIR as Source
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json, protocol_digest
from .data import FullValidationDataset, dataset_args, select_indices, FULL_LIMITS


@contextmanager
def fp32_evaluation(*models):
    modes = [m.training for m in models]
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    for m in models:
        m.eval()
    device = next(models[0].parameters()).device.type
    try:
        with torch.inference_mode(), torch.autocast(device_type=device, enabled=False):
            yield
    finally:
        for m, mode in zip(models, modes):
            m.train(mode)
        torch.set_float32_matmul_precision(precision)


def tensor_metrics(prediction, target):
    p = prediction.detach().float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    y = target.detach().float()[0].permute(1, 2, 0).cpu().numpy()
    return metrics(p, y)


def aggregate(records, key):
    result = {}
    for task in sorted({r['task'] for r in records}):
        rows = [r[key] for r in records if r['task'] == task]
        result[task] = dict(count=len(rows), psnr=sum(r[0] for r in rows)/len(rows),
                            ssim=sum(r[1] for r in rows)/len(rows))
    return result


def full_validation(net, official, cfg):
    dataset = FullValidationDataset(dataset_args(cfg, 'validation'))
    indices = select_indices(dataset, FULL_LIMITS, 'star-encoder-full-v1')
    inventory = [dict(task=dataset.sample_ids[i]['de_type'], path=str(dataset.sample_ids[i]['clean_id'])) for i in indices]
    recipe = dict(source=cfg['source_checkpoint_sha256'], official=cfg['official_sha256'],
                  data=cfg['training_data_sha256'], inventory=inventory, precision='FP32-highest',
                  metrics='evaluate_experiment.metrics', noise='full-image-seed0', tile_size=256,
                  overlap=32, tile_tasks=['deblur'], rgb=True)
    digest = protocol_digest(recipe)
    cache_path = Path(cfg['report_directory']).parent/'full-validation-reference.json'
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    valid_cache = cache.get('fingerprint') == digest and len(cache.get('records', [])) == len(indices)
    device = next(net.parameters()).device
    source = None
    if not valid_cache:
        source = Source(configuration='soft_tksa_soft').to(device).eval()
        source.load_state_dict(clean_state_dict(torch.load(cfg['source_checkpoint'], map_location='cpu',
                                                          weights_only=False, mmap=True)), strict=True)
    records = []
    models = (net, official) + ((source,) if source is not None else ())
    with fp32_evaluation(*models):
        for position, index in enumerate(indices):
            metadata, x, y = dataset[index]
            task = int(metadata[1]); x, y = x[None].to(device), y[None].to(device)
            tile = 256 if task == 5 else 0
            native = tensor_metrics(restore(net, x, tile, 32), y)
            entry = dict(task=TASK_NAMES[task], image=str(dataset.sample_ids[index]['clean_id']), current=native)
            if valid_cache:
                saved = cache['records'][position]
                if saved['image'] != entry['image'] or saved['task'] != entry['task']:
                    raise RuntimeError('Full-validation reference order changed')
                entry.update(source=saved['source'], official=saved['official'])
            else:
                entry.update(source=tensor_metrics(restore(source, x, tile, 32), y),
                             official=tensor_metrics(restore(official, x, tile, 32), y))
            records.append(entry)
    if not valid_cache:
        atomic_json(cache_path, dict(fingerprint=digest, recipe=recipe, records=[
            {k:v for k,v in r.items() if k != 'current'} for r in records]))
    summary = {k:aggregate(records, k) for k in ('current', 'source', 'official')}
    deltas = {t:summary['current'][t]['psnr']-summary['official'][t]['psnr'] for t in summary['current']}
    return dict(protocol=recipe, records=records, metrics=summary,
                deltas=deltas, score=sum(deltas.values())/len(deltas),
                delta_vs_source={t:summary['current'][t]['psnr']-summary['source'][t]['psnr'] for t in summary['current']})
