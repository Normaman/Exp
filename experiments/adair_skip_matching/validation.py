"""Same fixed208 full-image validation; source is the ACTUAL AFEM checkpoint."""
import json
from pathlib import Path
import time
import torch
from evaluate_experiment import clean_state_dict,restore
from experiments.star_encoder.data import FullValidationDataset,dataset_args,select_indices,FULL_LIMITS
from experiments.star_encoder.validation import fp32_evaluation,tensor_metrics,aggregate
from experiments.bottleneck_afem.model import AdaIR
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json,protocol_digest


def full_validation(net,official,cfg):
    dataset = FullValidationDataset(dataset_args(cfg,'validation'))
    indices = select_indices(dataset,FULL_LIMITS,'star-encoder-full-v1')
    inventory = [dict(task=dataset.sample_ids[i]['de_type'],path=str(dataset.sample_ids[i]['clean_id'])) for i in indices]
    recipe = dict(source=cfg['source_checkpoint_sha256'],official=cfg['official_sha256'],
        data=cfg['training_data_sha256'],inventory=inventory,precision='FP32-highest',
        metrics='evaluate_experiment.metrics',noise='full-image-seed0',tile_size=256,overlap=32,tile_tasks=['deblur'],rgb=True)
    digest = protocol_digest(recipe)
    path = Path(cfg['report_directory']).parent/'full-validation-reference.json'
    cache = json.loads(path.read_text()) if path.exists() else {}
    valid = cache.get('fingerprint') == digest and len(cache.get('records',[])) == len(indices)
    source = None; device = next(net.parameters()).device
    if not valid:
        source = AdaIR(configuration='bottleneck_afem_rfem_afem').to(device).eval()
        source.load_state_dict(clean_state_dict(torch.load(cfg['source_checkpoint'],map_location='cpu',weights_only=False,mmap=True)))
    models = (net,official)+((source,) if source is not None else ())
    records = []; started = time.monotonic()
    print(f'Full-image validation: {len(indices)} images; reference cache '+('ready' if valid else 'building, three model passes/image'),flush=True)
    with fp32_evaluation(*models):
        for pos,index in enumerate(indices):
            metadata,x,y = dataset[index]; task = int(metadata[1])
            x,y = x[None].to(device),y[None].to(device)
            tile = 256 if task == 5 and min(x.shape[-2:]) > 32 else 0
            entry = dict(task=TASK_NAMES[task],image=str(dataset.sample_ids[index]['clean_id']),
                         current=tensor_metrics(restore(net,x,tile,32),y))
            if valid:
                cached = cache['records'][pos]
                if cached['image'] != entry['image'] or cached['task'] != entry['task']:
                    raise RuntimeError('Full-image reference inventory changed')
                entry.update(source=cached['source'],official=cached['official'])
            else:
                entry.update(source=tensor_metrics(restore(source,x,tile,32),y),
                             official=tensor_metrics(restore(official,x,tile,32),y))
            records.append(entry)
            if (pos+1)%10 == 0 or pos+1 == len(indices):
                print(f'Full-image validation {pos+1}/{len(indices)}; {entry["task"]}; '
                      f'elapsed {time.monotonic()-started:.0f}s',flush=True)
    if not valid:
        atomic_json(path,dict(fingerprint=digest,recipe=recipe,
            records=[{k:v for k,v in r.items() if k != 'current'} for r in records]))
    summary = {k:aggregate(records,k) for k in ('current','source','official')}
    deltas = {t:summary['current'][t]['psnr']-summary['official'][t]['psnr'] for t in summary['current']}
    source_deltas = {t:summary['current'][t]['psnr']-summary['source'][t]['psnr'] for t in summary['current']}
    return dict(protocol=recipe, records=records, metrics=summary, deltas=deltas,
                score=sum(source_deltas.values())/len(source_deltas), delta_vs_source=source_deltas)
