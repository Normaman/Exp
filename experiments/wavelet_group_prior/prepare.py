"""Identical priors-OFF migration recipe per arm; NOT formal training."""
import fcntl
import json
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import datasets, identity
from experiments.afr_fre.resume_safe import SnapshotSampler
from experiments.band_channel_recovery.prepare import TeacherFeatures, normalized_feature_loss, save
from train_experiment import load_model_weights
from utils.evaluation_progress import atomic_json, file_digest
from .model import AdaIR, optimizer_groups, MARKERS
from .operators import ARMS
from experiments.joint_band_recovery.model import tensor_digest
from .run import directories


def verified_prepared(cfg):
    directory = directories(cfg)[0]/'preparation'
    path, report_path = directory/'prepared.pt', directory/'report.json'
    if not report_path.exists():
        raise RuntimeError('Missing completed preparation')
    record = json.loads(report_path.read_text())
    if (record.get('preparation_signature')!=identity(cfg) or not record.get('complete')
            or not path.exists() or file_digest(path)!=record.get('prepared_sha256')):
        raise RuntimeError('Incomplete/changed per-arm preparation; no silent fitting restart')
    return path


@torch.no_grad()
def probe(net, teacher, capture, validation, device):
    scores = {}
    for index,row in enumerate(validation.base.sample_ids):
        task = str(row['de_type'])
        if len(scores.get(task, [])) >= 2:
            continue
        _, image, _ = validation[index]
        with torch.autocast(device_type=device.type, enabled=False):
            teacher(image[None].to(device).float())
            value = float(normalized_feature_loss(net, capture.pairs))
        capture.clear()
        scores.setdefault(task, []).append(value)
        if len(scores)==5 and min(map(len,scores.values()))>=2:
            break
    if set(scores)!={'1','3','4','5','6'}:
        raise RuntimeError('Incomplete fitting probe')
    tasks = {k:sum(v)/len(v) for k,v in scores.items()}
    return dict(task_feature_l1=tasks, mean_feature_l1=sum(tasks.values())/5)


def prepare(cfg):
    directory = directories(cfg)[0]/'preparation'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (directory/'report.json').exists():
            return verified_prepared(cfg)
        if (directory/'prepared.pt').exists():
            raise RuntimeError('Unrecognized preparation; refusing overwrite')
        # One common priors-OFF migration, then EXACT same float tensors
        # for all three arms. Never fit separate teacher solutions per arm.
        common_cfg = dict(cfg, arm='pointwise')
        shared = directory.parent.parent/'_shared_preparation'
        shared.mkdir(parents=True, exist_ok=True)
        with (shared/'.lock').open('a') as shared_lock:
            fcntl.flock(shared_lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            report_path = shared/'report.json'
            prepared = shared/'prepared.pt'
            if report_path.exists():
                record = json.loads(report_path.read_text())
                if (not record.get('complete') or record.get('preparation_signature') != identity(common_cfg)
                        or not prepared.exists() or file_digest(prepared) != record.get('prepared_sha256')):
                    raise RuntimeError('Incomplete/changed common fit; use a fresh tag, no silent refit')
            else:
                if prepared.exists():
                    raise RuntimeError('Unrecognized common preparation; refusing overwrite')
                _prepare(common_cfg, shared)
                record = json.loads(report_path.read_text())
            state = load_model_weights(prepared)
            state[MARKERS[1]] = torch.tensor(ARMS.index(cfg['arm']))
            net = AdaIR(configuration='wavelet_group_prior_'+cfg['arm'])
            net.load_state_dict(state, strict=True)
            path = directory/'prepared.pt'
            save(path, net, preparation_signature=identity(cfg), selected_fit_update=record['selected_fit_update'])
            atomic_json(directory/'report.json', dict(record, arm=cfg['arm'],
                preparation_signature=identity(cfg), prepared_sha256=file_digest(path),
                shared_preparation=True, common_path=str(prepared), common_sha256=file_digest(prepared),
                float_tensors_sha256=tensor_digest({k:v for k,v in state.items() if v.is_floating_point()}),
                note='Exact common float tensors; only arm marker differs; scalar/nonlinear/group priors enabled after preparation'))
        return path


def _prepare(cfg, directory):
    if not torch.cuda.is_available():
        raise RuntimeError('Migration is user-launched on idle CUDA only')
    device = torch.device('cuda')
    state = load_model_weights(cfg['init_ckpt'])
    torch.manual_seed(cfg['seed'])
    net = AdaIR(configuration='wavelet_group_prior_'+cfg['arm'], source_state=state).to(device)
    teacher = Source().to(device).eval().requires_grad_(False)
    teacher.load_state_dict(state, strict=True)
    del state
    optimizer_groups(net, cfg['backbone_lr'], cfg['retained_lr'], cfg['fit_lr'], fitting=True)
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=cfg['fit_lr'], weight_decay=0.)
    train, validation = datasets(cfg)
    sampler = SnapshotSampler(train.base.sample_ids, max(1,cfg['fit_updates'])*8, cfg['seed']+910000)
    loader = DataLoader(train, batch_size=cfg['batch_size'], sampler=sampler, num_workers=cfg['num_workers'],
        pin_memory=True, persistent_workers=cfg['num_workers']>0)
    capture = TeacherFeatures(teacher)
    path, report_path = directory/'prepared.pt', directory/'report.json'
    selected, history, started = 0, [], time.monotonic()

    def record(complete=False):
        atomic_json(report_path, dict(preparation_signature=identity(cfg), complete=complete,
            arm=cfg['arm'], selected_fit_update=selected, fit_limit=cfg['fit_updates'], history=history,
            prepared_sha256=file_digest(path), elapsed_seconds=time.monotonic()-started,
            criterion='equal-task normalized full-Fre feature L1 on10 fixed training-side validation probes',
            original_scales_frozen=True, shared_preparation=True, threshold_disabled=True, nonlinear_prior_disabled=True, source_output_equivalent=False,
            note='Migration only; no claim of restored PSNR or method improvement'))

    try:
        initial = probe(net, teacher, capture, validation, device)
        best = initial['mean_feature_l1']
        history.append(dict(fit_update=0, **initial))
        save(path, net, preparation_signature=identity(cfg), selected_fit_update=0)
        record()
        optimizer.zero_grad(set_to_none=True)
        with tqdm(total=cfg['fit_updates'], desc='Bounded wavelet-group-prior migration', dynamic_ncols=True) as bar:
            for batch_index, (_, image, _) in enumerate(loader):
                if cfg['fit_updates']==0:
                    break
                image = image.to(device, non_blocking=True)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['precision']=='bf16-mixed'):
                    teacher(image)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['precision']=='bf16-mixed'):
                    loss = normalized_feature_loss(net, capture.pairs)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite fitting loss')
                (loss/cfg['accumulate']).backward()
                capture.clear()
                if (batch_index+1)%cfg['accumulate']:
                    continue
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update = (batch_index+1)//cfg['accumulate']
                bar.update(1)
                bar.set_postfix(feature_l1=float(loss.detach()))
                if update%cfg['fit_eval_interval']==0 or update==cfg['fit_updates']:
                    value = probe(net, teacher, capture, validation, device)
                    history.append(dict(fit_update=update, **value))
                    if value['mean_feature_l1'] < best:
                        best, selected = value['mean_feature_l1'], update
                        save(path, net, preparation_signature=identity(cfg), selected_fit_update=selected)
                    record()
                    print('FITTING PROBE '+json.dumps(history[-1]), flush=True)
        record(complete=True)
    finally:
        capture.close()
    return path
