"""Shared student-chain encoder migration; no teacher in formal loss/inference."""
import fcntl
import json
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import datasets, identity
from experiments.afr_fre.resume_safe import SnapshotSampler
from experiments.band_channel_recovery.prepare import save
from train_experiment import load_model_weights, batch_ssim
from utils.evaluation_progress import atomic_json, file_digest
from utils.dataset_utils import TASK_NAMES
from experiments.fmr_fre_v2.audit import raw_statistics, assert_safe_raw_statistics
from .model import AdaIR, optimizer_groups
from .run import ROOT, directories


@torch.no_grad()
def verify_paired_function(cfg, prepared):
    """Five real fixed holdout inputs, before formal updates, not a source gate."""
    path = location(cfg) / 'paired_function_audit.json'
    digest = file_digest(prepared)
    if path.exists():
        report = json.loads(path.read_text())
        if (report.get('preparation_signature') != signature(cfg) or
                report.get('prepared_sha256') != digest or report.get('status') != 'passed'):
            raise RuntimeError('Changed/failed paired initialization audit; choose a fresh tag')
        return report
    if not torch.cuda.is_available():
        raise RuntimeError('Real paired-function audit requires idle CUDA')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state = load_model_weights(prepared)
    current_only = AdaIR(configuration='hint_stage_encoder_independent').cuda().eval()
    collaborative = AdaIR(configuration='hint_stage_encoder_collaborative').cuda().eval()
    current_only.load_common_preparation(state)
    collaborative.load_common_preparation(state)
    _, validation = datasets(cfg)
    rows, seen = [], set()
    for index, sample in enumerate(validation.base.sample_ids):
        task = sample['de_type']
        if task in seen:
            continue
        metadata, image, _ = validation[index]
        image = image[None].cuda().float()
        with torch.autocast('cuda', enabled=False):
            a, b = current_only(image), collaborative(image)
        delta = (a - b).abs()
        row = dict(task=TASK_NAMES[task], image=str(metadata[0]),
                   max_abs=float(delta.max()), rms=float(delta.square().mean().sqrt()))
        rows.append(row)
        seen.add(task)
        if len(seen) == 5:
            break
    passed = seen == {1, 3, 4, 5, 6} and all(r['max_abs'] <= 3e-6 and r['rms'] <= 1e-6 for r in rows)
    report = dict(preparation_signature=signature(cfg), prepared_sha256=digest,
                  status='passed' if passed else 'failed', rows=rows,
                  note='Matched current-only/collaborative INITIAL functions; NOT equivalence to AFEM source')
    atomic_json(path, report)
    if not passed:
        raise RuntimeError('Paired initial functions differ; formal training NOT started')
    print('PAIRED FUNCTION AUDIT: ' + json.dumps(report), flush=True)
    return report


def source_features(net, image):
    """Read the actual pretrained encoder; its downstream network is not run."""
    e1 = net._stage(net.encoder_level1, net.patch_embed(image))
    e2 = net._stage(net.encoder_level2, net.down1_2(e1))
    e3 = net._stage(net.encoder_level3, net.down2_3(e2))
    return e1, e2, e3


def feature_loss(predicted, targets):
    if len(predicted) != 3 or len(targets) != 3:
        raise ValueError('Three stage outputs required')
    return torch.stack([(p.float() - t.float()).abs().mean() /
                        t.float().abs().mean().clamp_min(.01)
                        for p, t in zip(predicted, targets)]).mean()


@torch.no_grad()
def audit_features(net, teacher, validation):
    training = net.training
    net.eval()
    counts, values = {}, {}
    try:
        for index, sample in enumerate(validation.base.sample_ids):
            task = sample['de_type']
            if counts.get(task, 0) >= 2:
                continue
            _, image, _ = validation[index]
            image = image[None].cuda().float()
            with torch.autocast('cuda', enabled=False):
                value = float(feature_loss(net.encode(image), source_features(teacher, image)))
            if not torch.isfinite(torch.tensor(value)):
                raise RuntimeError('Nonfinite encoder fitting audit')
            values.setdefault(TASK_NAMES[task], []).append(value)
            counts[task] = counts.get(task, 0) + 1
            if len(counts) == 5 and min(counts.values()) >= 2:
                break
    finally:
        net.train(training)
    if set(counts) != {1, 3, 4, 5, 6}:
        raise RuntimeError('Incomplete equal-task encoder fitting probes')
    tasks = {k: sum(v) / len(v) for k, v in values.items()}
    return dict(task_feature_l1=tasks, mean_feature_l1=sum(tasks.values()) / 5)


def prepare(cfg):
    directory = location(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path, report_path = directory / 'prepared.pt', directory / 'report.json'
        if report_path.exists():
            return verified_prepared(cfg)
        if path.exists():
            raise RuntimeError('Unrecognized preparation; choose a fresh tag')
        if not torch.cuda.is_available():
            raise RuntimeError('Bounded encoder fitting requires idle CUDA')
        state = load_model_weights(cfg['init_ckpt'])
        torch.manual_seed(cfg['seed'])
        net = AdaIR(configuration='hint_stage_encoder_independent', source_state=state).cuda().train()
        teacher = Source().cuda().eval().requires_grad_(False)
        teacher.load_state_dict(state, strict=True)
        del state
        groups = optimizer_groups(net, cfg['backbone_lr'], cfg['retained_lr'], cfg['new_lr'], fitting=True,
                                  carrier_adapter_lr=cfg['carrier_adapter_lr'])
        optimizer = torch.optim.AdamW([p for g in groups for p in g['params']], lr=cfg['fit_lr'], weight_decay=0.)
        train, validation = datasets(cfg)
        sampler = SnapshotSampler(train.base.sample_ids, max(1, cfg['fit_updates']) * 8, cfg['seed'] + 910000)
        loader = DataLoader(train, batch_size=cfg['batch_size'], sampler=sampler,
            num_workers=cfg['num_workers'], pin_memory=True, persistent_workers=cfg['num_workers'] > 0)
        history, selected, started = [], 0, time.monotonic()

        def report(complete=False):
            atomic_json(report_path, dict(preparation_signature=signature(cfg), complete=complete,
                selected_fit_update=selected, fit_limit=cfg['fit_updates'], history=history,
                prepared_sha256=file_digest(path), elapsed_seconds=time.monotonic() - started,
                kind='actual student-chain encoder feature migration; NOT method improvement',
                original_output_equivalent=False, history_readouts_frozen_zero=True,
                all_outside_encoder_tensors_frozen=True,
                criterion='equal-task normalized E1/E2/E3 error on10 fixed train-side holdout probes'))

        score = audit_features(net, teacher, validation)
        history.append(dict(fit_update=0, **score))
        best = score['mean_feature_l1']
        save(path, net, preparation_signature=signature(cfg), selected_fit_update=0)
        report()
        print('COMMON ENCODER FIT INITIAL: ' + json.dumps(history[-1]), flush=True)
        optimizer.zero_grad(set_to_none=True)
        with tqdm(total=cfg['fit_updates'], desc='COMMON student-chain encoder migration', dynamic_ncols=True) as bar:
            for batch_idx, (_, image, _) in enumerate(loader):
                if cfg['fit_updates'] == 0:
                    break
                image = image.cuda(non_blocking=True)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['precision'] == 'bf16-mixed'):
                    targets = source_features(teacher, image)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['precision'] == 'bf16-mixed'):
                    # Later stages receive the student's earlier outputs.
                    loss = feature_loss(net.encode(image), targets)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite encoder fitting loss')
                (loss / cfg['accumulate']).backward()
                if (batch_idx + 1) % cfg['accumulate']:
                    continue
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update = (batch_idx + 1) // cfg['accumulate']
                bar.update(1)
                bar.set_postfix(feature_l1=float(loss.detach()))
                if update % cfg['fit_eval_interval'] == 0 or update == cfg['fit_updates']:
                    score = audit_features(net, teacher, validation)
                    history.append(dict(fit_update=update, **score))
                    if score['mean_feature_l1'] < best:
                        best, selected = score['mean_feature_l1'], update
                        save(path, net, preparation_signature=signature(cfg), selected_fit_update=selected)
                    report()
                    print('COMMON ENCODER FIT AUDIT: ' + json.dumps(history[-1]), flush=True)
        report(complete=True)
        print(f'Selected encoder fitting update{selected}; no automatic extension. '
              'Full initial RGB validation reports remaining migration damage.', flush=True)
        return path


def signature(cfg):
    return identity({k: v for k, v in cfg.items() if k != 'arm'})


def location(cfg):
    return directories(cfg)[0].parent / 'preparation'


def verified_prepared(cfg):
    directory = location(cfg)
    path = directory / 'prepared.pt'
    report = json.loads((directory / 'report.json').read_text())
    if (not report.get('complete') or report.get('preparation_signature') != signature(cfg) or
            file_digest(path) != report['prepared_sha256']):
        raise RuntimeError('Missing/changed shared preparation; resume never refits')
    return path


@torch.no_grad()
def audit_prepared_rgb(cfg, prepared):
    path = location(cfg) / (cfg['arm'] + '_initial_rgb_audit.json')
    digest = file_digest(prepared)
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get('preparation_signature') == signature(cfg) and cached.get('prepared_sha256') == digest:
            print('PREPARED RGB AUDIT: ' + json.dumps(cached), flush=True)
            return cached
        raise RuntimeError('Changed prepared audit; choose a fresh tag')
    if not torch.cuda.is_available():
        raise RuntimeError('Full prepared RGB audit requires idle CUDA')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = AdaIR(configuration='hint_stage_encoder_' + cfg['arm']).cuda().eval()
    net.load_common_preparation(load_model_weights(prepared))
    teacher = Source().cuda().eval().requires_grad_(False)
    teacher.load_state_dict(load_model_weights(cfg['init_ckpt']), strict=True)
    _, validation = datasets(cfg)
    loader = DataLoader(validation, batch_size=1, num_workers=cfg['num_workers'], pin_memory=True,
                        persistent_workers=cfg['num_workers'] > 0)
    stats, raw_rows = {}, []
    def score(value, target):
        prediction = value.float().clamp(0, 1)
        return float(-10 * (prediction - target.float()).square().mean().clamp_min(1e-12).log10()), float(batch_ssim(prediction, target.float())[0])
    for metadata, image, target in tqdm(loader, desc='Prepared RGB audit (NO training)', dynamic_ncols=True):
        image, target = image.cuda(non_blocking=True).float(), target.cuda(non_blocking=True).float()
        task = int(metadata[1][0])
        with torch.autocast('cuda', enabled=False):
            raw = net(image)
            p, s = score(raw, target)
            bp, bs = score(teacher(image), target)
        raw_rows.append(raw_statistics(raw))
        row = stats.setdefault(TASK_NAMES[task], dict(count=0, psnr=0., ssim=0., base_psnr=0., base_ssim=0.))
        for k, v in dict(count=1, psnr=p, ssim=s, base_psnr=bp, base_ssim=bs).items():
            row[k] += v
    if set(stats) != set(cfg['tasks']):
        raise RuntimeError('Incomplete prepared RGB audit')
    tasks = {}
    for task, row in stats.items():
        count = row['count']
        r = {k: v / count for k, v in row.items() if k != 'count'}
        tasks[task] = dict(r, count=count, delta_psnr=r['psnr'] - r['base_psnr'], delta_ssim=r['ssim'] - r['base_ssim'])
    raw = {k: sum(row[k] for row in raw_rows) / len(raw_rows) for k in ('raw_rms', 'outside_01_fraction')}
    assert_safe_raw_statistics(raw)
    report = dict(preparation_signature=signature(cfg), prepared_sha256=digest,
        kind='full fixed train-side holdout, FP32, before formal updates; NOT public test',
        global_step=0, formal_training_started=False, tasks=tasks, raw=raw,
        macro_delta_psnr=sum(r['delta_psnr'] for r in tasks.values()) / 5,
        worst_delta_psnr=min(r['delta_psnr'] for r in tasks.values()))
    atomic_json(path, report)
    print('PREPARED RGB AUDIT: ' + json.dumps(report), flush=True)
    return report
