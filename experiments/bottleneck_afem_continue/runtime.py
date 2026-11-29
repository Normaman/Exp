import copy
import json
import math
from pathlib import Path

import torch
from experiments.bottleneck_afem import runtime as parent
from utils.evaluation_progress import file_digest, protocol_digest

ROOT = parent.ROOT
VERSION = 1
DEFAULT_SOURCE = ROOT/'experiment_checkpoints/bottleneck-afem-v1-rfem_afem-40-seed20261013/last.ckpt'
load_payload = parent.load_payload
data_args = parent.data_args


def source_digest():
    files = [*sorted(Path(__file__).parent.glob('*.py')),
             ROOT/'scripts/resume_bottleneck_afem_high_lr.sh', ROOT/'scripts/evaluate_bottleneck_afem_high_lr.sh']
    return protocol_digest(dict(parent=parent.source_digest(), files=[
        (str(p.relative_to(ROOT)), file_digest(p)) for p in files]))


def rates(cfg):
    return dict(main_backbone=cfg['backbone_lr'], frequency_shared=cfg['lr'], new_modules=cfg['new_module_lr'])


def hparams(cfg):
    return dict(model_variant=cfg['model_variant'], study_configuration=cfg,
                bottleneck_afem_version=parent.VERSION, bottleneck_afem_continue_version=VERSION,
                lr_schedule='raised_constant_group_peak_native_AdamW', all_active_backbone_unfrozen=True)


def check_complete(saved, cfg):
    epoch = int(saved.get('epoch', -1))+1
    updates = cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate_grad_batches'])
    if (not 1 <= epoch <= cfg['epochs'] or saved.get('global_step') != epoch*updates
            or saved.get('successful_updates') != epoch*updates or saved.get('validated_epoch') != epoch):
        raise RuntimeError('Expected complete finite-update validated epoch, not partial training')
    if len(saved.get('optimizer_states', [])) != 1 or saved.get('lr_schedulers') != []:
        raise RuntimeError('Expected one constant-LR AdamW with no scheduler')
    optimizer = saved['optimizer_states'][0]
    groups = optimizer.get('param_groups', [])
    if [g.get('name') for g in groups] != list(rates(cfg)) or not optimizer.get('state'):
        raise RuntimeError('Missing moments or changed optimizer group ordering')
    if any(not math.isclose(g['lr'], rates(cfg)[g['name']], rel_tol=1e-10) for g in groups):
        raise RuntimeError('Checkpoint learning rates differ from recipe')
    if len({i for g in groups for i in g['params']}) != sum(len(g['params']) for g in groups):
        raise RuntimeError('Repeated optimizer parameters')
    fit = saved.get('loops', {}).get('fit_loop', {})
    expected = {'epoch_loop.batch_progress': cfg['samples_per_epoch']//cfg['batch_size'],
                'epoch_loop.val_loop.batch_progress': sum(v['count'] for v in saved['initial_crop'].values())}
    for key, count in expected.items():
        progress = fit.get(key, {})
        if not progress.get('is_last_batch') or any(progress.get('current', {}).get(k) != count
                for k in ('ready', 'started', 'processed', 'completed')):
            raise RuntimeError('Incomplete training/validation loop')
    for scope in ('current', 'total'):
        progress = fit.get('epoch_progress', {}).get(scope, {})
        if (progress.get('ready') != epoch or progress.get('started') != epoch
                or progress.get('processed') not in (epoch-1, epoch)
                or progress.get('completed') not in (epoch-1, epoch)):
            raise RuntimeError('Unsupported epoch-loop checkpoint stage')
    return epoch


def inspect_parent(path):
    path = Path(path).resolve()
    before = file_digest(path)
    saved = load_payload(path)
    old = saved.get('hyper_parameters', {}).get('study_configuration', {})
    parent.validate_configuration(old)
    parent.native_checkpoint(path, old)
    if old.get('arm') != 'rfem_afem':
        raise RuntimeError('This continuation is ONLY the trained RFEM+AFEM insertion, not AFEM-only/reconstruction')
    epoch = check_complete(saved, old)
    if file_digest(path) != before:
        raise RuntimeError('Parent checkpoint changed during inspection; stop its writer explicitly before retrying')
    validation = Path(old['report_directory'])/f'validation-{epoch:03d}.json'
    crop = json.loads(validation.read_text())
    if crop.get('epoch') != epoch or set(crop['metrics']) != set(saved['initial_crop']):
        raise RuntimeError('Parent completed-epoch validation is missing/incompatible')
    bests = list(path.parent.glob('best-balanced-*.ckpt'))
    if len(bests) != 1:
        raise RuntimeError('Keep the original single validation-best checkpoint intact')
    return old, saved, dict(parent_checkpoint=str(path), parent_checkpoint_sha256=before,
        continuation_start_epoch=epoch, continuation_start_step=saved['global_step'],
        parent_validation=str(validation), parent_validation_sha256=file_digest(validation),
        continuation_initial_crop=crop['metrics'], parent_best_checkpoint=str(bests[0].resolve()),
        parent_best_checkpoint_sha256=file_digest(bests[0]), parent_learning_rates=rates(old))


def configuration(args, inspection=None):
    old, _, meta = inspection if inspection is not None else inspect_parent(args.source)
    cfg = copy.deepcopy(old)
    cfg.update(continuation_version=VERSION, parent_configuration=old, **meta,
        epochs=meta['continuation_start_epoch']+args.additional_epochs,
        additional_epochs=args.additional_epochs, lr=args.lr, backbone_lr=args.backbone_lr,
        new_module_lr=args.new_module_lr, source_sha256=source_digest(),
        run_name=f'{args.tag}-rfem_afem-plus{args.additional_epochs}-seed{old["seed"]}',
        report_directory=str(ROOT/'experiment_results/bottleneck_afem_continue'/args.tag/'rfem_afem'),
        initialization='native completed parent checkpoint, NOT identity initialization or fitting',
        optimizer='preserve AdamW moments/step counters/group order; change ONLY recorded group learning rates',
        lr_schedule='raised constant grouped LR; no scheduler, automatic decay or stopping',
        selection='new-phase best by same FP32 full-image validation; original epoch10 best remains untouched',
        reporting='every five ADDITIONAL epochs; cumulative epoch labels preserved',
        no_baseline_training=True)
    cfg.pop('study_fingerprint', None)
    cfg['study_fingerprint'] = protocol_digest(cfg)
    return cfg


def validate_configuration(cfg):
    if (cfg.get('continuation_version') != VERSION or cfg.get('arm') != 'rfem_afem'
            or cfg.get('study_fingerprint') != protocol_digest({k:v for k,v in cfg.items() if k != 'study_fingerprint'})):
        raise RuntimeError('Changed high-LR continuation recipe/version')
    parent.validate_configuration(cfg['parent_configuration'])
    if cfg['source_sha256'] != source_digest():
        raise RuntimeError('Continuation source changed; create a new tag')
    if (cfg['epochs'] != cfg['continuation_start_epoch']+cfg['additional_epochs']
            or cfg['source_epoch'] != cfg['parent_configuration']['source_epoch']):
        raise RuntimeError('Changed cumulative epoch/sampling alignment')
    for path, key in [('parent_checkpoint', 'parent_checkpoint_sha256'),
                      ('parent_validation', 'parent_validation_sha256'),
                      ('parent_best_checkpoint', 'parent_best_checkpoint_sha256')]:
        if file_digest(cfg[path]) != cfg[key]:
            raise RuntimeError('Preserve the frozen parent artifact: '+path)


def transition_payload(saved, cfg):
    """Rebase a COPY only. Network, Adam state and Lightning loops are unchanged."""
    if saved['hyper_parameters']['study_configuration'] != cfg['parent_configuration']:
        raise RuntimeError('Wrong parent recipe')
    if check_complete(saved, cfg['parent_configuration']) != cfg['continuation_start_epoch']:
        raise RuntimeError('Wrong parent epoch')
    changed = dict(saved)
    optimizer = dict(saved['optimizer_states'][0])
    optimizer['param_groups'] = [copy.deepcopy(g) for g in optimizer['param_groups']]
    for group in optimizer['param_groups']:
        group['lr'] = rates(cfg)[group['name']]
        if 'initial_lr' in group:
            group['initial_lr'] = group['lr']
    changed['optimizer_states'] = [optimizer]
    changed['hyper_parameters'] = hparams(cfg)
    # Old callback paths must NEVER delete/overwrite the original best or last.
    # The new phase selects its own best; the original best remains a reference.
    changed['callbacks'] = {}
    changed['lr_transition'] = dict(source_sha256=cfg['parent_checkpoint_sha256'],
        start_epoch=cfg['continuation_start_epoch'], start_step=cfg['continuation_start_step'],
        previous_rates=cfg['parent_learning_rates'], new_rates=rates(cfg), moments_preserved=True)
    return changed


def native_checkpoint(path, cfg):
    saved = load_payload(path)
    if saved.get('hyper_parameters') != hparams(cfg):
        raise RuntimeError('Expected this native high-LR continuation, not an old or different experiment')
    epoch = check_complete(saved, cfg)
    if not cfg['continuation_start_epoch'] <= epoch <= cfg['epochs']:
        raise RuntimeError('Checkpoint is outside this continuation phase')
    transition = saved.get('lr_transition', {})
    if transition.get('source_sha256') != cfg['parent_checkpoint_sha256'] or transition.get('new_rates') != rates(cfg):
        raise RuntimeError('Missing/changed LR transition audit')
    return saved, epoch
