import json
from pathlib import Path
import torch
from experiments.adaptive_kernel.runtime import (DEFAULT_SOURCE,source_digest as parent_digest,
    data_args,load_payload)
from experiments.frequency_loss.run import inspect_source
from experiments.star_encoder.runtime import training_data_digest
from utils.evaluation_progress import file_digest,protocol_digest
from .model import ARMS,PREFIX,VERSION

ROOT=Path(__file__).resolve().parents[2]
VARIANTS={a:'cart_ablation_'+PREFIX+a for a in ARMS}


def source_digest():
    paths=[*sorted(Path(__file__).parent.glob('*.py')),
           ROOT/'scripts/run_bottleneck_afem.sh',ROOT/'scripts/evaluate_bottleneck_afem.sh']
    return protocol_digest(dict(parent=parent_digest(),files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in paths]))


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        module='experiments.bottleneck_afem.model'
        if MODEL_MODULES.get(variant) not in (None,module):raise RuntimeError('Registry collision')
        MODEL_MODULES[variant]=module


def configuration(args,arm):
    old,epoch=inspect_source(args.source)
    cfg=dict(version=VERSION,arm=arm,model_variant=VARIANTS[arm],seed=20261013,
        source_checkpoint=str(args.source.resolve()),source_checkpoint_sha256=file_digest(args.source),
        source_epoch=old['source_epoch']+epoch,source_sha256=source_digest(),
        training_data_sha256=training_data_digest(),official_checkpoint=str(ROOT/'ckpt/adair5d.ckpt'),
        official_sha256=old['official_sha256'],epochs=args.epochs,lr=args.lr,
        backbone_lr=args.backbone_lr,new_module_lr=args.new_module_lr,precision=args.precision,
        num_workers=args.num_workers,samples_per_epoch=3072,batch_size=2,accumulate_grad_batches=4,
        patch_size=192,full_validation_every=5,audit_per_task=2,
        rfem_depth=2 if arm=='rfem_afem' else 0,afem_kernel_size=7,afem_groups=2,row_chunk=16,
        init_audit_per_task=4,init_max_output_error=1e-5,init_task_tolerance=1e-4,
        run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013',
        report_directory=str(ROOT/'experiment_results/bottleneck_afem'/args.tag/arm),
        loss='final RGB L1 only; identical all five tasks',
        initialization='source weights unchanged; RFEM/AFEM exactly identity at initialization; NO functional fitting',
        adaptation='insert after original latent and before original fre1; ALL Fre/Star/TKSA retained; NO fre3 replacement',
        lr_schedule='constant grouped LR; no automatic decay or early stopping',
        sampling='five families equal probability, sigma25 only, deterministic per-draw crops/noise',
        optimizer='fresh AdamW per arm; native continuation restores exact moments',
        selection='five-family equal mean FP32 training-side full-image PSNR; never test images',
        no_baseline_training=True)
    cfg['study_fingerprint']=protocol_digest(cfg)
    return cfg


def validate_configuration(cfg):
    if (cfg.get('version')!=VERSION or cfg.get('arm') not in ARMS or
        cfg.get('study_fingerprint')!=protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'})):
        raise RuntimeError('Changed bottleneck-AFEM recipe/version')
    if cfg['source_sha256']!=source_digest():raise RuntimeError('Study source changed; use a new tag')
    if cfg['training_data_sha256']!=training_data_digest():raise RuntimeError('Training data changed')
    for key,digest in [('source_checkpoint','source_checkpoint_sha256'),('official_checkpoint','official_sha256')]:
        if file_digest(cfg[key])!=cfg[digest]:raise RuntimeError('Reference checkpoint changed: '+key)


def initialization_path(cfg):return Path(cfg['report_directory'])/'initialization.json'


def check_initialization(cfg):
    path=initialization_path(cfg)
    if not path.exists():return False
    data=json.loads(path.read_text())
    if data.get('study_fingerprint')!=cfg['study_fingerprint']:raise RuntimeError('Initialization recipe changed')
    return data.get('passed') is True


def native_checkpoint(path,cfg):
    saved=load_payload(path);hp=saved.get('hyper_parameters',{})
    if hp.get('bottleneck_afem_version')!=VERSION or hp.get('study_configuration')!=cfg:
        raise RuntimeError('Wrong native bottleneck-AFEM checkpoint')
    epoch=int(saved['epoch'])+1
    updates=cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate_grad_batches'])
    if (not 1<=epoch<=cfg['epochs'] or saved.get('global_step')!=epoch*updates or
        saved.get('successful_updates')!=saved.get('global_step') or saved.get('validated_epoch')!=epoch):
        raise RuntimeError('Only complete finite-update validated epochs may resume/evaluate')
    return saved,epoch
