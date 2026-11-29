import json
from pathlib import Path
from experiments.bottleneck_afem.runtime import source_digest as parent_digest
from experiments.adaptive_kernel.runtime import DEFAULT_SOURCE,data_args,load_payload,cpu_state
from experiments.frequency_loss.run import inspect_source
from experiments.star_encoder.runtime import training_data_digest
from utils.evaluation_progress import file_digest,protocol_digest
from .model import ARMS,PREFIX,VERSION

ROOT=Path(__file__).resolve().parents[2]
VARIANTS={a:'cart_ablation_'+PREFIX+a for a in ARMS}


def source_digest():
    files=[*sorted(Path(__file__).parent.glob('*.py')),
           ROOT/'scripts/run_stage_adaptir.sh',ROOT/'scripts/evaluate_stage_adaptir.sh']
    return protocol_digest(dict(parent=parent_digest(),files=[
        (str(p.relative_to(ROOT)),file_digest(p)) for p in files]))


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        module='experiments.stage_adaptir.model'
        if MODEL_MODULES.get(variant) not in (None,module):raise RuntimeError('Registry collision')
        MODEL_MODULES[variant]=module


def configuration(args,arm):
    old,epoch=inspect_source(args.source)
    cfg=dict(version=VERSION,arm=arm,model_variant=VARIANTS[arm],seed=20261013,
        source_checkpoint=str(args.source.resolve()),source_checkpoint_sha256=file_digest(args.source),
        source_epoch=old['source_epoch']+epoch,source_sha256=source_digest(),
        training_data_sha256=training_data_digest(),official_checkpoint=str(ROOT/'ckpt/adair5d.ckpt'),
        official_sha256=old['official_sha256'],epochs=args.epochs,lr=args.lr,
        backbone_lr=args.backbone_lr,new_module_lr=args.new_module_lr,
        precision=args.precision,num_workers=args.num_workers,samples_per_epoch=3072,
        batch_size=2,accumulate_grad_batches=4,patch_size=192,full_validation_every=5,audit_per_task=2,
        prepare_max_steps=args.prepare_max_steps,prepare_check_every=128,prepare_per_task=4,
        prepare_lr=args.prepare_lr,init_tolerance=args.init_tolerance,prepare_feature_weight=.1,
        kernel_size=7,frequency_groups=2,row_chunk=16,rfem_depth_per_decoder_stage=1,gradient_clip=1.,
        run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013',
        report_directory=str(ROOT/'experiment_results/stage_adaptir'/args.tag/arm),
        migration_directory=str(ROOT/'experiment_results/stage_adaptir'/args.tag/'migration'),
        loss='final RGB L1, identical for all five tasks; no fitting losses after preparation',
        adaptation='3 FreRefine/final-CA replacements + 15 decoder MDTA mixers; trained TKSA/GDFNs retained',
        sampling='uniform five families, sigma25 only, deterministic per-draw crops/noise',
        lr_schedule='constant grouped LR; no automatic stop or decay',
        selection='five-family equal mean FP32 training-side full-image PSNR; not test',
        optimizer='fresh AdamW after COMMON preparation; native resume restores moments',
        no_baseline_training=True)
    cfg['study_fingerprint']=protocol_digest(cfg)
    return cfg


def validate_configuration(cfg):
    if (cfg.get('version')!=VERSION or cfg.get('arm') not in ARMS or
        cfg.get('study_fingerprint')!=protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'})):
        raise RuntimeError('Changed stage-AdaptIR recipe/version')
    if cfg['source_sha256']!=source_digest():raise RuntimeError('Study source changed; use a new tag')
    if cfg['training_data_sha256']!=training_data_digest():raise RuntimeError('Training data changed')
    for key,digest in [('source_checkpoint','source_checkpoint_sha256'),('official_checkpoint','official_sha256')]:
        if file_digest(cfg[key])!=cfg[digest]:raise RuntimeError('Reference weights changed: '+key)


def migration_fingerprint(cfg):
    keys=('version','seed','source_checkpoint_sha256','source_sha256','training_data_sha256',
          'source_epoch','kernel_size','frequency_groups','row_chunk','rfem_depth_per_decoder_stage',
          'patch_size','prepare_max_steps','prepare_check_every','prepare_per_task','prepare_lr',
          'prepare_feature_weight','init_tolerance')
    return protocol_digest({k:cfg[k] for k in keys})


def prepared_paths(cfg):
    root=Path(cfg['migration_directory'])
    return root,root/'prepared.ckpt',root/'report.json',root/'fit-last.pt'


def check_prepared(cfg):
    _,weights,report,_=prepared_paths(cfg)
    if not weights.exists() or not report.exists():return False
    data=json.loads(report.read_text())
    if data.get('migration_fingerprint')!=migration_fingerprint(cfg):raise RuntimeError('Common migration changed')
    if not data.get('passed'):return False
    if data.get('prepared_sha256')!=file_digest(weights):raise RuntimeError('Prepared weights changed')
    return True


def native_checkpoint(path,cfg):
    saved=load_payload(path);hp=saved.get('hyper_parameters',{})
    if hp.get('stage_adaptir_version')!=VERSION or hp.get('study_configuration')!=cfg:
        raise RuntimeError('Wrong stage-AdaptIR checkpoint')
    epoch=int(saved['epoch'])+1
    updates=cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate_grad_batches'])
    if (not 1<=epoch<=cfg['epochs'] or saved.get('global_step')!=epoch*updates or
        saved.get('successful_updates')!=saved.get('global_step') or saved.get('validated_epoch')!=epoch):
        raise RuntimeError('Only complete finite-update, validated epochs may resume/evaluate')
    return saved,epoch
