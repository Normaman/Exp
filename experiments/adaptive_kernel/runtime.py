import json
from pathlib import Path
import torch
from experiments.frequency_loss.runtime import DEFAULT_SOURCE,source_digest as parent_digest
from experiments.frequency_loss.run import inspect_source
from experiments.star_encoder.runtime import training_data_digest
from experiments.star_encoder.data import dataset_args
from utils.evaluation_progress import file_digest,protocol_digest
from .model import ARMS,PREFIX,VERSION

ROOT=Path(__file__).resolve().parents[2]
VARIANTS={a:'cart_ablation_'+PREFIX+a for a in ARMS}


def source_digest():
    files=[*sorted(Path(__file__).parent.glob('*.py')),
           ROOT/'scripts/run_adaptive_kernel.sh',ROOT/'scripts/evaluate_adaptive_kernel.sh']
    return protocol_digest(dict(parent=parent_digest(),files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in files]))


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        module='experiments.adaptive_kernel.model'
        if MODEL_MODULES.get(variant) not in (None,module):raise RuntimeError('Registry collision')
        MODEL_MODULES[variant]=module


def configuration(args,arm):
    old,epoch=inspect_source(args.source)
    cfg=dict(version=VERSION,arm=arm,model_variant=VARIANTS[arm],seed=20261013,
        source_checkpoint=str(args.source.resolve()),source_checkpoint_sha256=file_digest(args.source),
        source_epoch=old['source_epoch']+epoch,source_sha256=source_digest(),
        training_data_sha256=training_data_digest(),official_checkpoint=str(ROOT/'ckpt/adair5d.ckpt'),
        official_sha256=old['official_sha256'],epochs=args.epochs,
        lr=args.lr,backbone_lr=args.backbone_lr,new_module_lr=args.new_module_lr,
        precision=args.precision,num_workers=args.num_workers,samples_per_epoch=3072,batch_size=2,
        accumulate_grad_batches=4,patch_size=192,full_validation_every=5,audit_per_task=2,
        kernel_size=7,frequency_groups=2,row_chunk=16,target='fre3',
        prepare_max_steps=args.prepare_max_steps,prepare_check_every=128,prepare_per_task=4,
        prepare_lr=args.prepare_lr,init_tolerance=args.init_tolerance,
        run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013',
        report_directory=str(ROOT/'experiment_results/adaptive_kernel'/args.tag/arm),
        migration_directory=str(ROOT/'experiment_results/adaptive_kernel'/args.tag/'migration'),
        loss='final RGB L1 only, identical across all five tasks',
        sampling='five families equal probability; sigma25 only; deterministic per-draw crop/noise',
        lr_schedule='constant grouped LR; no automatic stopping or decay',
        optimizer='fresh identical AdamW after COMMON frozen-teacher migration; native resume restores moments',
        adaptation='fre3 guide FFT/two guide CAs/FreRefine removed; final CA and para1/2 retained; no added feature branch',
        selection='equal-five mean FP32 training-side full-image PSNR; never test images',
        no_baseline_training=True)
    cfg['study_fingerprint']=protocol_digest(cfg)
    return cfg


def validate_configuration(cfg):
    if (cfg.get('version')!=VERSION or cfg.get('arm') not in ARMS or
        cfg.get('study_fingerprint')!=protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'})):
        raise RuntimeError('Changed adaptive-kernel recipe/version')
    if cfg['source_sha256']!=source_digest():raise RuntimeError('Study source changed; use a new tag')
    if cfg['training_data_sha256']!=training_data_digest():raise RuntimeError('Training data changed')
    for key,digest in [('source_checkpoint','source_checkpoint_sha256'),('official_checkpoint','official_sha256')]:
        if file_digest(cfg[key])!=cfg[digest]:raise RuntimeError('Reference checkpoint changed: '+key)


def data_args(cfg,split,initial_epoch=0):
    args=dataset_args(cfg,split,patch=cfg['patch_size'])
    args.samples_per_epoch=cfg['samples_per_epoch']
    args.initial_sampler_epoch=cfg['source_epoch']+initial_epoch
    return args


def load_payload(path):return torch.load(path,map_location='cpu',weights_only=False,mmap=True)


def cpu_state(net):return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}


def migration_fingerprint(cfg):
    # The SAME migration and gain-neutral state is used by both arms, even
    # when only the spectral arm is requested. Epoch budget does not affect it.
    keys=('version','seed','source_checkpoint_sha256','source_sha256','training_data_sha256',
          'source_epoch','kernel_size','frequency_groups','row_chunk','target','patch_size',
          'prepare_max_steps','prepare_check_every','prepare_per_task','prepare_lr','init_tolerance')
    return protocol_digest({k:cfg[k] for k in keys})


def prepared_paths(cfg):
    root=Path(cfg['migration_directory'])
    return root,root/'prepared.ckpt',root/'report.json',root/'fit-last.pt'


def check_prepared(cfg):
    _,weights,report,_=prepared_paths(cfg)
    if not weights.exists() or not report.exists():return False
    data=json.loads(report.read_text())
    if data.get('migration_fingerprint')!=migration_fingerprint(cfg):raise RuntimeError('Common migration recipe changed')
    if not data.get('passed'):return False
    if data.get('prepared_sha256')!=file_digest(weights):raise RuntimeError('Prepared weights changed')
    return True


def native_checkpoint(path,cfg):
    saved=load_payload(path);hp=saved.get('hyper_parameters',{})
    if hp.get('adaptive_kernel_version')!=VERSION or hp.get('study_configuration')!=cfg:
        raise RuntimeError('Wrong native adaptive-kernel checkpoint')
    epoch=int(saved['epoch'])+1
    updates=cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate_grad_batches'])
    if (not 1<=epoch<=cfg['epochs'] or saved.get('global_step')!=epoch*updates or
        saved.get('successful_updates')!=saved.get('global_step') or saved.get('validated_epoch')!=epoch):
        raise RuntimeError('Only complete finite-update, validated epochs may resume/evaluate')
    return saved,epoch
