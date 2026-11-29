import json
from pathlib import Path
from evaluate_experiment import clean_state_dict
from experiments.adair_skip_matching.runtime import inspect_source, load_payload, DEFAULT_SOURCE
from experiments.observed_detail.runtime import source_digest as parent_digest
from experiments.star_encoder.runtime import training_data_digest
from experiments.adaptive_kernel.runtime import data_args
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from .model import ARMS, PREFIX, VERSION

ROOT=Path(__file__).resolve().parents[2]


def source_digest():
    files=[*sorted(Path(__file__).parent.glob('*.py')),
           ROOT/'scripts/run_structure_recovery.sh', ROOT/'scripts/evaluate_structure_recovery.sh',
           ROOT/'scripts/audit_structure_recovery.sh']
    return protocol_digest(dict(parent=parent_digest(),files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in files]))


def hparams(cfg):
    return dict(model_variant=cfg['model_variant'],study_configuration=cfg,
                structure_recovery_version=VERSION,all_active_backbone_unfrozen=True)


def configuration(args,arm,inspection):
    old,epoch,digest=inspection
    cfg=dict(version=VERSION,arm=arm,model_variant='cart_ablation_'+PREFIX+arm,
        seed=old['seed'],source_checkpoint=str(args.source.resolve()),source_checkpoint_sha256=digest,
        source_afem_epoch=epoch,source_epoch=old['source_epoch']+epoch,source_sha256=source_digest(),
        training_data_sha256=training_data_digest(),official_checkpoint=old['official_checkpoint'],
        official_sha256=old['official_sha256'],epochs=args.epochs,width=args.width,
        lr=args.lr,backbone_lr=args.backbone_lr,new_module_lr=args.new_module_lr,recovery_lr=args.recovery_lr,
        fft_weight=args.fft_weight if arm.endswith('_fft') else 0.,fft_reference_size=128,
        fft_normalization='ortho multiplied by128; equals unnormalized FFT at128x128; independent of patch area',
        precision=args.precision,num_workers=args.num_workers,samples_per_epoch=3072,batch_size=2,
        accumulate_grad_batches=4,patch_size=192,full_validation_every=5,audit_per_task=2,
        run_name=f'{args.tag}-{arm}-{args.epochs}-seed{old["seed"]}',
        report_directory=str(ROOT/'experiment_results/structure_recovery'/args.tag/arm),
        initialization='Exact native AFEM26 via zero readouts; no fitting or output-head migration; fresh matched AdamW',
        scope='Each decoder_level2, decoder_level1, refinement block update; original blocks/Fre/AFEM retained',
        sampling='uniform_five; sigma25 only; same source-aligned per-draw deterministic samples/crops/noise',
        loss='Final RGB L1 plus complex real/imag FFT L1 on ALL tasks; no task-conditioned loss/masks/teacher',
        schedule='Constant grouped LR; every5 report only, no automatic stopping/decay',
        selection='Equal-five mean FP32 fixed208 full-image holdout gain vs AFEM26; NOT figure24/test',
        controls='2x2: local versus window spectral update context, each with L1 or L1+FFT; optional, no original continuation arm',
        capacity='Same context/readout shapes; local depthwise7x7 uses49 coefficients/channel, window spectral uses40; not exactly equal parameters',
        no_baseline_training=True,no_GT_or_task_at_inference=True)
    cfg['study_fingerprint']=protocol_digest(cfg)
    return cfg


def check(cfg,training=True):
    if (cfg.get('version')!=VERSION or cfg.get('arm') not in ARMS or
        cfg.get('model_variant')!='cart_ablation_'+PREFIX+cfg['arm'] or
        cfg.get('study_fingerprint')!=protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'})):
        raise RuntimeError('Changed recovery arm/version/configuration')
    if cfg['source_sha256']!=source_digest():raise RuntimeError('Study code changed; use a new tag')
    if training:
        if cfg['training_data_sha256']!=training_data_digest():raise RuntimeError('Training inventory changed')
        for key,digest in (('source_checkpoint','source_checkpoint_sha256'),('official_checkpoint','official_sha256')):
            if file_digest(cfg[key])!=cfg[digest]:raise RuntimeError('Frozen reference changed: '+key)


def native_checkpoint(path,cfg):
    payload=load_payload(path)
    if payload.get('hyper_parameters')!=hparams(cfg):raise RuntimeError('Different native recovery checkpoint/recipe')
    epoch=int(payload.get('epoch',-1))+1
    steps=cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate_grad_batches'])
    if (not 1<=epoch<=cfg['epochs'] or payload.get('global_step')!=epoch*steps or
        payload.get('successful_updates')!=epoch*steps or payload.get('validated_epoch')!=epoch):
        raise RuntimeError('Require a complete finite-update validated epoch')
    state=clean_state_dict(payload)
    if (int(state.get('_structure_recovery_arm',-1))!=ARMS.index(cfg['arm']) or
        int(state.get('_structure_recovery_version',-1))!=VERSION):raise RuntimeError('State arm/version mismatch')
    return payload,epoch


def save_configuration(path,cfg):
    if path.exists() and json.loads(path.read_text())!=cfg:raise RuntimeError('Changed recipe; use a fresh tag')
    if not path.exists():atomic_json(path,cfg)
