"""Immutable AFEM26 provenance and shared bounded preparation protocol."""
import json
from pathlib import Path
from experiments.adair_skip_matching import runtime as source_runtime
from experiments.star_encoder.runtime import training_data_digest
from experiments.adaptive_kernel.runtime import data_args, cpu_state
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from .model import ARMS, PREFIX, VERSION

ROOT, DEFAULT_SOURCE = source_runtime.ROOT, source_runtime.DEFAULT_SOURCE
load_payload, inspect_source = source_runtime.load_payload, source_runtime.inspect_source


def source_digest():
    paths = [*sorted(Path(__file__).parent.glob('*.py')),
        ROOT/'scripts/run_structure_frequency_chain.sh', ROOT/'scripts/evaluate_structure_frequency_chain.sh']
    return protocol_digest(dict(parent=source_runtime.source_digest(),
        files=[(str(p.relative_to(ROOT)), file_digest(p)) for p in paths]))


def configuration(args, arm, inspection):
    old, epoch, digest = inspection
    cfg = dict(version=VERSION, arm=arm, model_variant='cart_ablation_'+PREFIX+arm,
        seed=old['seed'], source_checkpoint=str(args.source.resolve()), source_checkpoint_sha256=digest,
        source_afem_epoch=epoch, source_epoch=old['source_epoch']+epoch,
        official_checkpoint=old['official_checkpoint'], official_sha256=old['official_sha256'],
        source_sha256=source_digest(), training_data_sha256=training_data_digest(), epochs=args.epochs,
        lr=args.lr, backbone_lr=args.backbone_lr, new_module_lr=args.new_module_lr,
        replacement_lr=args.replacement_lr, precision=args.precision, num_workers=args.num_workers,
        samples_per_epoch=3072, batch_size=2, accumulate_grad_batches=4, patch_size=192,
        full_validation_every=5, audit_per_task=2, prepare_max_steps=args.prepare_max_steps,
        prepare_check_every=128, prepare_per_task=4, prepare_lr=args.prepare_lr,
        init_tolerance=args.init_tolerance,
        run_name=f'{args.tag}-{arm}-{args.epochs}-seed{old["seed"]}',
        report_directory=str(ROOT/'experiment_results/structure_frequency_chain'/args.tag/arm),
        preparation_directory=str(ROOT/'experiment_results/structure_frequency_chain'/args.tag/'preparation'),
        no_baseline_training=True, loss='Final RGB L1 only; same blind five-task training, sigma25 only',
        sampling='uniform_five, scene-separated holdout, common source-aligned epoch/crops/noise',
        schedule='Constant grouped LR; report every5; no automatic stop or decay',
        optimizer='Fresh AdamW after shared fitting; within-arm resume restores moments and loop',
        initialization='Bounded TRAIN-input teacher-I/O fitting of NEW replacements ONLY; shared A/B/AB weights',
        scope='Encoder L1/L2 last attention; fre2/fre3 FreRefine; ORIGINAL skips, bottleneck AFEM/fre1 retained',
        selection='Equal-five FP32 full-image validation gain vs native AFEM source; NOT standard test')
    cfg['study_fingerprint'] = protocol_digest(cfg)
    return cfg


def check(cfg, training=True):
    if (cfg.get('version') != VERSION or cfg.get('arm') not in ARMS or
        cfg.get('model_variant') != 'cart_ablation_'+PREFIX+cfg['arm'] or
        cfg.get('study_fingerprint') != protocol_digest({k:v for k,v in cfg.items() if k != 'study_fingerprint'})):
        raise RuntimeError('Changed structure-frequency configuration')
    if cfg['source_sha256'] != source_digest():
        raise RuntimeError('Study code changed; use a new tag')
    if training:
        if cfg['training_data_sha256'] != training_data_digest():
            raise RuntimeError('Training data changed')
        for key, digest in [('source_checkpoint', 'source_checkpoint_sha256'), ('official_checkpoint', 'official_sha256')]:
            if file_digest(cfg[key]) != cfg[digest]:
                raise RuntimeError('Frozen reference changed: '+key)


def preparation_fingerprint(cfg):
    keys = ('version','seed','source_checkpoint_sha256','source_sha256','training_data_sha256',
        'source_epoch','patch_size','batch_size','samples_per_epoch','prepare_max_steps',
        'prepare_check_every','prepare_per_task','prepare_lr','init_tolerance')
    return protocol_digest({k:cfg[k] for k in keys})


def prepared_paths(cfg):
    root = Path(cfg['preparation_directory'])
    return root, root/(cfg['arm']+'.ckpt'), root/'report.json', root/'fit-last.pt'


def check_prepared(cfg):
    _, weights, report, _ = prepared_paths(cfg)
    if not report.exists():
        return False
    result = json.loads(report.read_text())
    if result.get('preparation_fingerprint') != preparation_fingerprint(cfg):
        raise RuntimeError('Shared preparation recipe changed')
    if not result.get('passed'):
        return False
    if not weights.exists() or file_digest(weights) != result['prepared_sha256'][cfg['arm']]:
        raise RuntimeError('Shared prepared checkpoint changed/missing')
    return True


def hparams(cfg):
    return dict(model_variant=cfg['model_variant'], study_configuration=cfg, structure_frequency_version=VERSION)


def native_checkpoint(path, cfg):
    payload = load_payload(path)
    updates = cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate_grad_batches'])
    epoch = int(payload.get('epoch', -1))+1
    if (payload.get('hyper_parameters') != hparams(cfg) or not 1 <= epoch <= cfg['epochs'] or
        payload.get('global_step') != epoch*updates or payload.get('successful_updates') != epoch*updates or
        payload.get('validated_epoch') != epoch):
        raise RuntimeError('Expected complete validated native checkpoint of THIS arm/recipe')
    return payload, epoch


def save_configuration(path, cfg):
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise RuntimeError('Recipe changed; use a new tag: '+str(path))
    if not path.exists():
        atomic_json(path, cfg)
