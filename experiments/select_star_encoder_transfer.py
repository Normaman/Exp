"""User-selected L2 joint initialization; preserve the failed migration audit."""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys

import torch

from experiments.star_encoder import run as original
from experiments.star_encoder.prepare import paths, atomic_torch
from experiments.star_encoder_transfer import run as transfer
from experiments.star_encoder_transfer.runtime import ROOT, source_digest as transfer_digest
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

ORIGIN = ROOT/'experiment_results/star_encoder_transfer/star-transfer-v2/l2_joint'
OUTPUT = ROOT/'experiment_results/star_encoder_selected/star-transfer-selected-v1/l2_joint'


def source_digest():
    files = [Path(__file__), ROOT/'scripts/run_selected_star_encoder.sh',
             ROOT/'scripts/evaluate_selected_star_encoder.sh']
    return protocol_digest(dict(transfer=transfer_digest(),
        files=[(str(p.relative_to(ROOT)), file_digest(p)) for p in files]))


def selected_configuration(origin=ORIGIN, output=OUTPUT):
    old = json.loads((origin/'configuration.json').read_text())
    report_path = origin/'preparation/report.json'
    report = json.loads(report_path.read_text())
    rolling = origin/'preparation/fit-last.pt'
    if (old['arm'] != 'l2_joint' or old['source_sha256'] != transfer_digest()
            or old['study_fingerprint'] != protocol_digest({k:v for k,v in old.items() if k != 'study_fingerprint'})
            or report['study_fingerprint'] != old['study_fingerprint']):
        raise RuntimeError('Selected study identity/source differs')
    best = origin/'preparation'/f'fit-{report["best_additional_step"]:04d}.json'
    if json.loads(best.read_text())['task_delta_psnr'] != report['after_fit']['task_delta_psnr']:
        raise RuntimeError('Selected best audit disagrees with report')
    cfg = copy.deepcopy(old)
    cfg.update(run_name='star-transfer-selected-v1-l2_joint-40-seed20261013',
               report_directory=str(output), source_sha256=source_digest(),
               initialization_decision=dict(
                   mode='user_selected_best_despite_failed_migration_gate',
                   reason='User selected the best arm for restoration training; no further fitting.',
                   origin_configuration=str(origin/'configuration.json'),
                   origin_configuration_sha256=file_digest(origin/'configuration.json'),
                   origin_report=str(report_path), origin_report_sha256=file_digest(report_path),
                   origin_rolling=str(rolling), origin_rolling_sha256=file_digest(rolling),
                   origin_study_fingerprint=old['study_fingerprint'],
                   best_additional_step=report['best_additional_step'],
                   migration_gate_passed=report['passed'],
                   task_delta_psnr=report['after_fit']['task_delta_psnr']))
    cfg.pop('study_fingerprint')
    cfg['study_fingerprint'] = protocol_digest(cfg)
    return cfg


def check_selected(cfg):
    if cfg['source_sha256'] != source_digest():
        raise RuntimeError('Selected training source changed')
    decision = cfg.get('initialization_decision', {})
    if (cfg['arm'] != 'l2_joint' or decision.get('mode') != 'user_selected_best_despite_failed_migration_gate'
            or decision.get('migration_gate_passed') is not False):
        raise RuntimeError('Missing explicit selection of the failed migration audit')
    _, weight, report_path, _ = paths(cfg)
    if not weight.exists() or not report_path.exists():
        return False
    report = json.loads(report_path.read_text())
    if (report.get('study_fingerprint') != cfg['study_fingerprint']
            or report.get('accepted_for_training') is not True
            or report.get('passed') is not False
            or report.get('initialization_decision') != decision
            or report.get('prepared_sha256') != file_digest(weight)):
        raise RuntimeError('Selected initialization/provenance changed')
    return True


def export_selected(cfg):
    if check_selected(cfg):
        return
    root, weight, report_path, _ = paths(cfg)
    if weight.exists() or report_path.exists():
        raise RuntimeError('Partial selected initialization; inspect before retrying')
    d = cfg['initialization_decision']
    for key in ('origin_configuration','origin_report','origin_rolling'):
        if file_digest(d[key]) != d[key+'_sha256']:
            raise RuntimeError('Original fitting evidence changed: '+key)
    saved = torch.load(d['origin_rolling'], map_location='cpu', weights_only=False, mmap=True)
    if (saved['study_fingerprint'] != d['origin_study_fingerprint']
            or saved['best_step'] != d['best_additional_step']
            or saved['best']['task_delta_psnr'] != d['task_delta_psnr']):
        raise RuntimeError('Fitting checkpoint does not contain the selected best state')
    from experiments.star_encoder_transfer.model import AdaIR
    model = AdaIR(configuration='star_encoder_transfer_l2_joint')
    model.load_state_dict(saved['best_state'], strict=True)
    atomic_torch(weight, dict(state_dict={'net.'+k:v.cpu() for k,v in model.state_dict().items()},
        preparation=dict(study_fingerprint=cfg['study_fingerprint'],
                         best_step=d['best_additional_step'], initialization_decision=d)))
    atomic_json(report_path, dict(study_fingerprint=cfg['study_fingerprint'], passed=False,
        accepted_for_training=True, initialization_decision=d, prepared_sha256=file_digest(weight),
        note='User-selected initialization. Original 0.15 dB migration gate remains FAILED; this is not a test result.'))
    assert check_selected(cfg)


def training_main():
    from experiments.star_encoder_transfer import train
    previous = train.source_digest, train.check_prepared
    train.source_digest, train.check_prepared = source_digest, check_selected
    try:
        train.main()
    finally:
        train.source_digest, train.check_prepared = previous


def evaluation_main():
    from experiments.star_encoder_transfer import evaluate
    previous = evaluate.source_digest
    evaluate.source_digest = source_digest
    try:
        evaluate.main()
    finally:
        evaluate.source_digest = previous


def main():
    if '--study-config' in sys.argv:
        training_main()
        return
    if '--ckpt' in sys.argv:
        evaluation_main()
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('export','train','evaluate','report'), default='train')
    p.add_argument('--which', nargs='+', choices=('best','last'), default=['best','last'])
    p.add_argument('--data-root', type=Path, default=Path('/home/ecust/project/data/test'))
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    path = OUTPUT/'configuration.json'
    cfg = json.loads(path.read_text()) if path.exists() else selected_configuration()
    if (cfg['study_fingerprint'] != protocol_digest({k:v for k,v in cfg.items() if k != 'study_fingerprint'})
            or cfg['source_sha256'] != source_digest() or Path(cfg['report_directory']) != OUTPUT):
        raise RuntimeError('Selected configuration changed')
    if args.phase == 'report':
        if not args.dry_run:
            original.report(OUTPUT.parent, ['l2_joint'])
        return
    if args.phase == 'evaluate':
        commands = original.evaluation_commands(args,cfg)
    elif args.phase == 'train':
        resume, complete = transfer.checkpoint_status(cfg, ROOT/'experiment_checkpoints'/cfg['run_name'])
        commands = [] if complete else [transfer.command(cfg,path,resume)]
    else:
        commands = []
    for argv in commands:
        argv[3] = 'experiments.select_star_encoder_transfer'
        print(shlex.join(argv), flush=True)
    print('Selected L2 joint best step2048. Migration gate FAILED: lowlight -0.2810 dB; explicitly accepted for training.', flush=True)
    if args.dry_run:
        print('Dry run only; no fitting, training, inference or writes.')
        return
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.phase != 'evaluate':
            export_selected(cfg)
            if not path.exists():
                atomic_json(path,cfg)
        for argv in commands:
            transfer.ensure_gpu_idle()
            subprocess.run(argv,cwd=ROOT,check=True)


if __name__ == '__main__':
    main()
