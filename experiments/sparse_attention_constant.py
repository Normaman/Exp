"""Extend the existing constant-LR run to epoch 27, without another LR warmup.

Offline launcher waits for the original five-epoch recovery stage to finish.
It retains all weights/AdamW/scheduler/data-stream state. Only the explicit
training budget and new-stage callback paths change. Reports are advisory.
"""

import argparse
import copy
import fcntl
import json
from pathlib import Path
import subprocess
import time

import torch

from experiments.sparse_attention_recovery import run as recovery_run
from experiments.sparse_attention_recovery import train as recovery_train
from experiments.sparse_attention.runtime import ROOT
from experiments.official_msfn.run import ensure_gpu_idle
from experiments.training_reports import Reporter, RECOVERY, EXTENDED
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

OUTPUT = ROOT / 'experiment_results/sparse_attention_constant27'
DIRECTORY = ROOT / 'experiment_checkpoints' / EXTENDED
SOURCE = ROOT / 'experiment_checkpoints' / RECOVERY / 'last.ckpt'


def code_digest():
    paths = [Path(__file__), ROOT / 'experiments/training_reports.py', ROOT / 'scripts/run_sparse_attention_constant27.sh',
             *sorted((ROOT / 'experiments/sparse_attention_constant_stage').glob('*.py'))]
    return protocol_digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in paths])


def extend_payload(source, source_sha, implementation_sha):
    if source['epoch'] + 1 != 17 or source['global_step'] != 17 * 384:
        raise ValueError('Only the completed epoch-17 recovery checkpoint can start this extension')
    hp = source['hyper_parameters']
    if hp['max_epochs'] != 17 or hp.get('constant_extension'):
        raise ValueError('Expected the original recovery stage ending at 17')
    if source['sparse_attention_optimizer_steps'] != dict(attempted=17 * 384, successful=17 * 384):
        raise ValueError('Unexpected optimizer-step counters')
    for group in source['optimizer_states'][0]['param_groups']:
        if abs(group['lr'] / hp['lr_recovery']['peak_lrs'][group['name']] - 1.) > 1e-8:
            raise ValueError('All parameter groups must already be at the constant peak')
    extension = dict(version=1, start_epoch=17, finish_epoch=27, source_path=str(SOURCE),
        source_sha256=source_sha, implementation_sha256=implementation_sha,
        parent_study_fingerprint=hp['study_fingerprint'], schedule='unchanged_constant_peak',
        reporting='advisory_only_every_5_epochs', optimizer_state='preserved')
    result = dict(source)
    result['hyper_parameters'] = copy.deepcopy(hp)
    result['hyper_parameters'].update(max_epochs=27, constant_extension=extension,
        study_fingerprint=protocol_digest(extension))
    result['callbacks'] = {}
    return result


def validate_extension(checkpoint):
    recovery_train.validate_checkpoint(checkpoint)
    hp = checkpoint['hyper_parameters']
    extension = hp['constant_extension']
    if (extension['implementation_sha256'] != code_digest() or hp['max_epochs'] != 27
            or hp['study_fingerprint'] != protocol_digest(extension)
            or not 17 <= checkpoint['epoch'] + 1 <= 27):
        raise RuntimeError('Constant-LR extension provenance/budget changed')
    return extension


class ExtendedExperiment(recovery_train.RecoveryExperiment):
    def __init__(self, *args, extension, **kwargs):
        super().__init__(*args, **kwargs)
        self.save_hyperparameters(dict(constant_extension=extension))

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint['hyper_parameters'].get('constant_extension') != self.hparams.constant_extension:
            raise RuntimeError('Extension metadata changed')


def train_main():
    # Called only by the offline wrapper's explicit training subprocess.
    args = argparse.ArgumentParser(add_help=False)
    args.add_argument('--resume', type=Path, required=True)
    parsed, _ = args.parse_known_args()
    checkpoint = torch.load(parsed.resume, map_location='cpu', weights_only=False, mmap=True)
    extension = validate_extension(checkpoint)
    del checkpoint

    class Configured(ExtendedExperiment):
        def __init__(self, *a, **kw):
            super().__init__(*a, extension=extension, **kw)

    previous = recovery_train.RecoveryExperiment
    try:
        recovery_train.RecoveryExperiment = Configured
        recovery_train.main()
    finally:
        recovery_train.RecoveryExperiment = previous


def prepare():
    manifest_path = OUTPUT / 'extension.json'
    transfer = DIRECTORY / 'transition.ckpt'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if file_digest(transfer) != manifest['transition_sha256']:
            raise RuntimeError('Extension transition checkpoint changed')
        resume = DIRECTORY / 'last.ckpt'
        if not resume.exists():
            resume = transfer
        payload = torch.load(resume, map_location='cpu', weights_only=False, mmap=True)
        extension = validate_extension(payload)
        if extension != manifest['extension']:
            raise RuntimeError('Checkpoint belongs to another extension')
    else:
        if DIRECTORY.exists():
            raise RuntimeError('Extension directory exists without manifest; inspect before retry')
        source = torch.load(SOURCE, map_location='cpu', weights_only=False, mmap=True)
        recovery_train.validate_checkpoint(source)
        payload = extend_payload(source, file_digest(SOURCE), code_digest())
        validate_extension(payload)
        DIRECTORY.mkdir(parents=True, exist_ok=False)
        temporary = transfer.with_suffix('.tmp')
        torch.save(payload, temporary)
        temporary.replace(transfer)
        atomic_json(manifest_path, dict(extension=payload['hyper_parameters']['constant_extension'],
            transition_path=str(transfer), transition_sha256=file_digest(transfer)))
        resume = transfer
    argv = recovery_run.command(payload, resume, EXTENDED)
    argv[2] = 'experiments.sparse_attention_constant_stage.train'
    complete = payload['epoch'] + 1 >= 27
    return argv, complete


def run_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    print('计划：原续训到第17轮后，承接第18–27轮；保持峰值，不重置优化器、不重新预热。', flush=True)
    print('报告点：第17、22、27轮；异常提前警告。报告不自动停止训练或调整学习率。', flush=True)
    if args.dry_run:
        print('只打印计划，未写文件或启动训练。')
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reporter = Reporter()
        completion = SOURCE.parent / 'training_complete.json'
        if not completion.exists():
            print('等待现有第17轮训练完成；若原训练中断，需先恢复原训练。Ctrl+C只取消此等待。', flush=True)
        while not completion.exists():
            reporter.poll()
            time.sleep(10)
        marker = json.loads(completion.read_text())
        if marker.get('status') != 'complete' or marker.get('global_step') != 17 * 384:
            raise RuntimeError('Invalid epoch-17 completion marker')
        # Completion is written just before Python exits. Allow its process to
        # release GPU memory, but never terminate any unrelated job.
        for attempt in range(30):
            try:
                ensure_gpu_idle()
                break
            except RuntimeError:
                if attempt == 29:
                    raise
                time.sleep(2)
        reporter.poll()
        command, complete = prepare()
        if complete or args.prepare_only:
            print('续训已完成或仅准备模式；没有启动训练。', flush=True)
            return
        with (OUTPUT / 'training_console.log').open('a') as console:
            console.write('\n[启动恒定学习率续训，第18–27轮]\n')
            console.flush()
            process = subprocess.Popen(command, cwd=ROOT, stdout=console, stderr=subprocess.STDOUT)
            print(f'训练输出：{OUTPUT / "training_console.log"}；每5轮报告在本终端打印。', flush=True)
            try:
                while process.poll() is None:
                    reporter.poll()
                    time.sleep(5)
            except KeyboardInterrupt:
                # User cancellation is distinct from report-based stopping.
                import signal
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                raise
        reporter.poll()
        if process.returncode:
            print('训练异常退出，请立即检查 training_console.log；没有自动重启或降学习率。', flush=True)
            raise subprocess.CalledProcessError(process.returncode, command)


if __name__ == '__main__':
    run_main()
