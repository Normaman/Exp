"""Compatibility entrypoint: isolate dataset defaults from training-only CLI flags.

Existing signed experiment code/configurations and prepared weights stay intact.
No model, sampling, optimizer, validation inventory or metric changes are made.
"""
from contextlib import contextmanager
import importlib
from pathlib import Path
import subprocess
import sys

from utils.evaluation_progress import atomic_json,file_digest

MODULES = {
    'selected':'experiments.select_star_encoder_transfer',
    'three-scale':'experiments.star_encoder_three_scale.run',
    'three-scale-train':'experiments.star_encoder_three_scale.train',
    'three-scale-evaluate':'experiments.star_encoder_three_scale.evaluate',
}
COMPATIBILITY_MODULE = 'experiments.star_encoder_startup_fix'


@contextmanager
def stable_dataset_defaults(default_parser):
    import train_experiment as shared
    from experiments.star_encoder import data
    original = data.dataset_args

    def dataset_args(*args,**kwargs):
        # During Trainer.fit, shared.build_parser includes required training
        # flags. Dataset defaults must continue to use the original defaults.
        current = shared.build_parser
        shared.build_parser = default_parser
        try:
            return original(*args,**kwargs)
        finally:
            shared.build_parser = current

    def aliases(value):
        return [m for m in tuple(sys.modules.values())
                if m is not None and getattr(m,'__name__','').startswith('experiments.')
                and vars(m).get('dataset_args') is value]

    for module in aliases(original):
        module.dataset_args = dataset_args
    try:
        yield
    finally:
        for module in aliases(dataset_args):
            module.dataset_args = original


def compatibility_command(argv):
    if not isinstance(argv,(list,tuple)) or len(argv) < 4 or list(argv[1:3]) != ['-u','-m']:
        return argv
    reverse = {module:mode for mode,module in MODULES.items()}
    if argv[3] not in reverse:
        return argv
    return [*argv[:3],COMPATIBILITY_MODULE,reverse[argv[3]],*argv[4:]]


def record_fix(configuration):
    import json
    cfg = json.loads(configuration.read_text())
    path = Path(cfg['report_directory'])/'startup_compatibility.json'
    record = dict(version=1,study_fingerprint=cfg['study_fingerprint'],
        configuration_sha256=file_digest(configuration),fix_code_sha256=file_digest(Path(__file__)),
        reason='Dataset default parser must not require the training --study-config flag.',
        scope='Dataset argument construction only; model/data/optimizer/metrics/weights unchanged.')
    if path.exists() and json.loads(path.read_text()) != record:
        raise RuntimeError('Recorded startup compatibility fix changed')
    if not path.exists():
        atomic_json(path,record)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in MODULES:
        raise SystemExit('Usage: python -m experiments.star_encoder_startup_fix {selected,three-scale} [experiment arguments]')
    mode = sys.argv[1]
    del sys.argv[1]
    import train_experiment as shared
    default_parser = shared.build_parser
    entry = importlib.import_module(MODULES[mode])
    if '--dry-run' not in sys.argv and '--help' not in sys.argv:
        if '--study-config' in sys.argv:
            record_fix(Path(sys.argv[sys.argv.index('--study-config')+1]))
        elif mode == 'selected' and (entry.OUTPUT/'configuration.json').is_file():
            record_fix(entry.OUTPUT/'configuration.json')
    previous_run = subprocess.run

    def run(argv,*args,**kwargs):
        # The offline suite launches a fresh interpreter for formal training.
        # Propagate this fix into that process as well as the queue process.
        return previous_run(compatibility_command(argv),*args,**kwargs)

    subprocess.run = run
    try:
        with stable_dataset_defaults(default_parser):
            entry.main()
    finally:
        subprocess.run = previous_run


if __name__ == '__main__':
    main()
