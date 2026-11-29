import json
from pathlib import Path
from utils.evaluation_progress import file_digest,protocol_digest,atomic_json

ROOT=Path(__file__).resolve().parents[2]


def source_digest():
    paths=[*sorted(Path(__file__).parent.glob('*.py')),
        ROOT/'third_party/starir_reference/official_all_in_one_model.py',
        ROOT/'third_party/starir_reference/provenance.json',
        ROOT/'utils/dataset_utils.py',ROOT/'experiments/official_msfn/data.py',
        ROOT/'experiments/multiscale_tksa/data.py',ROOT/'experiments/star_encoder/data.py',
        ROOT/'scripts/run_starir_local_frequency.sh',ROOT/'scripts/evaluate_starir_local_frequency.sh']
    return protocol_digest([(str(p.relative_to(ROOT)),file_digest(p)) for p in paths])


def data_digest(cfg):
    paths=[]
    for directory in (Path(cfg['train_root']),Path(cfg['list_root'])):
        if not directory.is_dir():raise FileNotFoundError(directory)
        for p in sorted(directory.rglob('*')):
            if p.is_file():
                s=p.stat();paths.append((str(p.resolve()),s.st_size,s.st_mtime_ns))
    return protocol_digest(paths)


def seal(cfg):
    return dict(cfg,fingerprint=protocol_digest(cfg))


def check(cfg):
    body={k:v for k,v in cfg.items() if k!='fingerprint'}
    if cfg['fingerprint']!=protocol_digest(body):raise RuntimeError('Configuration integrity failure')
    if cfg['source_sha256']!=source_digest():raise RuntimeError('Study source changed; use a new tag')
    if cfg['data_sha256']!=data_digest(cfg):raise RuntimeError('Training data changed; use a new tag')
    if cfg['init_starir'] and file_digest(cfg['init_starir'])!=cfg['init_sha256']:
        raise RuntimeError('Initial StarIR weights changed')


def save_configuration(path,cfg):
    if path.exists():
        if json.loads(path.read_text())!=cfg:raise RuntimeError(f'Changed recipe: {path}; use a new tag')
    else:atomic_json(path,cfg)
