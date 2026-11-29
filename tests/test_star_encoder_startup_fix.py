import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import pytest
import torch

from experiments.star_encoder_startup_fix import stable_dataset_defaults,compatibility_command,record_fix


def test_reproduce_required_training_argument_then_fix_real_dataset_defaults(monkeypatch):
    import train_experiment as shared
    from experiments.star_encoder import data,validation
    default_parser = shared.build_parser
    original = data.dataset_args
    def training_parser():
        parser = default_parser()
        parser.add_argument('--study-config',type=Path,required=True)
        return parser
    monkeypatch.setattr(shared,'build_parser',training_parser)
    cfg = dict(seed=20261013,source_epoch=40)
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr),pytest.raises(SystemExit) as error:
        data.dataset_args(cfg,'validation')
    assert error.value.code == 2 and '--study-config' in stderr.getvalue()
    with stable_dataset_defaults(default_parser):
        assert data.dataset_args is validation.dataset_args
        args = validation.dataset_args(cfg,'validation')
        assert args.seed == 20261013 and args.patch_size == 192
        assert args.dataset_split == 'validation' and args.initial_sampler_epoch == 40
        assert args.five_task_profile == 'uniform_five' and args.samples_per_epoch == 3072
        assert shared.build_parser is training_parser
    assert data.dataset_args is validation.dataset_args is original
    assert shared.build_parser is training_parser


def test_real_full_validation_inventory_constructs_under_required_training_parser(monkeypatch):
    import train_experiment as shared
    from experiments.star_encoder import data,validation
    default_parser = shared.build_parser
    cfg = dict(seed=20261013,source_epoch=40)
    expected = data.FullValidationDataset(data.dataset_args(cfg,'validation')).sample_ids
    def training_parser():
        parser = default_parser();parser.add_argument('--study-config',required=True);return parser
    monkeypatch.setattr(shared,'build_parser',training_parser)
    with stable_dataset_defaults(default_parser):
        actual = validation.FullValidationDataset(validation.dataset_args(cfg,'validation')).sample_ids
    assert actual == expected and len(actual) == 370
    chosen = data.select_indices(validation.FullValidationDataset(default_args(default_parser,cfg)),data.FULL_LIMITS,'star-encoder-full-v1')
    assert len(chosen) == 208


def default_args(parser,cfg):
    # Used after restoration while shared.build_parser is still the mocked CLI.
    with stable_dataset_defaults(parser):
        from experiments.star_encoder import data
        return data.dataset_args(cfg,'validation')


@pytest.mark.parametrize('module,mode',[
    ('experiments.select_star_encoder_transfer','selected'),
    ('experiments.star_encoder_three_scale.train','three-scale-train'),
    ('experiments.star_encoder_three_scale.evaluate','three-scale-evaluate')])
def test_subprocess_propagation_keeps_exact_training_evaluation_flags(module,mode):
    argv = ['python','-u','-m',module,'--study-config','/tmp/a.json','--lr','5e-6']
    fixed = compatibility_command(argv)
    assert fixed[:5] == ['python','-u','-m','experiments.star_encoder_startup_fix',mode]
    assert fixed[5:] == argv[4:]
    other = ['python','-u','-m','experiments.other','--flag']
    assert compatibility_command(other) == other


def test_fix_provenance_preserves_existing_configuration(tmp_path):
    p = tmp_path/'configuration.json'
    cfg = dict(report_directory=str(tmp_path),study_fingerprint='test')
    p.write_text(json.dumps(cfg)); before = p.read_bytes()
    record_fix(p); record_fix(p)
    record = json.loads((tmp_path/'startup_compatibility.json').read_text())
    assert p.read_bytes() == before and record['study_fingerprint'] == 'test'
    record['version'] = 99
    (tmp_path/'startup_compatibility.json').write_text(json.dumps(record))
    with pytest.raises(RuntimeError,match='fix changed'):record_fix(p)


def test_real_full_image_validation_runs_under_training_parser_on_cpu(tmp_path,monkeypatch):
    import train_experiment as shared
    from experiments.star_encoder import validation
    class Identity(torch.nn.Module):
        def __init__(self,**kw):
            super().__init__(); self.anchor = torch.nn.Parameter(torch.tensor(0.))
        def forward(self,image):
            return image+self.anchor*0
    source = tmp_path/'source.ckpt'
    torch.save(Identity().state_dict(),source)
    cfg = dict(seed=20261013,source_epoch=40,source_checkpoint=str(source),source_checkpoint_sha256='source',
               official_sha256='official',training_data_sha256='data',report_directory=str(tmp_path/'report'))
    default_parser = shared.build_parser
    def training_parser():
        parser = default_parser();parser.add_argument('--study-config',required=True);return parser
    monkeypatch.setattr(shared,'build_parser',training_parser)
    monkeypatch.setattr(validation,'Source',Identity)
    select = validation.select_indices
    monkeypatch.setattr(validation,'select_indices',lambda dataset,limits,prefix:select(dataset,{t:1 for t in limits},prefix))
    with stable_dataset_defaults(default_parser):
        report = validation.full_validation(Identity(),Identity(),cfg)
    assert len(report['records']) == 5
    assert len(report['metrics']['current']) == 5
    assert report['score'] == 0.
    assert shared.build_parser is training_parser
