import copy
import json
import os
import shutil
from types import SimpleNamespace

import lightning.pytorch as pl
import pytest
import torch

from experiments.deformable_band_reparam_fast_v2 import benchmark, protocol
from experiments.deformable_band_reparam_fast_v2.resume import FastExperimentV2


@pytest.fixture(autouse=True)
def numerical_state():
    previous = protocol.numerical_flags()
    torch.set_num_threads(2)
    yield
    torch.use_deterministic_algorithms(previous['deterministic_algorithms'],
        warn_only=previous['deterministic_warn_only'])
    torch.backends.cudnn.benchmark = previous['cudnn_benchmark']
    torch.backends.cudnn.deterministic = previous['cudnn_deterministic']
    torch.backends.cuda.matmul.allow_tf32 = previous['matmul_tf32']
    torch.backends.cudnn.allow_tf32 = previous['cudnn_tf32']
    torch.set_num_threads(previous['cpu_threads'])
    if previous['cublas_workspace'] is None:
        os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
    else:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = previous['cublas_workspace']


def test_flags_agree_with_formal_lightning():
    from lightning.pytorch.trainer.connectors.accelerator_connector import _set_torch_flags
    expected = protocol.configure_formal_runtime()
    assert expected['deterministic_algorithms'] and expected['deterministic_warn_only']
    assert not expected['cudnn_benchmark'] and not expected['matmul_tf32'] and not expected['cudnn_tf32']
    _set_torch_flags(deterministic='warn', benchmark=False)
    assert protocol.numerical_flags() == expected


def row(times, status='passed', memory=10):
    return dict(status=status, settings=dict(row_chunk=16, checkpoint_levels=[1, 2, 3]),
        pairs=[dict(native=dict(seconds_per_update=1),
                    candidate=dict(seconds_per_update=t, peak_reserved_bytes=memory)) for t in times])


@pytest.mark.parametrize('times,status', [([.999, .998], 'passed'), ([.90, .97], 'passed'),
    ([.90, .90], 'oom'), ([.90, .90], 'equivalence_failed'), ([.90], 'passed')])
def test_noisy_or_invalid_candidates_fall_back(times, status):
    assert protocol.select_stable_candidate([row(times, status)]) is None


def test_repeatable_gain_and_memory_tie_break():
    a, b = row([.90, .90], memory=20), row([.905, .905], memory=10)
    assert protocol.select_stable_candidate([a, b]) is b
    assert protocol.select_stable_candidate([a]) is a


def test_native_v1_v2_migration_and_hash_guards():
    assert protocol.validate_previous({}, 30) is None
    settings = dict(row_chunk=0, checkpoint_levels=[])
    v1 = dict(runtime=protocol.legacy_descriptor(settings), total_epochs=30)
    assert protocol.validate_previous(dict(deformable_band_reparam_fast=v1), 30) == v1
    with pytest.raises(RuntimeError):
        protocol.validate_previous(dict(deformable_band_reparam_fast=v1), 29)
    bad = copy.deepcopy(v1)
    bad['runtime']['implementation']['tampered.py'] = 'bad'
    with pytest.raises(RuntimeError):
        protocol.validate_previous(dict(deformable_band_reparam_fast=bad), 30)
    v2 = dict(runtime=protocol.runtime_descriptor(None), total_epochs=30)
    saved = dict(deformable_band_reparam_fast=v2, deformable_band_reparam_fast_v2=v2)
    assert protocol.validate_previous(saved, 30) == v2
    with pytest.raises(RuntimeError):
        protocol.validate_previous(dict(saved, deformable_band_reparam_fast=v1), 30)


def test_selection_recipe_and_code_are_pinned():
    from experiments.coherent_band_recovery.training import identity
    cfg = dict(seed=1)
    record = dict(version=2, selected=None, runtime=protocol.runtime_descriptor(None),
        base_recipe_sha256=identity(cfg))
    protocol.validate_selection(cfg, record)
    with pytest.raises(RuntimeError):
        protocol.validate_selection(dict(seed=2), record)
    bad = copy.deepcopy(record)
    bad['runtime']['implementation']['bad.py'] = 'changed'
    with pytest.raises(RuntimeError):
        protocol.validate_selection(cfg, bad)


def test_disposable_full_update_restores_adamw_without_aliasing(monkeypatch):
    torch.manual_seed(27)
    net = torch.nn.Conv2d(3, 3, 1)
    cfg = dict(backbone_lr=5e-6, retained_lr=1e-5, new_lr=5e-5, accumulate=2, precision='32-true')
    monkeypatch.setattr(benchmark, 'optimizer_groups',
        lambda net, *args: [dict(name='backbone', params=list(net.parameters()), lr=cfg['backbone_lr'])])
    batches = [(torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8)) for _ in range(2)]
    seed_optimizer = torch.optim.AdamW(net.parameters(), lr=cfg['backbone_lr'])
    benchmark.full_update(net, seed_optimizer, batches, 0, cfg, torch.device('cpu'))
    weights = copy.deepcopy(net.state_dict())
    saved = copy.deepcopy(seed_optimizer.state_dict())
    outcomes = []
    for _ in range(2):
        net.load_state_dict(weights)
        opt = benchmark.restored_optimizer(net, cfg, saved)
        benchmark.full_update(net, opt, batches, 0, cfg, torch.device('cpu'))
        outcomes.append((copy.deepcopy(net.state_dict()), opt.state_dict()))
    for key in weights:
        assert torch.equal(outcomes[0][0][key], outcomes[1][0][key])
    for key in saved['state']:
        assert int(saved['state'][key]['step']) == 1
        for field in ('step', 'exp_avg', 'exp_avg_sq'):
            assert torch.equal(outcomes[0][1]['state'][key][field], outcomes[1][1]['state'][key][field])
        assert int(outcomes[0][1]['state'][key]['step']) == 2


def test_full_lightning_v1_to_v2_resume_matches_native(tmp_path, monkeypatch):
    from torch.utils.data import DataLoader
    from experiments.deformable_band_reparam import train as native
    from experiments.deformable_band_reparam_fast.resume import FastExperiment, runtime_descriptor, inspect_checkpoint
    from experiments.bottleneck_afem.model import AdaIR as Source
    from train_experiment import make_latest_checkpoint
    opts = dict(dim=8, num_blocks=[3, 2, 1, 1], num_refinement_blocks=1, heads=[1, 1, 2, 4])
    source = Source(**opts).eval()
    with torch.no_grad():
        for i in (1, 2, 3):
            getattr(source, f'fre{i}').para1.fill_(.2)
            getattr(source, f'fre{i}').para2.fill_(.02)
    source_path = tmp_path / 'source.pt'
    torch.save(dict(state_dict=source.state_dict()), source_path)
    cfg = dict(arm='decoupled', seed=1, init_ckpt=str(source_path), tag='smoke', epochs=1,
        backbone_lr=5e-6, retained_lr=1e-5, new_lr=5e-5, source_sha256='smoke',
        patch_size=32, train_root=str(tmp_path), lists_sha256={}, code_sha256={}, initial_atol=1e-6,
        intervention_crops_per_task=1, updates_per_epoch=1)
    original_model, original_source = native.AdaIR, native.Source
    monkeypatch.setattr(native, 'AdaIR', lambda **kw: original_model(**opts, **kw))
    monkeypatch.setattr(native, 'Source', lambda: original_source(**opts))
    current = [tmp_path / 'first']
    current[0].mkdir()
    monkeypatch.setattr(native, 'directories', lambda cfg: (current[0], current[0] / 'weights'))
    gen = torch.Generator().manual_seed(341)
    training = [(['train', 1, 'key'], torch.rand(3, 32, 32, generator=gen), torch.rand(3, 32, 32, generator=gen))]
    validation = [([str(t), t, str(t)], torch.rand(3, 32, 32, generator=gen), torch.rand(3, 32, 32, generator=gen))
        for t in (1, 3, 4, 5, 6)]

    class Data(pl.LightningDataModule):
        def __init__(self, start):
            super().__init__()
            self.start_epoch = start
            self.sampler = SimpleNamespace(last_iterator_epoch=start)

        def train_dataloader(self):
            return DataLoader(training, batch_size=1)

        def val_dataloader(self):
            return DataLoader(validation, batch_size=1)

    def trainer(folder, total):
        return pl.Trainer(accelerator='cpu', devices=1, max_epochs=total, logger=False,
            callbacks=[make_latest_checkpoint(folder / 'weights')], enable_progress_bar=False,
            enable_model_summary=False, num_sanity_val_steps=-1 if total == 1 else 0,
            default_root_dir=folder, deterministic='warn', benchmark=False)

    flags = protocol.configure_formal_runtime()
    # First completed epoch is produced by a genuine V1 module/checkpoint.
    first = FastExperiment(cfg, runtime_descriptor(dict(row_chunk=0, checkpoint_levels=[])), 2, 0)
    trainer(current[0], 1).fit(first, datamodule=Data(0))
    saved = current[0] / 'weights/last.ckpt'
    payload = torch.load(saved, map_location='cpu', weights_only=False)
    assert inspect_checkpoint(cfg, payload) == 1
    original_dir = current[0]
    outcomes = []
    # Exercise BOTH cached and native-fallback V2 migration.
    for settings in ('native_reference', None, dict(row_chunk=16, checkpoint_levels=[3])):
        dest = tmp_path / ('case' + str(len(outcomes)))
        shutil.copytree(original_dir, dest)
        current[0] = dest
        if settings == 'native_reference':
            module = native.StudyExperiment(cfg)
        else:
            module = FastExperimentV2(cfg, protocol.runtime_descriptor(settings), 2, 1, flags)
        tr = trainer(dest, 2)
        tr.fit(module, datamodule=Data(1), ckpt_path=str(saved), weights_only=False)
        assert tr.global_step == 2
        out = torch.load(dest / 'weights/last.ckpt', map_location='cpu', weights_only=False)
        assert out['epoch'] == 1 and out['global_step'] == 2
        for slot in out['optimizer_states'][0]['state'].values():
            assert int(slot['step']) == 2
        assert [g['lr'] for g in out['optimizer_states'][0]['param_groups']] == [5e-6, 1e-5, 5e-5]
        assert out.get('lr_schedulers', []) == []
        if settings != 'native_reference':
            assert out['deformable_band_reparam_fast_v2']['runtime']['settings'] == settings
            protocol.validate_previous(out, 2)
            transition = json.loads((dest / 'fast_resume_v2_transitions.json').read_text())[-1]
            assert transition['global_step'] == 1 and transition['previous_runtime']['runtime']['version'] == 1
        outcomes.append(out)
    for actual in outcomes[1:]:
        for key, expected in outcomes[0]['state_dict'].items():
            assert torch.allclose(actual['state_dict'][key], expected, atol=2e-6, rtol=2e-5), key
        for key, expected in outcomes[0]['optimizer_states'][0]['state'].items():
            for field in ('exp_avg', 'exp_avg_sq'):
                assert torch.allclose(actual['optimizer_states'][0]['state'][key][field], expected[field],
                    atol=2e-8, rtol=2e-4), (key, field)
